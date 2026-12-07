#include "cp2077_markers.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#include "../core/logger.hpp"

namespace cyport::game {
namespace {

constexpr const char* kTag = "CYP_RUN";

bool file_exists(const std::string& path) { return ::access(path.c_str(), F_OK) == 0; }

// The first `max` bytes of a marker's words (empty for an empty or unreadable file).
std::string read_words(const std::string& path, size_t max) {
    std::string words(max, '\0');
    size_t n = 0;
    if (FILE* f = std::fopen(path.c_str(), "re")) {
        n = std::fread(words.data(), 1, max - 1, f);
        std::fclose(f);
    }
    words.resize(n);
    return words;
}

bool has_word(const std::string& words, const char* w) { return words.find(w) != std::string::npos; }

std::vector<std::string> read_game_args(const std::string& path) {
    std::vector<std::string> args;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return args;
    char line[512];
    while (std::fgets(line, sizeof(line), f)) {
        std::string a(line);
        while (!a.empty() && (a.back() == '\n' || a.back() == '\r' || a.back() == ' ' || a.back() == '\t')) {
            a.pop_back();
        }
        size_t b = 0;
        while (b < a.size() && (a[b] == ' ' || a[b] == '\t')) ++b;
        a.erase(0, b);
        if (a.empty() || a[0] == '#') continue;
        CYP_LOGW(kTag, "Game argument from %s: %s", path.c_str(), a.c_str());
        args.push_back(std::move(a));
    }
    std::fclose(f);
    return args;
}

}  // namespace

MarkerSettings read_marker_settings(const std::string& game_root, const std::string& log_dir) {
    MarkerSettings m;
    {
        std::string root = game_root;
        while (!root.empty() && root.back() == '/') root.pop_back();
        const size_t slash = root.rfind('/');
        m.marker_dir = (slash == std::string::npos) ? std::string(".") : root.substr(0, slash);
    }
    auto marker = [&m](const char* name) { return m.marker_dir + "/" + name; };

    // Forensic GPU breadcrumbs. One-shot: the previous run lost the GPU device without breadcrumbs (the runtime left
    // this file next to the logs), so this run records them and the next loss names the faulting unit without anyone
    // having to switch them on. Typical for a first run on another Vulkan driver. For every run: the launcher's Debug
    // switch (RunnerConfig::gpu_breadcrumbs, logged by the runner); the marker file it replaced is ignored.
    if (const std::string p = marker("cyport_gpu_breadcrumbs"); file_exists(p)) {
        CYP_LOGW(kTag, "%s is ignored: GPU breadcrumbs are the launcher's Debug -> \"GPU breadcrumbs\" switch now", p.c_str());
    }
    if (!log_dir.empty()) {
        const std::string once = log_dir + "/cyport_breadcrumbs_next_run";
        if (file_exists(once)) {
            ::unlink(once.c_str());
            m.breadcrumbs_next_run = true;
            CYP_LOGW(kTag, "The previous run ended with a lost GPU device: forensic GPU breadcrumbs are on for this "
                     "run only (slower)");
        }
    }

    if (const std::string p = marker("cyport_no_autorelease"); file_exists(p)) {
        m.no_autorelease = true;
        CYP_LOGW(kTag, "%s exists: autorelease pools are OFF (objects returned at +0 are never released)", p.c_str());
    }
    if (const std::string p = marker("cyport_no_qos"); file_exists(p)) {
        m.no_qos = true;
        CYP_LOGW(kTag, "%s exists: QoS classes are not mapped to thread priorities", p.c_str());
    }
    // Measurement: a constant fragment shader (same varyings) in the G-buffer pipelines = the fragment-shader share
    // of the G-buffer pass time.
    if (const std::string p = marker("cyport_gbuffer_null_fs"); file_exists(p)) {
        m.gbuffer_null_fs = true;
        CYP_LOGW(kTag, "%s exists: G-buffer fragment shaders are replaced (measurement, wrong picture)", p.c_str());
    }
    // ... and a vertex shader that puts every vertex outside the clip volume: what remains is the fixed draw cost.
    if (const std::string p = marker("cyport_gbuffer_null_vs"); file_exists(p)) {
        m.gbuffer_null_vs = true;
        CYP_LOGW(kTag, "%s exists: G-buffer vertex and fragment shaders are replaced (measurement, the world is not "
                 "drawn)", p.c_str());
    }
    // Experimental: resources the game makes from an MTLHeap are placed in the heap's memory blocks; the word
    // "alias" also makes makeAliasable give their memory back to the heap. Without the file each heap resource gets
    // its own allocation, as up to 0.1.176.
    if (const std::string p = marker("cyport_heap_placement"); file_exists(p)) {
        const auto words = read_words(p, 256);
        if (has_word(words, "off")) {
            // Since 0.1.287 placement + aliasing is the default below 10 GiB of game memory (configure_metal).
            m.heap_placement_off = true;
            CYP_LOGW(kTag, "%s says \"off\": MTLHeap placement stays off even in the low-memory mode", p.c_str());
        } else {
            m.heap_placement = true;
            m.heap_aliasing = has_word(words, "alias");
            CYP_LOGW(kTag, "%s exists: MTLHeap placement on, makeAliasable %s (experimental)", p.c_str(),
                     m.heap_aliasing ? "gives memory back to the heap" : "does nothing (no word \"alias\")");
        }
    }
    // Every texture gets its own memory allocation again (docs/optimization-audit-5.md P10).
    if (const std::string p = marker("cyport_no_texture_pool"); file_exists(p)) {
        m.texture_pool = false;
        CYP_LOGW(kTag, "%s exists: texture memory pool off (one allocation per texture)", p.c_str());
    }
    // Every shader function keeps its VkShaderModule (and the driver's copy of the SPIR-V) for its whole life.
    if (const std::string p = marker("cyport_keep_shader_modules"); file_exists(p)) {
        m.shader_modules_on_disk = false;
        CYP_LOGW(kTag, "%s exists: shader modules stay in memory (not rebuilt from the SPIR-V cache per compile)",
                 p.c_str());
    }
    // Experiment (0.1.267, off by default since 0.1.269): render PSOs compiled by the compile pool. The game creates
    // PSOs on its loader thread ahead of use and waits for each; returning at once let it hand a PSO to the render
    // thread before the pool was done, so that thread waited instead (user: hitches while driving).
    if (const std::string p = marker("cyport_async_pso_compile"); file_exists(p)) {
        m.async_render_pso = true;
        CYP_LOGW(kTag, "%s exists: render PSOs compiled by the background pool (experiment)", p.c_str());
    }
    // 0.1.270: rollbacks of the pipeline-library fast link and of the background compute pipeline compiles.
    if (const std::string p = marker("cyport_no_pipeline_library"); file_exists(p)) {
        m.pipeline_library = false;
        CYP_LOGW(kTag, "%s exists: no pipeline libraries, every render PSO is compiled in full inside the game's call",
                 p.c_str());
    }
    if (const std::string p = marker("cyport_no_compute_precompile"); file_exists(p)) {
        m.compute_precompile = false;
        CYP_LOGW(kTag, "%s exists: compute pipelines are compiled only at their first dispatch", p.c_str());
    }
    // Experiment (0.1.195): RelaxedPrecision on float math of fragment / compute shaders (fp16 on Turnip); words
    // choose the shaders: "fs", "cs" or tag prefixes such as "fs:7249". By default (0.1.219) on for the hottest
    // register-bound G-buffer material fragment shaders. docs/optimization-audit-4.md P3; the list was checked
    // against the real Turnip compiler in docs/optimization-audit-9.md, section 6.
    if (const std::string p = marker("cyport_relaxed_precision"); file_exists(p)) {
        const std::string words = read_words(p, 1024);
        const bool off = has_word(words, "off") || has_word(words, "none");
        m.relaxed_precision = !off;
        m.relaxed_shaders = off ? std::string() : words;
        CYP_LOGW(kTag, "%s exists: RelaxedPrecision %s (%s)", p.c_str(), off ? "off" : "on",
                 off ? "disabled by marker" : (!words.empty() ? "listed shaders" : "every fragment and compute shader"));
    }
    // Diagnostic for the idle black silhouettes. Sites (0.1.194): "barriers" = full barriers at all four, or
    // "rpbegin" / "rpend" / "dispatch" / "blit" one by one; "depgap" = only what the render pass start dependency
    // lacks; "serial" = recording serialized by one lock. The Metal layer logs what is on.
    if (const std::string p = marker("cyport_sync_test"); file_exists(p)) {
        const std::string words = read_words(p, 256);
        uint32_t sites = 0;
        if (has_word(words, "barriers")) sites |= 15u;
        if (has_word(words, "rpbegin")) sites |= 1u;
        if (has_word(words, "rpend")) sites |= 2u;
        if (has_word(words, "dispatch")) sites |= 4u;
        if (has_word(words, "blit")) sites |= 8u;
        if (has_word(words, "depgap")) sites |= 16u;
        m.sync_test_sites = sites;
        m.sync_test_serial = has_word(words, "serial");
        if (sites == 0 && !m.sync_test_serial) {
            CYP_LOGW(kTag, "%s exists without a known word (barriers, rpbegin, rpend, dispatch, blit, depgap, serial): "
                     "no effect", p.c_str());
        }
    }
    // Diagnostic (0.1.195): setDepthClipMode:Clamp ignored as on Qualcomm's driver.
    if (const std::string p = marker("cyport_no_depth_clamp"); file_exists(p)) {
        m.depth_clamp = false;
        CYP_LOGW(kTag, "%s exists: depth clamp off (diagnostic)", p.c_str());
    }
    // Diagnostic: shaders are translated as for Qualcomm's driver. Empty file = all three variants; words pick them:
    // "noclustered" (1), "u64convert" (2), "safebroadcast" (8).
    if (const std::string p = marker("cyport_shader_quirks"); file_exists(p)) {
        const std::string words = read_words(p, 256);
        const uint32_t q = (has_word(words, "noclustered") ? 1u : 0u) | (has_word(words, "u64convert") ? 2u : 0u) |
                           (has_word(words, "safebroadcast") ? 8u : 0u);
        m.shader_quirks = q != 0 ? q : 1u | 2u | 8u;
    }
    // The swapchain is landscape with preTransform IDENTITY and the compositor turns every frame, as before 0.1.172.
    if (const std::string p = marker("cyport_no_prerotate"); file_exists(p)) {
        m.prerotate = false;
        CYP_LOGW(kTag, "%s exists: swapchain pre-rotation off (the compositor rotates every frame)", p.c_str());
    }
    // By default libGameServicesGOG.dylib dlsym calls are served by the native offline GOG DLC shim (registers
    // store="GOG" and mounts installed DLCs such as Phantom Liberty without starting libGalaxy.dylib).
    if (const std::string p = marker("cyport_raw_galaxy"); file_exists(p)) {
        m.raw_galaxy = true;
        CYP_LOGW(kTag, "%s exists: bypassing offline GOG DLC shim and starting guest libGalaxy.dylib", p.c_str());
    }
    // Logged by the runner, and only on Turnip (it is about TU_DEBUG).
    m.turnip_gmem = file_exists(marker("cyport_turnip_gmem"));
    // Adreno 830 DEVICE_LOST hunt (2026-12-05): args ring chunks stay out of use N more presents (default 16).
    if (const std::string p = marker("cyport_args_ring_delay"); file_exists(p)) {
        const std::string words = read_words(p, 64);
        const unsigned long n = std::strtoul(words.c_str(), nullptr, 10);
        m.args_ring_delay = n > 0 && n <= 1000 ? static_cast<uint32_t>(n) : 16u;
        CYP_LOGW(kTag, "%s exists: args ring chunks are reused only %u presents after they were left (diagnostic)",
                 p.c_str(), m.args_ring_delay);
    }
    // Workaround for Mesa issue 17166 (0.1.298): large direct indexed draws hang Adreno 830 on Turnip. Without the
    // file the runtime turns the split on by itself on exactly that GPU and driver (draw_split::decide). Empty file =
    // on for any GPU (with a barrier between chunks); "nowait" = on without the barrier; "off" = off everywhere; a
    // number = the chunk size in indices.
    if (const std::string p = marker("cyport_split_indexed_draws"); file_exists(p)) {
        const std::string words = read_words(p, 128);
        const size_t digit = words.find_first_of("0123456789");
        if (digit != std::string::npos) {
            const unsigned long n = std::strtoul(words.c_str() + digit, nullptr, 10);
            m.split_indexed_threshold = n <= (1ul << 30) ? static_cast<uint32_t>(n) : (1u << 30);
        }
        m.split_indexed_draws = has_word(words, "off") ? 1u : has_word(words, "nowait") ? 3u : 2u;
        CYP_LOGW(kTag, "%s exists: splitting of large indexed draws %s, threshold %s%u", p.c_str(),
                 m.split_indexed_draws == 1   ? "OFF"
                 : m.split_indexed_draws == 3 ? "forced ON without a barrier between chunks"
                                              : "forced ON with a barrier between chunks",
                 m.split_indexed_threshold ? "" : "default ",
                 m.split_indexed_threshold ? m.split_indexed_threshold : 6144u);
    }
    // ARM Mali only (the runtime ignores both on other GPUs). Ray tracing is unverified on Mali and off there unless
    // this file exists.
    if (const std::string p = marker("cyport_mali_rt"); file_exists(p)) {
        m.mali_rt = true;
        CYP_LOGW(kTag, "%s exists: ray query is enabled on ARM Mali too (unverified there)", p.c_str());
    }
    // Forensic runs on Mali record every draw's buffer arguments (CPU only; Mali has no VK_AMD_buffer_marker), so a
    // DEVICE_LOST fault address can be traced to the draw that was given the bad pointer. This file turns that off.
    if (const std::string p = marker("cyport_no_mali_draw_records"); file_exists(p)) {
        m.mali_draw_records = false;
        CYP_LOGW(kTag, "%s exists: no per-draw records on ARM Mali in forensic runs", p.c_str());
    }
    // Khronos validation layer with synchronization validation (debug APK with the layer inside).
    if (const std::string p = marker("cyport_vk_validation"); file_exists(p)) {
        const std::string words = read_words(p, 64);
        m.vk_validation = has_word(words, "core") ? "core" : "sync";
        CYP_LOGW(kTag, "%s exists: Vulkan validation layer requested (%s checks; slow, diagnostic)", p.c_str(),
                 m.vk_validation.c_str());
    }
    if (const std::string p = marker("cyport_no_shader_pretranslate"); file_exists(p)) {
        m.no_shader_pretranslate = true;
        CYP_LOGW(kTag, "%s exists: the game's shader caches are not translated ahead of time (shaders are translated "
                 "when the game first asks for them)", p.c_str());
    }

    if (!log_dir.empty()) {
        m.game_args = read_game_args(log_dir + "/cyport_game_args.txt");
        m.cvar_commands = log_dir + "/cyport_cvars.txt";
    }
    return m;
}

}  // namespace cyport::game
