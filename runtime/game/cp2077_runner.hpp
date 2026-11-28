#pragma once

#include <cstdint>
#include <functional>
#include <string>

#include "../core/logger.hpp"

struct ANativeWindow;

namespace cyport::game {

struct RunnerConfig {
    std::string game_root = "/sdcard/cyport-android/game";
    std::string app_bundle_dir;
    std::string exe_path;
    std::string data_dir = "/data/local/tmp/cyp_cp2077_data";
    std::string log_file_path;
    ANativeWindow* window = nullptr;
    uint32_t width = 1920;
    uint32_t height = 1080;
    uint32_t run_loop_max_ms = 0;
    uint32_t alarm_seconds = 0;
    bool redirect_stdio_to_log = false;
    LogLevel min_log_level = LogLevel::Info;
    // Shader diagnostics. Empty dump dir => "<log dir>/<log name>_shaders" when a log file is set.
    std::string shader_dump_dir;
    // Dump AIR of every fallback shader + fullscreen debug VS for fallback swapchain draws.
    bool shader_debug = false;
    // Build the recorded PSO library into the pipeline cache and return without starting the game
    // (launcher button "compile PSO"). A normal launch runs the same warm-up for whatever is missing.
    bool pso_warmup_only = false;
    // Launcher switch: build missing recorded PSOs before a normal launch (off = start the game at once; the
    // game then compiles what it needs on its render thread).
    bool pso_warmup = true;
    // Launcher switch: GPU profiling, driver shader statistics, ir3 dumps (MetalDebugOptions::perf_diagnostics).
    bool perf_diagnostics = true;
    // Launcher choice: present-time upscaler of a game frame smaller than the surface (MetalDebugOptions).
    uint32_t output_upscaler = 0;
    // Custom Vulkan driver (launcher "Drivers" section). Empty driver_lib = system driver.
    std::string vk_driver_dir;
    std::string vk_driver_lib;
    // Mesa Turnip TU_DEBUG flags (comma separated), exported before the driver loads. Ignored by
    // non-Mesa drivers.
    std::string tu_debug;
    // Turnip TU_AUTOTUNE_ALGO (sysmem vs GMEM choice per render pass): bandwidth | profiled | profiled_imm |
    // prefer_sysmem | prefer_gmem; empty = driver default (bandwidth). Ignored by non-Mesa drivers.
    std::string tu_autotune_algo;
    // Mesa ir3 compiler IR3_SHADER_DEBUG flags (e.g. "nopreamble"); empty = unset. Turnip only. A non-empty value
    // also selects its own VkPipelineCache file, so binaries compiled without the flag are not reused.
    std::string ir3_shader_debug;
    // Adreno KGSL power control: keep the GPU at its top clock while the game runs.
    bool gpu_turbo = false;
    // Frame generation (graphics/framegen): the player's own Lossless.dll for LSFG (empty = LSFG unavailable in this
    // run; WFG and Win-FG need nothing), the launcher's values (the in-game panel changes them later) and the display's
    // refresh rate.
    std::string lsfg_dll;
    uint32_t frame_gen = 0;          // 0 = off, 2 = x2, 3 = x3
    uint32_t fg_flow_percent = 50;   // LSFG: resolution of the motion field, 25..100
    bool fg_performance = true;      // LSFG's performance chain, WFG Fast, Win-FG Performance (false = quality)
    uint32_t fg_engine = 0;          // framegen::Engine: 0 = LSFG, 1 = WFG, 2 = Win-FG
    float display_hz = 60.0f;
    // Starts the ray tracing self-test in its own Android process (gfx::vk::RtSelftestSpawnFn: driver dir, driver
    // lib, progress file). Unused since 0.1.199: ray tracing is requested from every driver without the self-test
    // (user's decision); the service and vk_rt_selftest.cpp stay so the test can be brought back.
    std::function<bool(const std::string&, const std::string&, const std::string&)> rt_selftest_spawn;
};

// Launches Cyberpunk 2077 macOS ARM64 Mach-O inside the CyPort-Android runtime.
// Installs crash signal handlers that dump registers & Mach-O backtrace to the log file.
int run_cp2077(const RunnerConfig& cfg);

}  // namespace cyport::game
