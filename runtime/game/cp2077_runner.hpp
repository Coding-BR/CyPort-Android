#pragma once

#include <cstdint>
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
    // Launcher switch (Debug tab): forensic GPU breadcrumbs for DEVICE_LOST hunting, every run while it is on
    // (MetalDebugOptions::gpu_breadcrumbs). It replaced the marker file cyport_gpu_breadcrumbs.
    bool gpu_breadcrumbs = false;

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
    // Adreno GPU Turbo (KGSL): gfx::vk::kGpuTurboOff / kGpuTurboMaxClock / kGpuTurboKeepAwake (gpu_turbo.hpp).
    int gpu_turbo = 0;
    // Frame generation (graphics/framegen): the player's own Lossless.dll for LSFG (empty = frame generation is
    // unavailable in this run), the launcher's values (the in-game panel changes them later) and the display's refresh
    // rate.
    std::string lsfg_dll;
    uint32_t frame_gen = 0;          // 0 = off, 2 = x2, 3 = x3
    uint32_t fg_flow_percent = 50;   // LSFG: resolution of the motion field, 25..100
    bool fg_performance = true;      // LSFG's performance chain (false = quality)
    float display_hz = 60.0f;
    // A/B switches of the runtime audit, phase 2 (launcher debug mode, "Runtime A/B"; docs/runtime-audit.md). Bits
    // match CyPortJni.AB_* / EXP_* in the launcher. kAb*: a set bit brings back the old code path of one change.
    static constexpr uint32_t kAbLegacyRecordingLock = 1u;     // MetalDebugOptions::legacy_recording_lock
    static constexpr uint32_t kAbLegacyDarwinSync = 2u;        // darwin::set_legacy_sync (semaphores, os_unfair_lock)
    static constexpr uint32_t kAbLegacyRecordPaths = 4u;       // MetalDebugOptions::legacy_record_paths (R3-R6, R10)
    static constexpr uint32_t kAbLegacyRwlock = 8u;            // MetalDebugOptions::legacy_rwlock (R1 step 5)
    static constexpr uint32_t kAbLegacyObjc = 16u;             // objc::set_legacy_paths (O4, O10)
    static constexpr uint32_t kAbLegacyAdpfMeasure = 32u;      // perf_hint::set_legacy_measure (V2)
    static constexpr uint32_t kAbLegacyRuntimeThreads = 64u;   // darwin::set_runtime_thread_policy(false) (D4a)
    static constexpr uint32_t kAbLegacySpatialAudio = 128u;    // audio: 36-channel spatial output (O2)
    static constexpr uint32_t kAbLegacyVkDispatch = 256u;      // gfx::vk::set_device_dispatch(false) (R11)
    // Phase 3 (memory).
    static constexpr uint32_t kAbLegacyPrivateMapped = 512u;   // MetalDebugOptions::legacy_private_mapped (M2)
    static constexpr uint32_t kAbLegacyAllocation = 1024u;     // VkContext::set_suballocation(false): dedicated + P10 (M1/M3)
    // 0.1.271 (DXVK / vkd3d-proton review): pipelines named by shader module identifier (old = always from SPIR-V).
    static constexpr uint32_t kAbLegacyModuleIds = 0x800u;     // VkContext::set_module_identifiers_requested(false)
    // kExp*: experiments of the thread policy matrix (D4b, D2, D4c), off by default; a set bit turns one on.
    static constexpr uint32_t kExpBigCoreAffinity = 0x1000u;   // darwin::set_big_core_affinity
    static constexpr uint32_t kExpStagedYield = 0x2000u;       // darwin::set_staged_yield
    // 0.1.272: [[buffer(0..7)]] constant buffers read as push-descriptor UBOs, Qualcomm proprietary driver only.
    static constexpr uint32_t kExpQcomUboCbuffers = 0x4000u;   // retired in 0.1.279 (UBOs are the default): ignored
    static constexpr uint32_t kExpBcDecode = 0x8000u;          // retired in 0.1.282 (decode only when the driver lacks BC): ignored
    static constexpr uint32_t kExpNoRobustImage = 0x100000u;   // VkContext::set_robust_image_off(true)
    static constexpr uint32_t kExpRam8Gb = 0x200000u;          // 8 GB phone: GPU memory balloon + 8 GB budgets
    static constexpr uint32_t kExpArgsRingDelay = 0x400000u;   // args ring chunks idle 16 presents (= marker cyport_args_ring_delay)
    static constexpr uint32_t kExpTurnipAuto = 0x800000u;      // no forced TU_DEBUG=sysmem (= marker cyport_turnip_gmem)
    static constexpr uint32_t kExpCpuCountShift = 16u;         // bits 16-19: darwin::set_reported_cpu_count, 0 = system
    static constexpr uint32_t kExpCpuCountMask = 0xFu << kExpCpuCountShift;
    static constexpr uint32_t exp_cpu_count(uint32_t flags) { return (flags & kExpCpuCountMask) >> kExpCpuCountShift; }
    static constexpr uint32_t kAbKnown = kAbLegacyRecordingLock | kAbLegacyDarwinSync | kAbLegacyRecordPaths |
                                         kAbLegacyRwlock | kAbLegacyObjc | kAbLegacyAdpfMeasure |
                                         kAbLegacyRuntimeThreads | kAbLegacySpatialAudio | kAbLegacyVkDispatch |
                                         kAbLegacyPrivateMapped | kAbLegacyAllocation | kAbLegacyModuleIds | kExpBigCoreAffinity |
                                         kExpStagedYield | kExpQcomUboCbuffers | kExpBcDecode | kExpNoRobustImage | kExpRam8Gb | kExpArgsRingDelay | kExpTurnipAuto |
                                         kExpCpuCountMask;
    uint32_t ab_flags = 0;
};

// Launches Cyberpunk 2077 macOS ARM64 Mach-O inside the CyPort-Android runtime.
// Installs crash signal handlers that dump registers & Mach-O backtrace to the log file.
int run_cp2077(const RunnerConfig& cfg);

}  // namespace cyport::game
