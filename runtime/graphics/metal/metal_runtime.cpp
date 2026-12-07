#include "metal_api.hpp"
#include "metal_shaders.hpp"
#include "indexed_draw_split.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cerrno>
#include <cstdio>
#include <dlfcn.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <climits>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>
#include <linux/futex.h>

#include "../../core/device_info.hpp"
#include "../../core/logger.hpp"
#include "../../core/thread_annotations.hpp"
#include "../../darwin/thread_policy.hpp"
#include "../../objc/objc_runtime.hpp"
#include "../../frameworks/frameworks_core.hpp"
#include "../framegen/lsfg_host.hpp"
#include "../vulkan/perf_hint.hpp"
#include "../vulkan/gpu_allocator.hpp"

#include <condition_variable>
#include <deque>
#include <functional>
#include <sys/resource.h>
#ifdef __ANDROID__
#include <android/native_window.h>
#endif

// Apple Blocks runtime (darwin_dispatch.cpp): heap copy of a guest block (MTLCommandBuffer handlers,
// MTLSharedEvent listeners are kept past the call that hands them over).
extern "C" void* darwin_Block_copy(void* blk);
extern "C" void darwin_Block_release(void* blk);
// Blocking dispatch_semaphore_wait calls and time (darwin_dispatch.cpp), for the frame pacing log.
extern "C" void darwin_dispatch_semaphore_stats(uint64_t* blocked_waits, uint64_t* blocked_ns);
extern "C" bool darwin_dispatch_data_get(void* data, const uint8_t** out_bytes, size_t* out_size);
// [0] semaphore_signal calls, [1] semaphore_wait calls, [2] semaphores created, [3] QoS requests, [4] applied, [5] failed.
extern "C" void darwin_thread_stats(uint64_t out[6]);

namespace cyport::gfx::metal {

// Pixel format audit (defined next to the kMtlFormats table).
void audit_format_use(uint64_t mtl_fmt, uint32_t use, const char* where);
void log_format_capabilities();

// The Metal runtime is one translation unit: this file holds the public functions (metal_api.hpp) and includes the
// parts below in a fixed order; each part sees everything before it. Split in 0.1.231 without changing the compiled
// code (docs/runtime-audit.md, phase 5, has the map from the old line numbers to the parts). Part names by module:
//   core_     object layouts, locks, shared state, formats and barriers, bindless
//   mem_      heaps, the texture pool, resource lifetime and the MTLBuffer / MTLTexture methods
//   shader_   libraries, functions, vertex input and pipeline descriptors (pso_library: the PSO library)
//   rec_      command buffers, render passes, encoders, draws and dispatches
//   submit_   completion tracking, command pools and the init batch, commit
//   present_  layer, surface, drawables (present, mtlfx: frame composite, upscalers, frame generation)
//   diag_     GPU forensics and timing, stage-0 measurements, the periodic log lines, draw statistics
//             (frame_probe, flash_probe: probes)
//   setup_    class registration and start-up
namespace {

constexpr const char* kTag = "CYP_MTL";

vk::VkContext* g_vk = nullptr;

// Metal ABI structs and the runtime's Metal objects: metal_runtime_core_objects.inl
#include "metal_runtime_core_objects.inl"

// GPU fault forensics and GPU timing: metal_runtime_diag_gpu.inl
#include "metal_runtime_diag_gpu.inl"

// Render and compute encoder objects, class pointers: metal_runtime_rec_encoder_types.inl
#include "metal_runtime_rec_encoder_types.inl"

// Per-thread statistics and the recording / submit locks: metal_runtime_core_locks.inl
#include "metal_runtime_core_locks.inl"

// Stage-0 measurements: metal_runtime_diag_stage0.inl
#include "metal_runtime_diag_stage0.inl"

// Recording guards and shared runtime state: metal_runtime_core_state.inl
#include "metal_runtime_core_state.inl"

// Vulkan format helpers, render target views, barriers: metal_runtime_core_formats_barriers.inl
#include "metal_runtime_core_formats_barriers.inl"

// Driver self-test, bindless infrastructure and the args ring: metal_runtime_core_bindless.inl
#include "metal_runtime_core_bindless.inl"

// MTLHeap placement and the texture memory pool: metal_runtime_mem_heaps.inl
#include "metal_runtime_mem_heaps.inl"

// Resource lifetime, MTLDevice / MTLBuffer / MTLTexture: metal_runtime_mem_resources.inl
#include "metal_runtime_mem_resources.inl"

// MTLLibrary and MTLFunction, shader diagnostics: metal_runtime_shader_library.inl
#include "metal_runtime_shader_library.inl"

// Vertex input and render pipeline descriptors: metal_runtime_shader_pipeline_desc.inl
#include "metal_runtime_shader_pipeline_desc.inl"

// PSO library: recording of pipeline states and the warm-up that rebuilds them: metal_runtime_pso_library.inl
#include "metal_runtime_pso_library.inl"

// CAMetalLayer, the Android surface and the game's frame generation state: metal_runtime_present_layer.inl
#include "metal_runtime_present_layer.inl"

// Present path: FSR 1 / SGSR 1 upscaler, drawable composite, frame generation: metal_runtime_present.inl
#include "metal_runtime_present.inl"

// Swapchain textures, frame pacing and -nextDrawable: metal_runtime_present_drawable.inl
#include "metal_runtime_present_drawable.inl"

// GPU completion tracking: metal_runtime_submit_completion.inl
#include "metal_runtime_submit_completion.inl"

// Vulkan call accounting and the frame pacing log: metal_runtime_diag_perf_log.inl
#include "metal_runtime_diag_perf_log.inl"

// Command pools, the init batch and retired command buffers: metal_runtime_submit_cmd_pools.inl
#include "metal_runtime_submit_cmd_pools.inl"

// MTLCommandQueue -> MTLCommandBuffer, pipeline state variants: metal_runtime_rec_cmd_buffer.inl
#include "metal_runtime_rec_cmd_buffer.inl"

// Frame probe (per-frame CPU / GPU pacing diagnostics): metal_runtime_frame_probe.inl
#include "metal_runtime_frame_probe.inl"

// Render passes and the render command encoder: metal_runtime_rec_render_encoder.inl
#include "metal_runtime_rec_render_encoder.inl"

// Skinning, LRZ stencil and compute threadgroup statistics: metal_runtime_diag_draw_stats.inl
#include "metal_runtime_diag_draw_stats.inl"

// Draws, end of encoding, the compute encoder and dispatches: metal_runtime_rec_draw_dispatch.inl
#include "metal_runtime_rec_draw_dispatch.inl"

// Present brightness probe (performance diagnostics): metal_runtime_flash_probe.inl
#include "metal_runtime_flash_probe.inl"

// presentDrawable:, commit and present pacing: metal_runtime_submit_commit.inl
#include "metal_runtime_submit_commit.inl"

}  // namespace

void surface_lost() {
    ANativeWindow* stale = nullptr;
    {
        std::lock_guard lock(g_surface_mtx);
        g_surface_epoch.fetch_add(1, std::memory_order_release);
        // A surface handed over but not yet swapped in is the one being destroyed (a quick round trip).
        stale = g_pending_window;
        g_pending_window = nullptr;
        g_surface_lost.store(true, std::memory_order_release);
    }
#ifdef __ANDROID__
    if (stale) ANativeWindow_release(stale);
#endif
    int64_t expected = 0;
    g_away_since_ns.compare_exchange_strong(expected, mono_now_ns(), std::memory_order_relaxed);
    CYP_LOGI(kTag, "Android surface destroyed: presenting paused%s", stale ? " (a surface not yet swapped in dropped)" : "");
    // Android: once surfaceDestroyed returns, no thread may touch the surface. Until 0.1.229 the swapchain stayed
    // until the game's next drawable request (docs/runtime-audit.md V1).
    std::lock_guard rel(g_surface_release_mtx);
    if (g_surface_closing || !g_vk || g_vk->device() == VK_NULL_HANDLE) return;
    const int64_t t0 = mono_now_ns();
    const bool released = release_lost_swapchain();
    CYP_LOGI(kTag, "Surface lost (app in background): swapchain %s before surfaceDestroyed returned (%.1f ms on the "
             "activity's thread), rendering continues without presenting; drawable requests wait up to 1 s each",
             released ? "released" : "already gone", static_cast<double>(mono_now_ns() - t0) / 1e6);
}

void set_present_unlocked(bool on) {
    const bool prev = g_present_unlocked.exchange(on, std::memory_order_relaxed);
    if (prev == on) return;
    g_present_mode_dirty.store(true, std::memory_order_release);
    CYP_LOGI(kTag, "Refresh-rate cap: %s (applied at the next drawable)",
             on ? "UNLOCKED - presents do not wait for the display's refresh (MAILBOX)" : "on (FIFO, vsync)");
}

bool present_unlocked_requested() { return g_present_unlocked.load(std::memory_order_relaxed); }

void surface_resized(uint32_t width, uint32_t height) {
    if (width == 0 || height == 0) return;
    g_surface_resized.store((static_cast<uint64_t>(width) << 32) | height, std::memory_order_release);
    CYP_LOGI(kTag, "Android surface resized to %ux%u: swapchain will be rebuilt at the next drawable", width, height);
}

void surface_available(ANativeWindow* window) {
    if (!window) return;
    ANativeWindow* stale = nullptr;
    {
        std::lock_guard lock(g_surface_mtx);
        stale = g_pending_window;
        g_pending_window = window;
    }
    g_surface_cv.notify_all();  // a drawable request waiting for it (wait_for_surface)
#ifdef __ANDROID__
    if (stale) ANativeWindow_release(stale);
#endif
    CYP_LOGI(kTag, "Android surface recreated: swapchain will be rebuilt at the next drawable");
}

void report_pipelines_in_flight(int crash_tid, const char* dump_dir, void (*emit)(const char*)) {
    char line[640];
    for (auto& s : g_inflight) {
        const int32_t tid = s.tid.load(std::memory_order_acquire);
        if (tid == 0) continue;
        const bool mine = tid == crash_tid;
        std::snprintf(line, sizeof(line), "  PIPELINE IN FLIGHT tid=%d%s: %s\n", tid,
                      mine ? " (crashing thread)" : "", s.desc);
        emit(line);
        // Every thread's pipeline is dumped, not only the crashing one: when several threads are inside the
        // driver's compiler at once, the fault may come from the combination rather than from one shader.
        (void)mine;
        if (!dump_dir || !dump_dir[0]) continue;
        // <tag>.spv = what the driver was compiling; <tag>.air.bc = its source (tests/test_shaders/air_corpus).
        for (int i = 0; i < 2; ++i) {
            if (!s.spv_tag[i][0]) continue;
            if (s.spv_file[i][0] || s.air_file[i][0]) {
                // Not held in memory any more: the files below have them (the .spv cache entry starts with a 40-byte
                // header and the fallback reason; fn_*.bin is the PSO-library record of the AIR function).
                std::snprintf(line, sizeof(line), "  PIPELINE IN FLIGHT: %s SPIR-V in %s | AIR in %s\n", s.spv_tag[i],
                              s.spv_file[i][0] ? s.spv_file[i] : "(memory, dumped below)",
                              s.air_file[i][0] ? s.air_file[i] : "(memory, dumped below)");
                emit(line);
            }
            const struct {
                const char* suffix;
                const void* data;
                size_t bytes;
                const char* what;
            } files[2] = {{".spv", s.spv[i], s.spv_words[i] * 4, "SPIR-V"}, {".air.bc", s.air[i], s.air_bytes[i], "AIR"}};
            for (const auto& fdesc : files) {
                if (!fdesc.data || fdesc.bytes == 0) continue;
                char path[512];
                ::mkdir(dump_dir, 0775);  // created lazily elsewhere; a crash in the PSO warm-up comes before that
                std::snprintf(path, sizeof(path), "%s/crash_%s%s", dump_dir, s.spv_tag[i], fdesc.suffix);
                const int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
                if (fd < 0) continue;
                const auto* p = static_cast<const char*>(fdesc.data);
                size_t left = fdesc.bytes;
                while (left > 0) {
                    const ssize_t n = ::write(fd, p, left);
                    if (n <= 0) break;
                    p += n;
                    left -= static_cast<size_t>(n);
                }
                ::close(fd);
                std::snprintf(line, sizeof(line), "  PIPELINE IN FLIGHT: %s %zu bytes -> %s%s\n", fdesc.what,
                              fdesc.bytes, path, left ? " [short write]" : "");
                emit(line);
            }
        }
    }
}

void on_memory_trim(int level) {
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) {
        CYP_LOGI(kTag, "onTrimMemory(%d): no GPU device yet, nothing to trim", level);
        return;
    }
    const vk::VkContext::MemoryStats ms = g_vk->memory_stats();
    g_vk->trim_memory();  // wakes the allocator's thread: it frees every empty block and the queued dedicated memory
    CYP_LOGI(kTag, "onTrimMemory(%d): GPU memory %llu MiB, of it %llu MiB free inside GPU allocator blocks: %s", level,
             static_cast<unsigned long long>(ms.device_total() >> 20),
             static_cast<unsigned long long>((ms.pool_blocks > ms.pool_used ? ms.pool_blocks - ms.pool_used : 0) >> 20),
             g_vk->suballocation_enabled()
                 ? "empty blocks freed on the allocator's thread (\"freed\" in the next GPU allocator line)"
                 : "GPU allocator off (legacy allocation), nothing to give back");
}

void on_app_background() {
    save_pipeline_cache_now(/*force=*/true, /*wait=*/false);
}

void shutdown_flush() {
    {
        // The runner's Vulkan context goes away after this: surface_lost() must not reach it (and one that is
        // releasing the swapchain right now finishes first).
        std::lock_guard rel(g_surface_release_mtx);
        g_surface_closing = true;
    }
    CYP_LOGI(kTag, "Shutdown requested: saving the pipeline cache and flushing the log");
    pso_pool_stop();  // no pool thread may be inside the driver once the device goes
    bg_stop();        // nor a background pipeline compile (metal_runtime_pso_gpl.inl)
    save_pipeline_cache_now(/*force=*/true, /*wait=*/true);
    flush_log();
    const int fd = get_log_file_fd();
    if (fd >= 0) ::fsync(fd);
}

void get_perf_stats(MetalPerfStats& out) {
    out.total_frames = g_present_count.load(std::memory_order_relaxed);
    out.total_draws = g_total_draw_count.load(std::memory_order_relaxed);
    out.fps_x10 = g_fps_x10.load(std::memory_order_relaxed);
    out.draws_per_sec = g_draws_per_sec.load(std::memory_order_relaxed);
    out.last_present_ns = g_last_present_ns.load(std::memory_order_relaxed);
    out.surface_lost = g_surface_lost.load(std::memory_order_relaxed);
    out.compiling_pipeline = g_pipeline_compile_depth.load(std::memory_order_relaxed) > 0;
    out.gpu_busy_ns = g_gpu_busy_ns_total.load(std::memory_order_relaxed);
    out.gpu_queue_busy_ns = g_stat_gpu_busy_ns.load(std::memory_order_relaxed);
    out.generated_frames = framegen::stats().generated;
    out.gpu_fault_stubs = gpu_fault_stub_count();
}

namespace bcn {
void set_force(bool on);  // metal_runtime_bcn.inl
}

void set_debug_options(const MetalDebugOptions& opts) {
    bcn::set_force(opts.bc_decode_force);
    {
        std::lock_guard lock(g_dump_mtx);
        g_debug_opts = opts;
        g_bc_forensic = opts.gpu_breadcrumbs;
        g_perf_diag = opts.perf_diagnostics;
        g_dump_dir_ready = false;
        g_dump_dir_failed = false;
    }
    fg_eco::g_on.store(opts.mtlfx_fg_eco, std::memory_order_relaxed);
    heapmem::g_on.store(opts.heap_placement, std::memory_order_relaxed);
    heapmem::g_alias.store(opts.heap_placement && opts.heap_aliasing, std::memory_order_relaxed);
    heapmem::g_small_chunks.store(opts.heap_placement && opts.heap_small_blocks, std::memory_order_relaxed);
    texmem::g_on.store(opts.texture_pool, std::memory_order_relaxed);
    g_force_shader_quirks.store(opts.force_shader_quirks, std::memory_order_relaxed);
    sync_test::g_sites.store(opts.sync_test_sites, std::memory_order_relaxed);
    sync_test::g_serial.store(opts.sync_test_serial, std::memory_order_relaxed);
    g_args_delay_frames.store(opts.args_ring_delay, std::memory_order_relaxed);
    g_depth_clamp_allowed.store(opts.depth_clamp, std::memory_order_relaxed);
    {
        // Logged at start and whenever the value changes (set_debug_options may be called again).
        static std::atomic<int> s_logged{-1};
        const int mode = opts.legacy_recording_lock ? 1 : 0;
        g_legacy_recording_lock.store(opts.legacy_recording_lock, std::memory_order_relaxed);
        if (s_logged.exchange(mode, std::memory_order_relaxed) != mode) {
            CYP_LOGI(kTag, "Recording lock mode: %s (legacy_recording_lock=%d)",
                     mode ? "LEGACY - blit copies, uploads, mipmaps, command buffer and texture creation, buffer "
                            "zeroing, replaceRegion, every commit (with the reaping) and the present's semaphore retire "
                            "take the lock exclusively, as in 0.1.222"
                          : "shared commits - blits, uploads, mipmaps and commits without a present record in recording "
                            "mode; command buffer / texture creation, buffer zeroing and the reaping take no recording "
                            "lock (own locks: g_submit_mtx, g_init_mtx, g_cmd_book_mtx); exclusive: presenting / "
                            "swapchain commits, presentDrawable:, the swapchain, the frame probe",
                     mode);
        }
    }
    {
        // docs/runtime-audit.md R1 step 5: the implementation of the shared mode (fixed at the lock's first use).
        g_vk_cmd_mtx.set_legacy_rwlock(opts.legacy_rwlock);
        static std::atomic<int> s_logged{-1};
        const int mode = g_vk_cmd_mtx.legacy_rwlock() ? 1 : 0;
        if (s_logged.exchange(mode, std::memory_order_relaxed) != mode) {
            CYP_LOGI(kTag, "Recording lock implementation: %s (legacy_rwlock=%d)",
                     mode ? "LEGACY - writer-preferring pthread rwlock, every shared acquisition an atomic on one "
                            "cache line shared by all recording threads, as up to 0.1.225"
                          : "per-thread readers - each thread counts its shared holds in its own cache line; an "
                            "exclusive locker raises the writer word and waits for the counts to drain",
                     mode);
        }
    }
    {
        // docs/runtime-audit.md R3-R6, R10: logged at start and whenever the value changes.
        static std::atomic<int> s_logged{-1};
        const int mode = opts.legacy_record_paths ? 1 : 0;
        g_legacy_record_paths.store(opts.legacy_record_paths, std::memory_order_relaxed);
        if (s_logged.exchange(mode, std::memory_order_relaxed) != mode) {
            CYP_LOGI(kTag, "Record paths mode: %s (legacy_record_paths=%d)",
                     mode ? "LEGACY - args ring allocations under g_bindless_mtx each, every dynamic state call per "
                            "draw, PSO / viewport / scissor and dispatch prologue under their own recording locks, "
                            "command pools freed, every fence polled, semaphores created per use, the global trace / "
                            "keep / compute variant maps, as in 0.1.224"
                          : "new - args ring blocks per command buffer, dynamic state diffed per field, PSO / viewport "
                            "/ scissor flushed under the draw's lock, one lock per dispatch, command pools reset and "
                            "reused, fences behind the completion thread not polled, semaphores recycled, per-command "
                            "buffer trace / keeps and per-pipeline compute variant slots",
                     mode);
        }
    }
    {
        // docs/runtime-audit.md M2: logged at start and whenever the value changes.
        static std::atomic<int> s_logged{-1};
        const int mode = opts.legacy_private_mapped ? 1 : 0;
        g_legacy_private_mapped.store(opts.legacy_private_mapped, std::memory_order_relaxed);
        if (s_logged.exchange(mode, std::memory_order_relaxed) != mode) {
            CYP_LOGI(kTag, "Private MTLBuffers: %s (legacy_private_mapped=%d)",
                     mode ? "LEGACY - host-visible mapped memory, memset zeroing below 1 MiB, -contents returns the "
                            "mapping, as up to 0.1.226"
                          : "device-local without a host mapping, zeroed on the GPU, -contents returns nil (Metal); "
                            "runtime CPU readers map on demand",
                     mode);
        }
    }
    if (!opts.depth_clamp) {
        CYP_LOGW(kTag, "DEPTH CLAMP TEST (cyport_no_depth_clamp): setDepthClipMode:Clamp is ignored, geometry "
                 "outside the depth range is clipped as on Qualcomm's driver -- diagnostic, remove the file afterwards");
    }
    if (opts.sync_test_sites != 0 || opts.sync_test_serial) {
        CYP_LOGW(kTag, "SYNC TEST (cyport_sync_test): %s%s%s%s -- diagnostic for the idle black silhouettes; "
                 "remove the file afterwards",
                 opts.sync_test_sites != 0 ? "extra barrier at: " : "",
                 sync_test::sites_text(opts.sync_test_sites).c_str(),
                 opts.sync_test_sites != 0 && opts.sync_test_serial ? "; " : "",
                 opts.sync_test_serial ? "recording into command buffers serialized by one lock" : "");
    }
    CYP_LOGI(kTag,
             "Metal debug options: dump_dir='%s' dump_all_fallback_air=%d swap_fullscreen_debug_vs=%d "
             "perf_diagnostics=%d",
             opts.dump_dir.c_str(), opts.dump_all_fallback_air ? 1 : 0, opts.swap_fullscreen_debug_vs ? 1 : 0,
             opts.perf_diagnostics ? 1 : 0);
    g_gbuffer_null_fs = opts.gbuffer_null_fs;
    if (g_gbuffer_null_fs) {
        CYP_LOGW(kTag, "EXPERIMENT (cyport_gbuffer_null_fs): G-buffer pipelines (depth + >= 3 colors, the first "
                 "A2R10G10B10_UNORM) use a constant fragment shader that only sums its varyings; textures, discard and depth "
                 "export are gone, the picture is wrong. Compare \"GPU rt\" us/draw of the G-buffer with a run without "
                 "the marker. Remove the file afterwards.");
    }
    g_gbuffer_null_vs = opts.gbuffer_null_vs;
    if (g_gbuffer_null_vs) {
        CYP_LOGW(kTag, "EXPERIMENT (cyport_gbuffer_null_vs): the same G-buffer pipelines use a vertex shader that "
                 "puts every vertex outside the clip volume (no attribute reads, nothing rasterized) and a fragment "
                 "shader without inputs: the G-buffer draws keep only their fixed cost, the world is not drawn. "
                 "Compare \"GPU rt\" us/draw with the other runs. Remove the file afterwards.");
    }
}

void set_fps_limit(uint32_t fps) {
    if (fps != 0 && fps < 5) fps = 5;
    if (fps > 240) fps = 240;
    g_fps_limit.store(fps, std::memory_order_relaxed);  // logged where it is applied (pace_next_drawable)
}

void set_low_latency(bool on) {
    if (on) {
        // Switched on while the game runs: the learned delay starts from zero again (frame_start_delay treats a
        // missing previous call as the first frame).
        std::lock_guard lk(low_latency::g_mtx);
        low_latency::g_last_ns = 0;
    }
    const bool prev = low_latency::g_on.exchange(on, std::memory_order_relaxed);
    if (prev != on) CYP_LOGI(kTag, "Low latency (no frame generation): %s", on ? "on" : "off");
}

void set_external_frame_gen_query(ExternalFrameGenQuery query) {
    external_fg::g_query.store(query, std::memory_order_release);
}

void set_game_fg(uint32_t engine) {
    if (engine >= game_fg::kEngines) engine = game_fg::kEngineAuto;
    const uint32_t pe = game_fg::g_engine.exchange(engine, std::memory_order_relaxed);
    if (pe == engine) return;
    static const char* const kNames[game_fg::kEngines] = {"MetalFX (motion vectors, else camera)", "camera reprojection",
                                                          "motion vectors", "LSFG on the frame without the interface"};
    CYP_LOGI(kTag, "Game frame generation: generator %s -> %s (interpolation)", kNames[pe], kNames[engine]);
}


PipelineWarmupResult warm_up_pipelines() { return warm_up_pipelines_impl(); }

void start_shader_pretranslation(std::vector<std::string> files) {
    if (files.empty()) return;
    std::thread([files = std::move(files)] {
        pthread_setname_np(pthread_self(), "cyp-pretrans");
        // Lowest priority: the game's own threads (and the pipeline compiles) always go first.
        setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 19);
        uint64_t hits0 = 0, stores0 = 0;
        get_shader_disk_cache_stats(hits0, stores0);
        CYP_LOGI(kTag, "Shader pre-translation: started on %zu file(s) in the background", files.size());
        const PretranslateStats st = pretranslate_metallib_files(files, nullptr);
        if (st.files_done == 0 && st.files_skipped > 0) {
            CYP_LOGI(kTag, "Shader pre-translation: nothing to do (%u file(s) done in an earlier run for this cache "
                     "variant)", st.files_skipped);
            return;
        }
        CYP_LOGI(kTag, "Shader pre-translation done in %.1f s: %u file(s) (+%u done before), %llu metallibs, %llu "
                 "functions: %llu already cached, %llu translated now (%.1f MiB SPIR-V), %llu as stubs (fallback), %llu "
                 "failed, %llu ray tracing parts left to their kernels",
                 st.seconds, st.files_done, st.files_skipped, static_cast<unsigned long long>(st.libs),
                 static_cast<unsigned long long>(st.functions), static_cast<unsigned long long>(st.cached),
                 static_cast<unsigned long long>(st.translated), st.spirv_bytes / 1048576.0,
                 static_cast<unsigned long long>(st.fallbacks), static_cast<unsigned long long>(st.failed),
                 static_cast<unsigned long long>(st.other_stages));
    }).detach();
}

namespace {
std::atomic<int> g_startup_stage{0};
std::atomic<uint32_t> g_startup_done{0};
std::atomic<uint32_t> g_startup_total{0};
}  // namespace

void set_startup_stage(StartupStage stage, uint32_t done, uint32_t total) {
    g_startup_total.store(total, std::memory_order_relaxed);
    g_startup_done.store(done, std::memory_order_relaxed);
    g_startup_stage.store(static_cast<int>(stage), std::memory_order_relaxed);
}

void get_startup_progress(int& stage, uint32_t& done, uint32_t& total) {
    stage = g_startup_stage.load(std::memory_order_relaxed);
    done = g_startup_done.load(std::memory_order_relaxed);
    total = g_startup_total.load(std::memory_order_relaxed);
}

// MTLPixelFormat -> VkFormat table: metal_runtime_pixel_formats.inl
#include "metal_runtime_pixel_formats.inl"
// BC textures decoded on the GPU where the driver has no BC: metal_runtime_bcn.inl
#include "metal_runtime_bcn.inl"
// MetalFX temporal / spatial scaler: metal_runtime_mtlfx.inl
#include "metal_runtime_mtlfx.inl"

// Metal acceleration structures on VK_KHR_acceleration_structure: metal_runtime_raytracing.inl
#include "metal_runtime_raytracing.inl"

// MetalFX classes, storage self-test, pipeline cache per driver: metal_runtime_setup_support.inl
#include "metal_runtime_setup_support.inl"

// register_metal_framework: metal_runtime_setup_register.inl
#include "metal_runtime_setup_register.inl"

}  // namespace cyport::gfx::metal
