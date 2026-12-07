#pragma once

#include <string>

#include "../../loader/symbol_resolver.hpp"
#include "../vulkan/vk_context.hpp"

namespace cyport::gfx::metal {

// Initializes the Metal->Vulkan translation layer against an initialized VkContext
// and registers MTLCreateSystemDefaultDevice, MTLCopyAllDevices, and all MTL*/CAMetalLayer
// Objective-C classes and selectors into objc_runtime and SymbolResolver.
void register_metal_framework(loader::SymbolResolver& resolver, vk::VkContext* vk_ctx);

struct MetalPerfStats {
    uint64_t total_frames = 0;
    uint64_t total_draws = 0;
    uint32_t fps_x10 = 0;
    uint32_t draws_per_sec = 0;
    int64_t last_present_ns = 0;       // steady_clock time of the last present (0 = none yet)
    bool surface_lost = false;         // app in the background: no presents expected
    bool compiling_pipeline = false;   // some thread is inside vkCreate*Pipelines right now
    uint64_t gpu_busy_ns = 0;          // cumulative GPU execution time of our command buffers (timestamps)
    // Cumulative time the GPU had our work, from the CPU side (max(submit, previous completion) -> completion of each
    // command buffer). Always collected, unlike the timestamps (performance diagnostics only): the HUD's GPU load
    // when kgsl sysfs is closed to apps.
    uint64_t gpu_queue_busy_ns = 0;
    uint64_t generated_frames = 0;     // frames made by frame generation and presented in addition to total_frames
    uint32_t gpu_fault_stubs = 0;      // shaders running as stubs after GPU faults (gpu_faults.txt): picture incomplete
};

void get_perf_stats(MetalPerfStats& out);

// Android surface lifecycle (JNI). surface_lost(): the SurfaceView went away (app in the background); called from
// surfaceDestroyed, it releases the swapchain before it returns (GPU idle first). Until surface_available() hands over
// the new window (acquired by the caller, ownership passes to the Metal layer; it is swapped in on the render thread),
// nextDrawable waits up to 1 s for it and returns nil, as Metal does when no drawable comes.
void surface_lost();
void surface_available(ANativeWindow* window);
// The same window now has buffers of another size (the launcher switched between "render size, the phone scales" and
// "output size, the runtime upscales"): the swapchain is rebuilt at that size at the next drawable, and frames are
// composited into it whenever it differs from the game's own size.
void surface_resized(uint32_t width, uint32_t height);
// In-game setting (0.1.271): presents stop waiting for the display's refresh (swapchain MAILBOX instead of FIFO). FIFO
// caps the game's FSR 3 frame generation at half the refresh rate. Any thread, before or while the game runs; the
// swapchain is rebuilt at the next drawable.
void set_present_unlocked(bool on);
bool present_unlocked_requested();  // the last set_present_unlocked value (the runner seeds VkContext with it)

// Shader bring-up diagnostics. Must be set before register_metal_framework().
struct MetalDebugOptions {
    // Directory for shader dumps (empty = no dumps). Vertex/fragment functions used in a
    // swapchain render pass are always dumped here as <seq>_<name>_<stage>_<hash>.{spv,air.bc}.
    std::string dump_dir;
    // Additionally dump AIR bitcode of every function whose AIR->SPIR-V lowering fell back to a stub.
    bool dump_all_fallback_air = false;
    // In swapchain passes, draws whose fragment shader is a fallback stub use a fullscreen-triangle
    // vertex stub instead of the real vertex shader. Expected result: magenta screen when the
    // swapchain/present path works (isolates "present broken" vs "vertex shader broken").
    bool swap_fullscreen_debug_vs = false;
    // Persistent VkPipelineCache file (empty = in-memory only). Loaded at register_metal_framework().
    std::string pipeline_cache_path;
    // Forensic GPU breadcrumbs: after every dispatch / render pass the GPU writes a sequence number (fill behind an
    // execution barrier), so a DEVICE_LOST report names the faulting unit; per-unit timestamps in every frame.
    // Costs GPU time (serializes the GPU at every unit). Off: timestamps only, sampled every 8th frame.
    bool gpu_breadcrumbs = false;
    // BC textures decoded on the GPU even though the driver samples BC: the path a driver without
    // textureCompressionBC (Mali) always takes. No launcher switch since 0.1.282 (developer use only); read when the
    // first texture is created.
    bool bc_decode_force = false;
    // Performance diagnostics (launcher switch): sampled GPU timestamps ("GPU profile" / "GPU top" log lines),
    // driver shader statistics and ir3 dumps of hot pipelines. Off removes their GPU and CPU cost.
    bool perf_diagnostics = true;

    // PSO library (empty = off): every pipeline state the game creates is recorded here, version independent,
    // so warm_up_pipelines() can rebuild them into the VkPipelineCache before the game starts.
    std::string pso_library_dir;
    // Measurement only (marker file cyport_gbuffer_null_fs): G-buffer pipelines (depth + >= 3 colors, the first
    // A2R10G10B10_UNORM)
    // get a constant fragment shader with the same varyings, to measure what the game's fragment shaders cost there.
    // The picture is wrong while it is on.
    bool gbuffer_null_fs = false;
    // Measurement only (marker file cyport_gbuffer_null_vs): the same pipelines get a vertex shader that puts every
    // vertex outside the clip volume and a fragment shader without inputs, so only the fixed cost of each draw is
    // left. Nothing of the G-buffer is drawn while it is on.
    bool gbuffer_null_vs = false;
    // The game's MetalFX frame generation (docs/metalfx_frame_interpolation.md). Up to 0.1.197 the words of the marker
    // file cyport_metalfx_framegen changed these values; since 0.1.198 nothing does (the runner leaves the
    // defaults), the other paths stay for a later setting. (mtlfx_fg_timed, the extrapolation mode's real frames at the
    // game's clock, went with that mode in 0.1.235.)
    // Battery saver ("eco"): while the game's frame generation runs, game frames are limited to a whole number of
    // display refreshes per shown frame (on 120 Hz: 30 / 20 / 15 game fps = 60 / 40 / 30 shown), picked from the
    // measured GPU load so it stays below ~75%, and moved down / up as the phone heats up and cools down. Less GPU work
    // for about the picture rate the game had without frame generation.
    bool mtlfx_fg_eco = false;
    // Experimental (marker file cyport_heap_placement, docs/optimization-audit-4.md P6): resources the game makes
    // from an automatic MTLHeap are placed in memory blocks the heap owns; with the word "alias" in the file,
    // makeAliasable also lets later resources of the heap reuse their memory (as on a Mac). 0.1.177 / 0.1.178 had both
    // on by default and showed garbage on world textures in a run (log 212245). Off: every heap resource gets its own
    // allocation and makeAliasable does nothing, as up to 0.1.176.
    bool heap_placement = false;
    bool heap_aliasing = false;
    bool heap_small_blocks = false;  // 16 MiB heap blocks instead of 32 (the low-memory default, docs/memory-8gb.md)
    // Texture memory pool (docs/optimization-audit-5.md P10): textures up to 4 MiB the game streams in (no
    // RenderTarget / ShaderWrite usage, not from an MTLHeap) share 32 MiB memory blocks instead of one
    // vkAllocateMemory each; a freed range is zeroed on the GPU before reuse. false = the marker file
    // cyport_no_texture_pool (one allocation per texture, as up to 0.1.188).
    bool texture_pool = true;
    // A game function whose SPIR-V is in the shader disk cache does not keep its VkShaderModule: the driver's module
    // is a second copy of the SPIR-V (~90 MiB over 2600 functions). Pipelines are compiled from a module made from
    // the cache entry for that compile (fn_module_for_compile). false = the marker file cyport_keep_shader_modules
    // (every function keeps its module).
    bool shader_modules_on_disk = true;
    // newRenderPipelineStateWithDescriptor: returns at once and a pool of compile threads builds the VkPipeline; the
    // first draw with the PSO waits for it, or compiles it itself when no pool thread has started it yet. The game asks
    // for PSOs one at a time from one loader thread, so new areas compiled on one core (log 102856: 27 windows of 10 s
    // with ~10 s of compiling). Off by default since 0.1.269 (the marker file cyport_async_pso_compile turns it on):
    // the game creates PSOs on its loader thread ahead of their use and waits for each, so a compile inside the call
    // never reached the render thread; with the pool the game handed PSOs to the render thread before they were
    // compiled and that thread waited instead (hitches while driving, 0.1.267 / 0.1.268).
    bool async_render_pso = false;
    // 0.1.270 (metal_runtime_pso_gpl.inl): a render PSO whose full pipeline is not in the pipeline cache (asked with
    // FAIL_ON_PIPELINE_COMPILE_REQUIRED) is linked from per-stage pipeline libraries (VK_EXT_graphics_pipeline_library:
    // each shader compiled once, the link takes milliseconds) and the full, optimised pipeline is compiled by a
    // low-priority background thread and replaces it when ready. The game's call still returns a finished PSO.
    // false = the marker file cyport_no_pipeline_library (every PSO compiled in full inside the call, as before).
    bool pipeline_library = true;
    // 0.1.270: newComputePipelineState queues background compiles of the threadgroup sizes the PSO library recorded
    // for the function (or the most common size of this run), so the first dispatch finds them ready instead of
    // compiling on the render thread. false = the marker file cyport_no_compute_precompile.
    bool compute_precompile = true;
    // DIAGNOSTIC (marker file cyport_sync_test, idle black silhouettes, docs/optimization-audit-4.md P6): sites of
    // an extra full barrier, bits 1 = before every render pass, 2 = after every render pass, 4 = before every
    // dispatch, 8 = before every blit copy (word "barriers" = all four); 16 = at every render pass start only what the
    // pass's external dependency lacks. sync_test_serial: recording into command buffers serialized by one lock.
    // Off by default.
    uint32_t sync_test_sites = 0;
    bool sync_test_serial = false;
    // DIAGNOSTIC (marker file cyport_args_ring_delay, 2026-12-05, Adreno 830 DEVICE_LOST hunt): an args ring chunk is
    // reused only this many presents after its retire ticket was made (0 = as soon as the GPU finished with it).
    uint32_t args_ring_delay = 0;
    // Workaround for Mesa issue 17166 (Adreno 830 + Turnip: a large direct indexed draw hangs the GPU, "RBBM: GPC
    // error"): marker file cyport_split_indexed_draws (Cp2077Markers::split_indexed_draws). 0 = decided at
    // register_metal_framework by the GPU and driver (indexed_draw_split.hpp, draw_split::decide), 1 = off, 2 = forced
    // on with a barrier between chunks, 3 = forced on without it. Threshold in indices, 0 = 6144.
    uint32_t split_indexed_draws = 0;
    uint32_t split_indexed_threshold = 0;
    // ARM Mali only: forensic runs (GPU breadcrumbs) record each draw's buffer arguments on the CPU (Mali has no
    // VK_AMD_buffer_marker), so a DEVICE_LOST fault pointer found in game memory can be traced to the draws that were
    // given it. false = marker file cyport_no_mali_draw_records.
    bool mali_draw_records = true;
    // DIAGNOSTIC (marker file cyport_no_depth_clamp, 0.1.195, black strands over trees on Turnip only):
    // setDepthClipMode:Clamp is ignored and geometry outside the depth range is clipped, as on Qualcomm's driver
    // (it has no dynamic depth clamp). Pipelines stay the same (the state is still dynamic, only its value is off).
    bool depth_clamp = true;
    // DIAGNOSTIC (marker file cyport_shader_quirks): translate shaders as for Qualcomm's driver on any driver.
    // Bits as in the shader cache suffix "_q<mask>": 1 = SIMD-group reductions without clustered subgroup operations,
    // 2 = u64 split by OpUConvert + shift instead of OpBitcast, 8 = broadcasts never read a lane that is not running.
    // Fog and lighting are wrong on Turnip and right on Qualcomm (2026-11-26); this tells whether Turnip's variant of
    // the translation is the cause. 0 = what the driver needs (Turnip: none of them).
    uint32_t force_shader_quirks = 0;
    // A/B switch for the recording lock (docs/runtime-audit.md, R1 step 2.1, 2026-11-30): blit encoder copies, buffer ->
    // texture uploads and mipmap generation record in recording mode (shared lock + their command buffer) and no
    // longer stop every other recording thread. true = they take the lock exclusively again, exactly as up to 0.1.214
    // (for comparing frame times, or if rendering breaks). The "Recording lock" log line names the mode.
    bool legacy_recording_lock = false;
    // A/B switch for the per-draw / per-dispatch recording paths (docs/runtime-audit.md, phase 2 item 4: R3 R4 R5 R6
    // R10, 2026-11-30). false = the args ring hands each command buffer blocks it fills without a lock, only changed
    // dynamic raster state is sent, pipeline / viewport / scissor go out with the next draw under its lock, a dispatch
    // takes the recording lock once, command pools are reset and their command buffers reused, fences the completion
    // thread passed are not polled again, present semaphores are recycled, and the per-encoder global mutexes (trace,
    // cbsync, compute variants) are skipped on the common path. true = all of these as in 0.1.224. The "Record paths"
    // log line names the mode.
    bool legacy_record_paths = false;
    // A/B switch for the implementation of the recording lock's shared mode (docs/runtime-audit.md, R1 step 5,
    // 2026-12-01). false = a per-thread reader count (no cache line shared by the recording threads); true = the
    // writer-preferring pthread rwlock as up to 0.1.225. Takes effect only before the lock's first use (set it before
    // the game starts). The "Recording lock" log line names it.
    bool legacy_rwlock = false;
    // A/B switch for Private MTLBuffers (docs/runtime-audit.md M2, 2026-12-01). false = a Private buffer gets
    // device-local memory without a host mapping, is zeroed on the GPU and -contents returns nil, as on a Mac; the rare
    // CPU reader inside the runtime maps it on demand (VkContext::map_lazily). true = mapped host-visible memory, zeroed
    // by memset below 1 MiB, -contents returns the mapping, as up to 0.1.226. Applies to buffers created afterwards.
    bool legacy_private_mapped = false;
};
void set_debug_options(const MetalDebugOptions& opts);

struct PipelineWarmupResult {
    uint32_t recorded = 0;  // pipeline states in the PSO library
    uint32_t pending = 0;   // states not yet in the current VkPipelineCache
    uint32_t built = 0;
    uint32_t failed = 0;
    uint32_t skipped = 0;   // a shader of the state is missing from the library
    double seconds = 0.0;
};
// Builds every pipeline recorded in the PSO library that the persisted VkPipelineCache does not contain yet,
// then saves the cache (so the game's own vkCreate*Pipelines calls are cache hits, not render-thread stalls).
// Call after register_metal_framework() and before the game creates its first pipeline. Blocks; progress is
// logged ("PSO warm-up: ...") every 1.5 s.
PipelineWarmupResult warm_up_pipelines();

// Ahead-of-time shader translation (0.1.292): one background thread (cyp-pretrans, nice 19) translates every function
// of the given metallib container files (the game's shader caches, read only) into the SPIR-V disk cache, so a shader
// the game meets for the first time costs only the driver's compile. Returns at once; each file is walked once per
// cache variant (pretranslated.txt in the cache). Logs "Shader pre-translation: ..." when done.
void start_shader_pretranslation(std::vector<std::string> files);

// What the runtime is busy with before the game's first frame, for the launcher's on-screen note (the screen is
// black until then, which looks like a hang during a long PSO warm-up). done / total are 0 for stages without a count.
enum class StartupStage : int {
    None = 0,
    WarmupShaders = 1,    // PSO warm-up: translating / loading the recorded shaders
    WarmupPipelines = 2,  // PSO warm-up: the driver compiles the recorded pipelines
    LoadingGame = 3,      // mapping the game image and running its static initializers
    GameStarting = 4,     // the game's own start-up, until it presents a frame
};
void set_startup_stage(StartupStage stage, uint32_t done = 0, uint32_t total = 0);
void get_startup_progress(int& stage, uint32_t& done, uint32_t& total);

// Frame rate limit of the game (0 = off, otherwise 5..240 fps): nextDrawable waits so that frames start at least
// 1/fps apart. Any thread, before or while the game runs; takes effect at the next frame.
void set_fps_limit(uint32_t fps);

// Low latency without frame generation (launcher / in-game panel; off by default since 0.1.198, before that on unless
// the marker file cyport_no_low_latency existed): the game's next frame starts only as early as the GPU can begin
// it (the committing thread sleeps after each present by a delay learned from how long the frame's first GPU work
// queued), so its input is not a GPU frame old when the GPU draws it. Costs fps when the GPU is the limit (logs
// 204159 / 204758: ~6 fps). Any thread, before or while the game runs; takes effect at the next frame.
void set_low_latency(bool on);

// The game's own frame generation (its "MetalFX" Frame Generation setting; docs/metalfx_frame_interpolation.md,
// section 9), launcher / in-game panel, any thread, before or while the game runs; takes effect at the next frame.
// engine: what makes the generated frame -
//   0 = auto: by the game's motion vectors when the frame has them (MetalFX upscaler on), else by the camera;
//   1 = camera reprojection (the camera matrices and depth; objects that move by themselves stay where they are);
//   2 = the game's motion vectors (taken from the MetalFX upscaler; camera reprojection when there are none);
//   3 = LSFG (the player's Lossless.dll) on the game's frame without the interface; frames it cannot make (no DLL,
//       engine not ready) are made by motion vectors or the camera.
// Every generator interpolates: the frame between the previous and the real frame, shown before it (half a game frame
// of latency, no guessing). The extrapolation mode (0.1.162-0.1.234) was removed in 0.1.235.
void set_game_fg(uint32_t engine);
// One line for the in-game panel: which generator made the recent generated frames, "" when the game's frame
// generation has not run in this session.
std::string game_fg_status_text();


// The game's MetalFX temporal upscaler (its "MetalFX" resolution scaling) has two implementations (0.1.237):
// 0 = ours (TAAU + RCAS, shaders/mtlfx_upscale.comp + mtlfx_rcas.comp), 1 = Snapdragon Game Super Resolution 2
// (shaders/sgsr2_*.comp). Launcher / in-game panel, any thread, before or while the game runs; the next encode switches
// and starts the new implementation's history afresh.
void set_mtlfx_upscaler(uint32_t impl);
struct MtlfxUpscaleState {
    uint32_t chosen = 0;     // set_mtlfx_upscaler
    bool active = false;     // a temporal encode within the last 2 s (the game uses the MetalFX upscaler)
    uint32_t impl = 0;       // implementation of the last temporal encode (SGSR 2 falls back to ours without vectors)
    uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0;  // its frame -> output size
};
void get_mtlfx_upscale_state(MtlfxUpscaleState& out);
// Called on the encoding thread at every encode of a MetalFX temporal scaler, before our implementation runs:
// tex_w / tex_h = its color input texture (the largest frame the scaler takes), content_w / content_h = the frame drawn
// in it this time (inputContentWidth / Height), out_w / out_h = the output. The runner fills the game's FSR 3 frame
// generation sizes from it when the MetalFX upscaler runs instead of FSR 3's (0.1.247). nullptr = none.
using MtlfxTemporalHook = void (*)(uint32_t tex_w, uint32_t tex_h, uint32_t content_w, uint32_t content_h,
                                   uint32_t out_w, uint32_t out_h);
void set_mtlfx_temporal_hook(MtlfxTemporalHook hook);

// Frame generation that runs outside this layer and presents two drawables per game frame: the game's own FSR 3 frame
// generation (the runner reads whether its GPU layer is on). The frame rate limit counts game frames, so while this
// answers true it allows two drawables per game frame, as it does for the game's MetalFX frame interpolation (0.1.249;
// before, a 30 fps limit held FSR 3 frame generation at 30 shown frames, 15 of the game). Asked from nextDrawable at
// most every 100 ms, only while a limit is set. nullptr = none.
using ExternalFrameGenQuery = bool (*)();
void set_external_frame_gen_query(ExternalFrameGenQuery query);

// The app went to the background (Android onPause): pipelines compiled since the last save are written to the
// VkPipelineCache file on a worker thread, because the process may be killed while it is not visible.
void on_app_background();
// Android onTrimMemory(level) (docs/runtime-audit.md V1): the GPU allocator frees its empty blocks at once and the
// dedicated memory queued for freeing; logged with the level and what was given back.
void on_memory_trim(int level);
// Orderly exit requested by the launcher (Back twice / the game returned): saves the pipeline cache if it has new
// entries and flushes the log. Blocks until both are on disk (bounded by the cache write); the caller then ends
// the process.
void shutdown_flush();

// Maps Apple MTLPixelFormat enum to VkFormat (unmapped formats log once and return RGBA8Unorm).
VkFormat mtl_pixel_format_to_vk(uint64_t mtl_fmt);
// Metal enum name without the "MTLPixelFormat" prefix ("?" when unknown).
const char* mtl_pixel_format_name(uint64_t mtl_fmt);

// Diagnostics: "MTLBuffer(len=..) +0x.." when `p` points into the CPU mapping (contents) of a live MTLBuffer,
// "not in an MTLBuffer" otherwise.
std::string describe_host_pointer(const void* p);

// Crash forensics (called from the SIGSEGV handler): prints every vkCreate*Pipelines call in flight
// ("PIPELINE IN FLIGHT ...": stages, shader tags, pipeline state) through `emit`, and writes the SPIR-V
// and source AIR of the crashing thread's pipeline to <dump_dir>/crash_<stage>_<hash>.spv / .air.bc
// (dump_dir may be null).
// Uses no locks or allocation.
void report_pipelines_in_flight(int crash_tid, const char* dump_dir, void (*emit)(const char*));

}  // namespace cyport::gfx::metal
