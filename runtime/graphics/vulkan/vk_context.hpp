#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#ifdef __ANDROID__
#define VK_USE_PLATFORM_ANDROID_KHR
#endif
// Entry points come from a run-time loaded libvulkan (vk_dispatch.hpp), not from -lvulkan.
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "vk_dispatch.hpp"

struct ANativeWindow;

namespace cyport::gfx::vk {

// Uncompressed color formats a format-reinterpreting view (Metal MTLTextureUsagePixelFormatView) of an image of
// format `f` may use: same texel size and RGBA channel order, so Turnip keeps UBWC and tiling for the format list
// (a missing list or a swapped format such as BGRA forces linear, uncompressed images). Includes `f`; empty when
// `f` is outside the table.
std::vector<VkFormat> reinterpret_view_formats(VkFormat f);

// Which Vulkan driver VkContext::init loads. Empty driver_lib = the system driver.
struct VkDriverConfig {
    std::string driver_dir;  // directory holding the custom driver .so and its dependencies
    std::string driver_lib;  // file name of the custom driver HAL (e.g. vulkan.ad07XX.so)
};

struct VkAllocatedBuffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceAddress device_address = 0;
    void* mapped = nullptr;
    VkDeviceSize alloc_bytes = 0;  // device memory behind it (VkContext's memory statistics)
};

struct VkAllocatedImage {
    VkImage image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkFormat format = VK_FORMAT_UNDEFINED;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t mip_levels = 1;
    uint32_t array_layers = 1;
    VkImageLayout current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkDeviceSize alloc_bytes = 0;  // device memory behind it (VkContext's memory statistics)
};

// Placement of a new buffer / image inside a larger allocation the caller owns (Metal heaps: heapmem in
// metal_runtime.cpp). create_buffer / create_image ask `place` with the object's requirements and the memory type a
// dedicated allocation would get; true = the object is bound at out.memory + out.offset. Its VkAllocated* then has
// memory == VK_NULL_HANDLE (destroy_* leave the memory alone) and alloc_bytes = its size, outside
// memory_stats().buffers / images. false = a dedicated allocation, as without a placer. `cancel` gives the range back
// when the object could not be completed after a successful `place`.
struct MemoryPlacement {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    void* mapped = nullptr;  // host address of `offset` (set for buffers that asked for host-visible memory)
};
struct MemoryPlaceRequest {
    uint64_t handle = 0;  // the new VkBuffer / VkImage
    VkMemoryRequirements req{};
    uint32_t mem_type = 0;
    bool is_buffer = false;
    bool need_map = false;            // host-visible memory was asked for: `mapped` must be set
    bool prefers_dedicated = false;   // VkMemoryDedicatedRequirements of an image (a hint)
    bool requires_dedicated = false;  // ... (placing it is not allowed)
};
struct MemoryPlacer {
    bool (*place)(void* ctx, const MemoryPlaceRequest& r, MemoryPlacement& out) = nullptr;
    void (*cancel)(void* ctx, uint64_t handle) = nullptr;
    void* ctx = nullptr;
};

class VkContext {
public:
    VkContext() = default;
    ~VkContext();

    VkContext(const VkContext&) = delete;
    VkContext& operator=(const VkContext&) = delete;

    // driver: optional custom driver; when it cannot be loaded or vkCreateInstance fails on it, the
    // reason is logged and init continues on the system driver.
    bool init(ANativeWindow* window, uint32_t width, uint32_t height, const VkDriverConfig* driver = nullptr);
    void shutdown();

    bool create_swapchain(ANativeWindow* window, uint32_t width, uint32_t height);
    // out_result (optional) receives the raw VkResult (VK_ERROR_OUT_OF_DATE_KHR, VK_ERROR_SURFACE_LOST_KHR...).
    // timeout_ns: how long to wait for a free image (default: forever); on a timeout the result is VK_TIMEOUT /
    // VK_NOT_READY and false is returned.
    bool acquire_next_image(uint32_t& out_image_idx, VkSemaphore signal_sem, VkResult* out_result = nullptr,
                            uint64_t timeout_ns = UINT64_MAX);
    // Images to ask for beyond the surface's minimum (frame generation: several presents per game frame). Set
    // before init(); it applies to every swapchain created afterwards.
    void set_extra_swapchain_images(uint32_t n) { extra_swapchain_images_ = n; }
    // Ray tracing (docs/raytracing.md): ask init() to create the device with VK_KHR_acceleration_structure and
    // VK_KHR_ray_query. Set before init(). What the driver offers is logged either way; supports_ray_query() says
    // whether the device really got them.
    // `on_turnip`: also on Mesa Turnip, where only some builds can build large structures (see init()).
    void set_ray_query_requested(bool on, bool on_turnip = false) {
        ray_query_requested_ = on;
        ray_query_on_turnip_ = on && on_turnip;
    }
    bool supports_ray_query() const { return has_ray_query_; }
    // minAccelerationStructureScratchOffsetAlignment of the device (1 when ray queries are off).
    uint32_t accel_scratch_alignment() const { return accel_scratch_align_; }
    // Caller holds queue_mutex() (and has checked that `image_idx` belongs to the current swapchain).
    bool present(uint32_t image_idx, VkSemaphore wait_sem, VkResult* out_result = nullptr);
    // VK_GOOGLE_display_timing is on: presents carry ids and a "Display timing" line reports their times on screen.
    bool has_display_timing() const { return has_display_timing_; }
    // The swapchain's refresh cycle (vkGetRefreshCycleDurationGOOGLE), ns; 0 = unknown.
    int64_t refresh_cycle_ns() const { return refresh_cycle_ns_.load(std::memory_order_relaxed); }
    // Rebuilds the swapchain on the current surface (after OUT_OF_DATE). Caller guarantees no GPU work
    // uses the old swapchain images (device idle). width / height: the size the surface was just resized to (the
    // surface's own report lags behind a resize); 0 = take the size the surface reports.
    bool recreate_swapchain(uint32_t width = 0, uint32_t height = 0);
    // Android surface was destroyed and recreated (app went to background and back): replaces the
    // VkSurfaceKHR and swapchain. Caller guarantees the device is idle.
    bool replace_surface(ANativeWindow* window);
    // Drops the swapchain (surface going away). Caller guarantees the device is idle.
    void release_swapchain() { destroy_swapchain(); }

    bool create_buffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags mem_props,
        VkAllocatedBuffer& out_buf,
        const MemoryPlacer* placer = nullptr);  // see MemoryPlacer
    void destroy_buffer(VkAllocatedBuffer& buf);

    bool create_image(
        uint32_t width,
        uint32_t height,
        uint32_t mip_levels,
        uint32_t array_layers,
        VkFormat format,
        VkImageUsageFlags usage,
        VkImageAspectFlags aspect,
        VkAllocatedImage& out_img,
        uint32_t depth = 1,                 // > 1 creates a VK_IMAGE_TYPE_3D image (array_layers ignored)
        VkImageCreateFlags flags = 0,
        // Non-zero: usage of the default view (VkImageViewUsageCreateInfo), e.g. without STORAGE for an
        // sRGB view of an EXTENDED_USAGE image whose storage access goes through a UNORM view.
        VkImageUsageFlags view_usage = 0,
        // MUTABLE_FORMAT image whose views may use any format of reinterpret_view_formats(format)
        // (Metal MTLTextureUsagePixelFormatView); otherwise only the sRGB <-> UNORM twin is listed.
        bool reinterpret_views = false,
        const MemoryPlacer* placer = nullptr);  // see MemoryPlacer
    void destroy_image(VkAllocatedImage& img);

    // Device memory blocks a MemoryPlacer sub-allocates from (counted as memory_stats().heaps). With buffer device
    // addresses on, blocks carry the device-address flag (buffers placed in them need it).
    bool allocate_block(VkDeviceSize size, uint32_t mem_type, VkDeviceMemory& out);
    void* map_block(VkDeviceMemory mem, VkDeviceSize size);  // the whole block; nullptr on failure
    void free_block(VkDeviceMemory mem, VkDeviceSize size, bool mapped);
    VkDeviceSize buffer_image_granularity() const { return buffer_image_granularity_; }

    VkCommandBuffer begin_one_time_commands();
    void end_one_time_commands(VkCommandBuffer cmd);

    uint32_t find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const;

    // Device memory currently allocated through create_buffer / create_image, in bytes. On this SoC it is system
    // RAM, and the vendor's memory manager counts it against the app (ColorOS killed the game at about 5.2 GB in
    // log 223943), but only the mapped part of the buffers shows up in the process's RSS.
    struct MemoryStats {
        uint64_t buffers = 0;         // all buffers
        uint64_t buffers_mapped = 0;  // of them host-visible (mapped: part of RSS once touched)
        uint64_t images = 0;
        uint64_t heaps = 0;         // blocks of placed resources (allocate_block)
        uint64_t heaps_mapped = 0;  // of them mapped
    };
    MemoryStats memory_stats() const {
        return {mem_buffers_.load(std::memory_order_relaxed), mem_buffers_mapped_.load(std::memory_order_relaxed),
                mem_images_.load(std::memory_order_relaxed), mem_heaps_.load(std::memory_order_relaxed),
                mem_heaps_mapped_.load(std::memory_order_relaxed)};
    }

    // What vkAllocateMemory / vkFreeMemory cost, by what the memory is for (docs/optimization-audit-5.md, M9: the
    // "Memory allocations" line). Log 220507 had single allocations of 45-97 ms while the world streamed in; this
    // says which allocations they are (kind, size, memory type) before any sub-allocator is written for them.
    enum AllocKind : uint8_t { kAllocBuffer = 0, kAllocImage = 1, kAllocBlock = 2, kAllocKinds = 3 };
    static constexpr int kAllocTimeBuckets = 6;  // < 0.1, < 0.5, < 2, < 8, < 32, >= 32 ms
    static constexpr int kAllocSizeBuckets = 6;  // < 64 KiB, < 1, < 4, < 16, < 64, >= 64 MiB
    struct AllocSlow {                           // one call of >= 2 ms
        int64_t end_ns = 0;                      // steady_ns() when the call returned
        uint32_t us = 0;
        uint64_t bytes = 0;
        uint8_t kind = 0, mem_type = 0;
        bool is_free = false;
        int tid = 0;
    };
    struct AllocWindow {
        uint64_t n[kAllocKinds] = {}, ns[kAllocKinds] = {}, bytes[kAllocKinds] = {};
        uint64_t free_n[kAllocKinds] = {}, free_ns[kAllocKinds] = {};
        uint64_t time_hist[kAllocTimeBuckets] = {};  // allocations only
        uint64_t size_hist[kAllocSizeBuckets] = {};  // allocations only
        uint64_t size_ns[kAllocSizeBuckets] = {};    // their time by size bucket
        uint64_t max_ns = 0, free_max_ns = 0;
        std::vector<AllocSlow> slow;  // the longest calls of the window (at most kAllocSlowKept), any order
    };
    static constexpr size_t kAllocSlowKept = 12;
    // The counts since the last call (the caller logs them), then starts a new window.
    AllocWindow take_alloc_window();
    // Time spent in vkAllocateMemory + vkFreeMemory over the run, all threads (per-frame deltas: long frames).
    uint64_t alloc_busy_ns() const { return alloc_busy_ns_.load(std::memory_order_relaxed); }
    static int64_t now_ns() { return steady_ns(); }

    // Replaces the (empty) pipeline cache with one seeded from `path` when the file exists and its
    // header matches this device/driver. Call before any pipeline is created.
    bool load_pipeline_cache(const std::string& path);
    // Writes the current pipeline cache to `path` (via a temp file + rename). Thread-safe.
    bool save_pipeline_cache(const std::string& path);
    VkInstance instance() const { return instance_; }
    VkPhysicalDevice physical_device() const { return physical_device_; }
    VkDevice device() const { return device_; }
    VkQueue graphics_queue() const { return graphics_queue_; }
    // External synchronisation of graphics_queue() (vkQueueSubmit, vkQueuePresentKHR, vkQueueWaitIdle,
    // vkDeviceWaitIdle). end_one_time_commands() and shutdown() take it themselves; every other queue user, present()
    // included, holds it around the call. Lock order: the Metal runtime's recording lock (g_vk_cmd_mtx) first, then this one.
    std::mutex& queue_mutex() { return queue_mtx_; }
    uint32_t graphics_queue_family() const { return graphics_qf_; }
    VkCommandPool command_pool() const { return command_pool_; }
    VkPipelineCache pipeline_cache() const { return pipeline_cache_; }

    VkSwapchainKHR swapchain() const { return swapchain_; }
    VkFormat swapchain_format() const { return swapchain_format_; }
    // Swapchain images were created with TRANSFER_SRC (the surface supports it): pixels can be read back.
    bool swapchain_readable() const { return swapchain_readable_; }
    // The swapchain's size in the orientation the user sees (landscape on the phone). The images themselves are
    // swapchain_image_extent(): with pre-rotation on they are in the panel's natural (portrait) orientation.
    VkExtent2D swapchain_extent() const { return swapchain_extent_; }
    VkExtent2D swapchain_image_extent() const { return swapchain_image_extent_; }
    // Pre-rotation: 0 = none (the compositor rotates), 1 / 2 / 3 = the images hold the picture turned 90 / 180 / 270
    // degrees clockwise (preTransform = currentTransform), and whoever writes them must draw it turned.
    uint32_t swapchain_rotation() const { return swapchain_rotation_; }
    // Off: preTransform IDENTITY as before 0.1.172 (marker cyport_no_prerotate). Call before init().
    void set_prerotate(bool on) { prerotate_ = on; }
    // True once after the display orientation stopped matching the swapchain's pre-rotation (the phone was turned
    // over): the caller rebuilds the swapchain.
    bool take_rotation_stale() { return rotation_stale_.exchange(false, std::memory_order_acq_rel); }
    const std::vector<VkImage>& swapchain_images() const { return swapchain_images_; }
    const std::vector<VkImageView>& swapchain_views() const { return swapchain_views_; }

    // "system" or "custom:<driver_lib>" — the driver the instance was actually created on.
    const std::string& driver_label() const { return driver_label_; }

    bool supports_dynamic_rendering() const { return has_dynamic_rendering_; }
    bool supports_bda() const { return has_bda_; }
    bool supports_depth_clip_control() const { return has_depth_clip_control_; }
    bool depth_bias_clamp_enabled() const { return has_depth_bias_clamp_; }
    // dualSrcBlend: Metal [[color(0), index(1)]] outputs and MTLBlendFactorSource1* blend factors.
    bool dual_src_blend_enabled() const { return has_dual_src_blend_; }
    bool depth_clamp_dynamic_enabled() const { return has_dyn_depth_clamp_; }
    // MTLSamplerDescriptor.maxAnisotropy > 1 / MTLSamplerAddressModeMirrorClampToEdge.
    bool sampler_anisotropy_enabled() const { return has_sampler_aniso_; }
    float max_sampler_anisotropy() const { return max_sampler_aniso_; }
    bool sampler_mirror_clamp_enabled() const { return has_mirror_clamp_; }

    // VK_EXT_device_fault: after VK_ERROR_DEVICE_LOST, logs the driver's fault report (faulting GPU
    // virtual addresses with their access type, vendor fault codes) and returns the non-zero reported
    // addresses. No-op (empty result) without the extension.
    std::vector<uint64_t> log_device_fault();

    // VK_KHR_pipeline_executable_properties enabled: pipelines created with
    // VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR report the driver's compile statistics.
    bool supports_executable_stats() const { return has_exec_props_; }
    // The driver the runtime was developed against (Mesa Turnip). Used only to leave its shaders exactly as they
    // are where another driver needs something requested explicitly.
    bool is_mesa_turnip() const { return driver_is_turnip_; }
    // "VS[mwpc=4 ic=2310 ...] Binning VS[...] FS[...]": every executable of `pipe` with its statistics, names
    // shortened to the initials of their words (the full names are logged once, as a legend). Empty when the
    // extension is off or the pipeline has no statistics.
    std::string pipeline_executable_stats(VkPipeline pipe);
    // Internal representations of a pipeline created with VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR:
    // (executable name, representation name, text) for every representation whose name contains `ir_filter`
    // (e.g. "Assembly"). Empty when unsupported.
    struct ExecutableIr {
        std::string executable;
        std::string name;
        std::string text;
    };
    std::vector<ExecutableIr> pipeline_executable_ir(VkPipeline pipe, const char* ir_filter);

private:
    void destroy_swapchain();
    static int64_t steady_ns();  // CLOCK_MONOTONIC, the clock of VK_GOOGLE_display_timing on Android
    // vkAllocateMemory / vkFreeMemory through these: they feed take_alloc_window().
    VkResult alloc_memory(const VkMemoryAllocateInfo& mai, VkDeviceMemory& out, AllocKind kind);
    void free_memory(VkDeviceMemory mem, VkDeviceSize bytes, AllocKind kind);
    void note_alloc_call(AllocKind kind, uint64_t bytes, uint32_t mem_type, int64_t t0, int64_t t1, bool is_free);
    std::mutex alloc_stats_mtx_;
    AllocWindow alloc_win_;
    std::atomic<uint64_t> alloc_busy_ns_{0};
    void collect_display_timing_locked(int64_t now);
    // Loads the loader (custom first when configured), creates instance_. Logs every fallback.
    bool create_instance(const std::vector<const char*>& inst_exts, const VkDriverConfig* driver);

    std::string driver_label_;

    VkInstance instance_ = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
    VkDevice device_ = VK_NULL_HANDLE;
    VkQueue graphics_queue_ = VK_NULL_HANDLE;
    std::mutex queue_mtx_;
    uint32_t graphics_qf_ = 0;
    VkCommandPool command_pool_ = VK_NULL_HANDLE;
    VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;

    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swapchain_format_ = VK_FORMAT_B8G8R8A8_UNORM;
    bool swapchain_readable_ = false;
    uint32_t extra_swapchain_images_ = 0;
    VkExtent2D forced_extent_{0, 0};  // one-shot size for the next create_swapchain (recreate_swapchain(w, h))
    VkExtent2D swapchain_extent_{0, 0};
    VkExtent2D swapchain_image_extent_{0, 0};
    uint32_t swapchain_rotation_ = 0;
    VkSurfaceTransformFlagBitsKHR swapchain_pre_transform_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    VkSurfaceTransformFlagBitsKHR swapchain_created_for_ = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;  // currentTransform then
    bool prerotate_ = true;
    std::atomic<bool> rotation_stale_{false};
    std::atomic<int64_t> last_transform_check_ns_{0};
    std::vector<VkImage> swapchain_images_;
    std::vector<VkImageView> swapchain_views_;

    VkPhysicalDeviceMemoryProperties mem_props_{};
    bool has_dynamic_rendering_ = false;
    bool has_bda_ = false;
    bool has_depth_clip_control_ = false;
    bool has_depth_bias_clamp_ = false;
    bool has_dual_src_blend_ = false;
    bool has_dyn_depth_clamp_ = false;
    bool has_sampler_aniso_ = false;
    float max_sampler_aniso_ = 1.0f;
    bool has_mirror_clamp_ = false;
    bool has_headless_ = false;
    bool has_device_fault_ = false;
    bool has_exec_props_ = false;
    bool ray_query_requested_ = false;
    bool ray_query_on_turnip_ = false;
    bool has_ray_query_ = false;
    uint32_t accel_scratch_align_ = 1;
    bool driver_is_turnip_ = false;
    std::atomic<bool> exec_legend_logged_{false};
    std::atomic<uint64_t> mem_buffers_{0}, mem_buffers_mapped_{0}, mem_images_{0}, mem_heaps_{0}, mem_heaps_mapped_{0};
    VkDeviceSize buffer_image_granularity_ = 1;
    std::atomic<size_t> last_saved_cache_size_{0};

    // VK_GOOGLE_display_timing (present / collect_display_timing_locked; all dt_ fields under queue_mtx_).
    bool has_display_timing_ = false;
    PFN_vkGetRefreshCycleDurationGOOGLE get_refresh_cycle_ = nullptr;
    PFN_vkGetPastPresentationTimingGOOGLE get_past_timing_ = nullptr;
    std::atomic<int64_t> refresh_cycle_ns_{0};
    static constexpr uint32_t kDtCalls = 64;
    struct DtCall {
        uint32_t id = 0;
        int64_t call_ns = 0;
    };
    DtCall dt_calls_[kDtCalls] = {};
    uint32_t dt_present_id_ = 0, dt_last_id_ = 0;
    int64_t dt_last_actual_ns_ = 0, dt_win_start_ns_ = 0, dt_refresh_checked_ns_ = 0;
    uint64_t dt_frames_ = 0, dt_late_ = 0, dt_iv_n_ = 0, dt_lat_n_ = 0;
    uint64_t dt_refreshes_[5] = {};
    double dt_iv_sum_ms_ = 0.0, dt_iv_min_ms_ = 0.0, dt_iv_max_ms_ = 0.0, dt_lat_sum_ms_ = 0.0, dt_lat_max_ms_ = 0.0;
};

}  // namespace cyport::gfx::vk
