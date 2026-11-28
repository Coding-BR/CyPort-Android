#include "metal_api.hpp"
#include "metal_shaders.hpp"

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

#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <pthread.h>

#include "../../core/logger.hpp"
#include "../../core/thread_annotations.hpp"
#include "../../objc/objc_runtime.hpp"
#include "../../frameworks/frameworks_core.hpp"
#include "../framegen/lsfg_host.hpp"
#include "../vulkan/perf_hint.hpp"

#include <condition_variable>
#include <deque>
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

namespace {

constexpr const char* kTag = "CYP_MTL";

vk::VkContext* g_vk = nullptr;

// MTLStructs matching Apple ARM64 Metal ABI
struct MTLClearColor {
    double r, g, b, a;
};
struct MTLViewport {
    double originX, originY, width, height, znear, zfar;
};
struct MTLScissorRect {
    uint64_t x, y, width, height;
};
struct MTLOrigin {
    uint64_t x, y, z;
};
struct MTLSize {
    uint64_t width, height, depth;
};
struct MTLRegion {
    MTLOrigin origin;
    MTLSize size;
};
struct NSRange {
    uint64_t location, length;
};

// Metal Object Wrappers inheriting objc::ObjcObject
struct CypMTLDevice : objc::ObjcObject {};

struct CypMTLBuffer : objc::ObjcObject {
    CypMTLDevice* device = nullptr;
    vk::VkAllocatedBuffer vk_buf{};
    uint64_t options = 0;
};

struct CypMTLTexture : objc::ObjcObject {
    CypMTLDevice* device = nullptr;
    vk::VkAllocatedImage vk_img{};
    VkImageView array_view = VK_NULL_HANDLE;
    uint64_t mtl_pixel_format = 80;  // BGRA8Unorm
    uint64_t texture_type = 2;
    uint64_t width = 1;
    uint64_t height = 1;
    uint64_t depth = 1;
    uint64_t mipmap_level_count = 1;
    uint64_t array_length = 1;
    uint64_t sample_count = 1;
    uint64_t resource_options = 0;
    uint64_t usage = 0;
    uint64_t gpu_id = 0x10000001ULL;
    bool is_swapchain_image = false;
    uint32_t swapchain_index = 0;
    // Swapchain only: acquire semaphore not yet waited on by any submitted command buffer
    // (guarded by g_vk_cmd_mtx).
    VkSemaphore pending_acquire_sem = VK_NULL_HANDLE;
    // MTLTextureUsageShaderWrite textures are also bound as storage images (bindless binding 2) and
    // live in VK_IMAGE_LAYOUT_GENERAL between passes.
    bool storage = false;
    VkImageView storage_view = VK_NULL_HANDLE;  // mip 0, all layers (storage views need one level)
    // Cube / cube-array textures (CUBE_COMPATIBLE image): cube-array view in bindless binding 4.
    // 3D textures use vk_img.view (VK_IMAGE_VIEW_TYPE_3D) in binding 3 and have no array_view.
    VkImageView cube_view = VK_NULL_HANDLE;
    // newTextureView...: first mip / layer of the parent image this texture starts at (0 for textures
    // owning their image). MTLRenderPass attachment level/slice are relative to these.
    uint32_t view_base_mip = 0;
    uint32_t view_base_layer = 0;
    // newTextureView...: mip levels / image layers the view spans (0 = not a view: the whole image). Until 0.1.184 a
    // view reported the width, height and mipmapLevelCount of its parent.
    uint32_t view_levels = 0;
    uint32_t view_layers = 0;
    // sRGB color images are created MUTABLE_FORMAT (+ EXTENDED_USAGE when shader-writable) so Metal's
    // sRGB <-> UNORM texture views work; storage access then goes through the UNORM view.
    bool mutable_srgb = false;
    // MTLTextureUsagePixelFormatView: MUTABLE_FORMAT image listing vk::reinterpret_view_formats() of its format, so
    // views such as RGBA8Uint -> R32Uint reinterpret the texels instead of silently keeping the image format.
    bool mutable_any = false;
    VkImageUsageFlags vk_usage = 0;
    // MTLTextureTypeTextureBuffer: no VkImage. Shaders reach the backing buffer memory through the
    // texture-buffer table (see register_texture_buffer); tbuf_host is the CPU mapping of that memory.
    uint64_t tbuf_addr = 0;
    uint64_t tbuf_bytes = 0;
    uint32_t tbuf_bpp = 0;
    uint8_t* tbuf_host = nullptr;
    // Backing VkBuffer of the texture buffer and the byte offset of element 0 in it (blit copies).
    VkBuffer tbuf_vk = VK_NULL_HANDLE;
    uint64_t tbuf_vk_off = 0;
    // Resource lifetime (see "Resource lifetime"): kTexOwn* bits. 0 = nothing is released when the
    // game drops the texture (swapchain images, texture buffers, creation paths not audited yet).
    uint8_t own_mask = 0;
};
constexpr uint8_t kTexOwnImageRef = 1;  // holds a reference on vk_img.image (g_image_owners)
constexpr uint8_t kTexOwnSlot = 2;      // gpu_id's bindless slot returns to the free list on release

// Layout a texture rests in between commands (sampling/storage access happen in this layout).
VkImageLayout tex_home_layout(const CypMTLTexture* t) {
    if (t && t->is_swapchain_image) return VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    if (t && t->storage) return VK_IMAGE_LAYOUT_GENERAL;
    return VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
}

// Created with objc::make_object (game functions) or std::make_unique (PSO warm-up): the destructor runs in both
// cases. Until 0.1.95 a released function was freed without it, leaking its bitcode, SPIR-V and shader module.
struct CypMTLFunction : objc::ObjcObject {
    MetallibFunction meta;  // meta.bitcode is dropped once the PSO library holds it (drop_fn_sources)
    std::vector<uint32_t> spirv;  // dropped once the module exists and the SPIR-V disk cache holds it
    VkShaderModule module = VK_NULL_HANDLE;
    // What the two vectors held before they were dropped (logs), and where to read them back for a dump:
    // spv_cache_path = entry of the SPIR-V disk cache ("" = only in `spirv`), AIR = PSO library fn_<lib_key>.bin.
    uint32_t spirv_words = 0;
    uint32_t air_bytes = 0;
    std::string spv_cache_path;
    ~CypMTLFunction() {
        // Pipelines built from the module keep working without it; nothing compiles from a function that has no
        // references left (every PSO holds its functions).
        if (module != VK_NULL_HANDLE && g_vk && g_vk->device() != VK_NULL_HANDLE) {
            vkDestroyShaderModule(g_vk->device(), module, nullptr);
        }
    }
    bool is_fallback = false;     // AIR lowering failed, `spirv` is a constant-output stub
    bool is_passthrough = false;  // synthesized/raw SPIR-V (e.g. newLibraryWithSource known stubs)
    // Ray tracing (metal_runtime_raytracing.inl). rt_callable: a visible or intersection function - not a stage of
    // its own, it has no module and keeps its AIR to be built into the kernels that link it. rt_kernel: a compute
    // function that traces rays; it keeps its AIR, because its pipeline is translated again with the linked
    // functions. rt_linked: such a translation (private to one pipeline state, layout with the ray tracing set).
    bool rt_callable = false;
    bool rt_kernel = false;
    bool rt_linked = false;
    bool dumped = false;          // already written to the shader dump dir (guarded by g_dump_mtx)
    uint64_t lib_key = 0;         // PSO library key (FNV-1a of stage/name/bitcode), 0 = not computed yet
    // Vertex shaders: the game's skinning (spirv_vs_skinned: a uvec4 bone-index attribute and weights normalised by
    // their sum). Statistics only (skin_stats).
    bool skinned = false;
    uint32_t vertex_input_mask = 0;  // vertex shaders: Input Locations ([[attribute(n)]]) the SPIR-V reads
    uint32_t vertex_input_int_mask = 0;   // ... of those, integer-typed inputs
    uint32_t vertex_input_sint_mask = 0;  // ... of those, signed integer inputs
    // Fragment shaders: Input Locations of the [[stage_in]] varyings (vec4 / flat uvec4, air_to_spirv) and their
    // interpolation decorations. Used by the G-buffer null-FS experiment (build_null_fs_spirv).
    uint32_t frag_input_mask = 0;
    uint32_t frag_input_int_mask = 0;
    uint32_t frag_input_flat_mask = 0;
    uint32_t frag_input_noperspective_mask = 0;
    uint32_t frag_input_centroid_mask = 0;
    uint32_t frag_input_sample_mask = 0;
    char trace_tag[32];  // "<stage>:<hash12>[(stub)]", set once at creation (set_fn_trace_tag); "" = not set yet
};

struct CypMTLLibrary : objc::ObjcObject {  // objc::make_object: `parsed` is destroyed with the library
    ParsedMetallib parsed;
};

struct CypMTLRenderPassColorAttachment : objc::ObjcObject {
    CypMTLTexture* texture = nullptr;
    CypMTLTexture* resolve_texture = nullptr;
    uint64_t load_action = 2;   // Clear
    uint64_t store_action = 1;  // Store
    uint64_t level = 0;
    uint64_t slice = 0;
    uint64_t depth_plane = 0;
    MTLClearColor clear_color{0.0, 0.0, 0.0, 1.0};
    double clear_depth = 1.0;
    uint32_t clear_stencil = 0;
};

struct CypMTLRenderPassColorAttachmentArray : objc::ObjcObject {
    std::array<CypMTLRenderPassColorAttachment*, 8> atts{};
};

struct CypMTLRenderPassDescriptor : objc::ObjcObject {
    CypMTLRenderPassColorAttachmentArray* color_attachments = nullptr;
    // MTLRenderPassDepthAttachmentDescriptor / MTLRenderPassStencilAttachmentDescriptor: same fields as a color
    // attachment (texture, level, slice, load/store, clearDepth, clearStencil), one object per descriptor.
    // Until 0.1.23 both were process-wide static objects that render passes never read: no 3D pass had depth.
    CypMTLRenderPassColorAttachment* depth_attachment = nullptr;
    CypMTLRenderPassColorAttachment* stencil_attachment = nullptr;
    uint64_t tile_width = 0;
    uint64_t tile_height = 0;
    uint64_t rt_width = 0;   // renderTargetWidth/Height: render area of attachment-less passes
    uint64_t rt_height = 0;
};

// Attachment format signature of a render pass or PSO. A Vulkan pipeline is compatible with every render pass
// of the same signature (per-slot color formats + depth/stencil format, all single-sampled).
constexpr uint32_t kMaxColorAttachments = 8;
struct RtSignature {
    std::array<VkFormat, kMaxColorAttachments> color{};  // VK_FORMAT_UNDEFINED = slot unused
    VkFormat ds = VK_FORMAT_UNDEFINED;
    uint32_t color_count() const {
        uint32_t n = 0;
        for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
            if (color[i] != VK_FORMAT_UNDEFINED) n = i + 1;
        }
        return n;
    }
    std::array<uint32_t, kMaxColorAttachments + 1> key() const {
        std::array<uint32_t, kMaxColorAttachments + 1> k{};
        for (uint32_t i = 0; i < kMaxColorAttachments; ++i) k[i] = static_cast<uint32_t>(color[i]);
        k[kMaxColorAttachments] = static_cast<uint32_t>(ds);
        return k;
    }
    bool operator==(const RtSignature& o) const { return color == o.color && ds == o.ds; }
};
// Color blend / write state of every slot of a PSO (graphics pipeline input besides shaders + signature).
using BlendStates = std::array<VkPipelineColorBlendAttachmentState, kMaxColorAttachments>;

// Values of an MTLDepthStencilState (encoder state; applied as Vulkan dynamic state at draw time).
struct StencilFace {
    uint32_t cmp = 7;  // MTLCompareFunctionAlways (same numbering as VkCompareOp)
    uint32_t fail = 0, depth_fail = 0, pass = 0;  // MTLStencilOperation (same numbering as VkStencilOp)
    uint32_t read_mask = 0xFFFFFFFFu, write_mask = 0xFFFFFFFFu;
    bool active() const { return cmp != 7 || fail != 0 || depth_fail != 0 || pass != 0; }
    bool operator==(const StencilFace& o) const {
        return cmp == o.cmp && fail == o.fail && depth_fail == o.depth_fail && pass == o.pass &&
               read_mask == o.read_mask && write_mask == o.write_mask;
    }
};
struct DepthStencilValues {
    uint32_t depth_cmp = 7;  // Always
    bool depth_write = false;
    StencilFace front, back;
    bool operator==(const DepthStencilValues& o) const {
        return depth_cmp == o.depth_cmp && depth_write == o.depth_write && front == o.front && back == o.back;
    }
};

struct CypMTLRenderPipelineColorAttachment : objc::ObjcObject {
    uint64_t pixel_format = 0;  // MTLPixelFormatInvalid
    bool blending_enabled = false;
    uint64_t rgb_blend_op = 0;
    uint64_t alpha_blend_op = 0;
    uint64_t src_rgb = 1;
    uint64_t dst_rgb = 0;
    uint64_t src_alpha = 1;
    uint64_t dst_alpha = 0;
    uint64_t write_mask = 0xF;
};

struct CypMTLRenderPipelineColorAttachmentArray : objc::ObjcObject {
    std::array<CypMTLRenderPipelineColorAttachment*, 8> atts{};
};

// MTLVertexDescriptor and its attribute / buffer-layout descriptors. The game (metal-cpp) gets the class with
// objc_lookUpClass("MTLVertexDescriptor"); until 0.1.15 that returned nil, every setFormat:/setStride: went to
// nil, pipelines had no vertex input and all [[attribute(n)]] stage-in vertex data (positions!) read as 0.
constexpr uint32_t kMtlMaxVertexSlots = 31;  // attributes[0..30], layouts[0..30] (= vertex buffer indices)
struct CypMTLVertexAttributeDesc : objc::ObjcObject {
    uint64_t format = 0;  // MTLVertexFormatInvalid
    uint64_t offset = 0;
    uint64_t buffer_index = 0;
};
struct CypMTLVertexBufferLayoutDesc : objc::ObjcObject {
    uint64_t stride = 0;
    uint64_t step_function = 1;  // MTLVertexStepFunctionPerVertex
    uint64_t step_rate = 1;
};
struct CypMTLVertexAttributeArray : objc::ObjcObject {
    std::array<CypMTLVertexAttributeDesc*, kMtlMaxVertexSlots> items{};
};
struct CypMTLVertexLayoutArray : objc::ObjcObject {
    std::array<CypMTLVertexBufferLayoutDesc*, kMtlMaxVertexSlots> items{};
};
struct CypMTLVertexDescriptor : objc::ObjcObject {
    CypMTLVertexAttributeArray* attrs = nullptr;
    CypMTLVertexLayoutArray* layouts = nullptr;
};

// Vulkan vertex input state of a render PSO (built from its MTLVertexDescriptor at creation).
struct VertexInputState {
    std::vector<VkVertexInputBindingDescription> bindings;
    std::vector<VkVertexInputAttributeDescription> attrs;
    uint32_t dyn_stride_mask = 0;  // bindings with MTLBufferLayoutStrideDynamic (stride set per draw)
    std::string key;  // compact text form (PSO library token "V..."), also the interning key
};
constexpr uint32_t kZeroVertexBinding = 31;  // feeds shader inputs the descriptor leaves out (stride 0, zeros)

struct CypMTLRenderPipelineDescriptor : objc::ObjcObject {
    CypMTLFunction* vertex_fn = nullptr;
    CypMTLFunction* fragment_fn = nullptr;
    CypMTLRenderPipelineColorAttachmentArray* color_attachments = nullptr;
    uint64_t depth_pixel_format = 0;
    uint64_t stencil_pixel_format = 0;
    uint64_t sample_count = 1;
    bool rasterization_enabled = true;
    CypMTLVertexDescriptor* vertex_desc = nullptr;  // owned copy (setVertexDescriptor: copies, like Metal)
};

struct CypMTLRenderPipelineState : objc::ObjcObject {
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;
    RtSignature sig;  // attachment formats declared by the descriptor (render_pass / pipeline are built for it)
    CypMTLFunction* vertex_fn = nullptr;
    CypMTLFunction* fragment_fn = nullptr;
    bool rasterization_enabled = true;
    BlendStates blend{};  // per color slot; slots the descriptor leaves Invalid have writeMask 0
    const VertexInputState* vertex_input = nullptr;  // nullptr = no vertex buffers (vertex pulling only)
};

struct CypMTLComputePipelineState : objc::ObjcObject {
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    VkPipeline pipeline = VK_NULL_HANDLE;  // default variant (8x8x1 workgroup); see compute_variant()
    CypMTLFunction* fn = nullptr;          // translated SPIR-V uses SpecIds 0..2 for WorkgroupSize
    // Ray tracing pipelines only (rt::new_pipeline_state): the functions of the descriptor's MTLLinkedFunctions,
    // retained; a function's index + 1 is its id in function handles and tables.
    std::vector<CypMTLFunction*>* rt_linked = nullptr;
};

struct CypMTLTextureDescriptor : objc::ObjcObject {
    uint64_t texture_type = 2;  // 2D
    uint64_t pixel_format = 70; // RGBA8Unorm
    uint64_t width = 1;
    uint64_t height = 1;
    uint64_t depth = 1;
    uint64_t mipmap_level_count = 1;
    uint64_t array_length = 1;
    uint64_t sample_count = 1;
    uint64_t resource_options = 0;
    uint64_t usage = 1;
    bool allow_gpu_opt = true;
};

struct CypCAMetalLayer;
struct CypCAMetalDrawable : objc::ObjcObject {
    CypCAMetalLayer* layer = nullptr;
    CypMTLTexture* texture = nullptr;
    uint32_t image_index = 0;
    uint64_t swap_gen = 0;  // g_swapchain_gen when image_index was acquired: present skips stale images
    uint64_t drawable_id = 0;
    VkSemaphore acquire_sem = VK_NULL_HANDLE;
    double presented_time = 0.0;  // set when the presenting command buffer completed
    // Composited drawable (drawableSize differs from the Android surface): `texture` is an offscreen image of
    // drawableSize that the game renders into; presenting copies it into swapchain image `image_index`,
    // scaled to fit (aspect kept) and centered, with black bars around it. See record_drawable_composite.
    bool composite = false;
    bool acquire_taken = false;  // composite: acquire_sem already waited on by a submitted command buffer
    VkImage swap_image = VK_NULL_HANDLE;
    VkExtent2D swap_extent{};
};

struct CypCAMetalLayer : objc::ObjcObject {
    CypMTLDevice* device = nullptr;
    uint64_t pixel_format = 80;
    uint32_t width = 1920;
    uint32_t height = 1080;
    bool framebuffer_only = true;
};

struct CypMTLCommandQueue : objc::ObjcObject {};

struct CypMTLCommandBuffer : objc::ObjcObject {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore acquire_sem = VK_NULL_HANDLE;
    VkSemaphore render_done_sem = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    CypCAMetalDrawable* pending_present = nullptr;
    bool swapchain_transitioned = false;
    bool committed = false;
    // Render encoder whose fixed-function state was last sent to `cmd` (guarded by this target's RecGuard or
    // g_vk_cmd_mtx held exclusively): another encoder or an internal pass recording into `cmd` in between means the
    // state must be re-sent.
    const void* raster_owner = nullptr;
    bool graphics_desc_bound = false;
    bool compute_desc_bound = false;
    int32_t cur_prim_topology = -1;
    int32_t cur_prim_restart = -1;
    // A dispatch was recorded into `cmd` and its writes are not yet made visible to non-compute consumers (draws,
    // copies, indirect arguments, the host): see flush_compute_writes_locked.
    bool compute_finish_pending = false;
    // Blit-encoder buffer copies / fills were recorded into `cmd` and their writes are not yet made visible to
    // non-transfer consumers (flush_compute_writes_locked records that barrier). xfer_ranges: GPU address ranges they
    // read / wrote since the last barrier in front of a transfer; a further buffer copy whose ranges overlap none of
    // them needs no barrier (see xfer_begin_locked). Same guard as compute_finish_pending.
    bool xfer_pending = false;
    uint8_t xfer_n = 0;
    struct XferRange {
        uint64_t begin, end;
        bool write;
    } xfer_ranges[16]{};
    VkImage last_upload_image = VK_NULL_HANDLE;  // statistics: destination of the previous buffer->texture copy
    // Open run of blit-encoder buffer -> texture uploads (upload_run_close_locked): consecutive uploads into one
    // image share one pair of layout transitions instead of a pair each. Inside this command buffer upload_image
    // stays in TRANSFER_DST_OPTIMAL until the run is closed; its tracked layout (vk_img.current_layout) already
    // says upload_home, which is what the image is in for every command buffer that runs before or after this one.
    // upload_boxes: the regions the run wrote, so that a copy overlapping an earlier one starts a new run (ordered
    // by its transitions) instead of racing it. Same guard as compute_finish_pending.
    VkImage upload_image = VK_NULL_HANDLE;
    VkImageLayout upload_home = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t upload_mips = 1, upload_layers = 1;
    uint8_t upload_n = 0;
    struct UploadBox {
        uint32_t mip, layer;
        int32_t x0, y0, z0, x1, y1, z1;
    } upload_boxes[16]{};
    uint32_t swap_passes = 0;  // render passes targeting a swapchain image in this command buffer
    // Render pass statistics: encoders opened since the last render pass of this command buffer ended (0 = the
    // next pass directly follows it) and that pass's attachment hash.
    uint32_t enc_since_rp = 1;
    uint64_t last_rp_att_hash = 0;
    // Pipeline state last added to this command buffer's fault trace (trace_cb collapses repeats anyway): repeated
    // binds of one PSO skip the trace's string building and lock. Atomic: parallel sub-encoders share the buffer.
    std::atomic<const void*> last_traced_pso{nullptr};
    // GPU completion tracking (see "GPU completion tracking"): submission sequence number (0 = never
    // submitted), MTLCommandBufferStatus and CLOCK_MONOTONIC submit / completion times.
    uint64_t submit_seq = 0;
    std::atomic<uint32_t> status{0};
    int64_t submit_ns = 0;
    // When the last vkQueueSubmit of this command buffer returned (0 = not submitted): the earliest the GPU can have
    // started on it. submit_ns is taken at the top of commit, before the init batch, the queue lock and the driver.
    int64_t queued_ns = 0;
    // Compute dispatches of >= kHeavyDispatchGroups groups recorded into this command buffer (under its RecGuard):
    // the only work split_cmd_buf_after_heavy_compute_locked can move into submissions of its own.
    uint32_t heavy_dispatches = 0;
    std::atomic<int64_t> complete_ns{0};
    // GPU timing: this command buffer records per-unit timestamps (sampled frames only, see "GPU timing").
    bool profiled = false;
    // Measurement M3 (docs/optimization-audit-4.md, "GPU gaps" log line): when the game created this command buffer
    // and called commit, from which thread, the recording-lock waits of all threads by then, and whether it presents.
    int64_t created_ns = 0;
    int64_t commit_call_ns = 0;      // top of cb_commit
    int64_t commit_unlocked_ns = 0;  // after the frame-generation plan, before the recording lock
    uint64_t lock_wait_at_commit_ns = 0;
    int32_t commit_tid = 0;
    bool presents = false;
    // Recording target state (this object is either a primary command buffer or the recording wrapper of a parallel
    // sub-encoder's secondary): the pool `cmd` (and the primary's earlier chunks) come from, owned by this target
    // alone, and the lock recording threads hold in shared mode of g_vk_cmd_mtx (RecGuard). The object is calloc'ed
    // by the ObjC runtime: an all-zero std::mutex is a valid unlocked mutex on bionic.
    VkCommandPool pool = VK_NULL_HANDLE;
    std::mutex rec_mtx;
};

// Layout shared with air_to_spirv.cpp (kStageArgsGridOffset == offsetof(grid_size)).
struct StageArgs {
    uint64_t buffers[32]{};
    uint32_t textures[64]{};
    uint32_t samplers[16]{};
    uint32_t grid_size[4]{};  // compute dispatchThreads: threads outside the grid exit (0 = no clip)
};
static_assert(offsetof(StageArgs, grid_size) == 576, "StageArgs layout must match the AIR->SPIR-V translator");
// Since shader cache v38 the shaders take buffers[0 .. kPcInlineBufs) from the push constants (PushConstantsData
// bufs_a / bufs_b, copied from the encoder's StageArgs at every draw / dispatch) and never read those slots from the
// table. Only a change of what they do read from it -- the other buffer slots, textures, samplers, the grid size --
// needs a new copy of the table in the args ring. The per-draw constant buffers of the game sit in the low slots, so
// before 0.1.118 a draw that only moved one of them still uploaded 592 bytes per stage to a fresh address, and every
// compute dispatch uploaded its table unconditionally. "StageArgs tables" in the log counts the uploads.
inline bool stage_args_slot_in_table(uint64_t idx) { return idx >= kPcInlineBufs; }
std::atomic<uint64_t> g_stat_stage_args_uploads{0};

// --- GPU fault forensics ---------------------------------------------------------------------
// Each command buffer records the shaders it binds (consecutive duplicates collapsed). The traces of the
// last few submissions are kept, and dumped once when vkQueueSubmit first fails (DEVICE_LOST): the
// faulting work is in one of the command buffers that were in flight at that time.
std::mutex g_trace_mtx;
std::unordered_map<const void*, std::string> g_cb_trace;
std::array<std::string, 8> g_recent_submits;
uint64_t g_recent_submit_seq = 0;

void trace_cb(const void* cb, const std::string& item) {
    std::lock_guard lock(g_trace_mtx);
    std::string& t = g_cb_trace[cb];
    if (t.size() > 6000) return;
    size_t last = t.rfind(' ');
    if (t.compare(last == std::string::npos ? 0 : last + 1, std::string::npos, item) == 0) return;
    if (!t.empty()) t.push_back(' ');
    t += item;
}

// Called once when a function object is complete (meta and is_fallback set), before it is shared.
void set_fn_trace_tag(CypMTLFunction* fn) {
    std::snprintf(fn->trace_tag, sizeof(fn->trace_tag), "%s:%s%s", shader_stage_tag(fn->meta.stage),
                  shader_hash_hex(fn->meta, 6).c_str(), fn->is_fallback ? "(stub)" : "");
}

std::string trace_fn_tag(const CypMTLFunction* fn) {
    if (!fn) return "-";
    if (fn->trace_tag[0]) return fn->trace_tag;
    return shader_stage_tag(fn->meta.stage) + std::string(":") + shader_hash_hex(fn->meta, 6) +
           (fn->is_fallback ? "(stub)" : "");
}

// GPU breadcrumbs: after every compute dispatch and render pass the GPU writes that unit's sequence number
// into its own slot of a host-visible buffer (vkCmdFillBuffer behind an execution barrier).
//
// Sequence numbers are handed out at RECORD time, and the game records several command buffers in parallel
// (redDispatcher threads), so they are not in GPU execution order. Each command buffer therefore keeps the
// list of its breadcrumbs; at commit the list joins a ring of submissions in QUEUE order. After DEVICE_LOST
// the first breadcrumb (in queue order) whose slot never received its number is the first unit of work that
// did not finish -- the suspect.
//
// Cost: the slot write is a transfer command behind an execution barrier after EVERY dispatch / render pass, which
// splits the driver's merged barriers and drains the GPU hundreds of times per frame. It is therefore only on in
// forensic mode (MetalDebugOptions::gpu_breadcrumbs, marker file "cyport_gpu_breadcrumbs"); otherwise
// breadcrumbs only carry GPU timestamps, and only in one frame out of kProfileEvery (CypMTLCommandBuffer::profiled).
constexpr uint32_t kBcSlots = 16384;
constexpr uint32_t kProfileEvery = 8;
bool g_bc_forensic = false;  // set by set_debug_options()
// Launcher switch "performance diagnostics" (MetalDebugOptions::perf_diagnostics): sampled GPU timestamps
// ("GPU profile" / "GPU top"), driver shader statistics and ir3 dumps. Off = none of them (and no HUD GPU load
// fallback). Forensic breadcrumbs still bring their own timestamps.
bool g_perf_diag = true;  // set by set_debug_options()
// MetalDebugOptions::force_shader_quirks (marker cyport_shader_quirks): translation variants forced on top of what
// the device needs; applied where the device's own needs are decided (driver self-test, subgroup properties).
std::atomic<uint32_t> g_force_shader_quirks{0};
// Experiment (MetalDebugOptions::gbuffer_null_fs): G-buffer pipelines get build_null_fs_spirv instead of the game's
// fragment shader; g_null_fs_pipelines counts the pipelines built that way (shown in the "GPU per render target" line).
bool g_gbuffer_null_fs = false;
// MetalDebugOptions::gbuffer_null_vs: the same pipelines also get build_null_vs_spirv (and a null FS without inputs).
bool g_gbuffer_null_vs = false;
std::atomic<uint32_t> g_null_fs_pipelines{0};
vk::VkAllocatedBuffer g_breadcrumb_buf{};
std::atomic<uint32_t> g_bc_seq{0};
std::array<std::string, kBcSlots> g_bc_desc;                     // guarded by g_trace_mtx
std::unordered_map<const void*, std::vector<uint32_t>> g_cb_bc;  // command buffer -> its breadcrumbs, in order
struct SubmittedBreadcrumbs {
    uint64_t submit_no = 0;
    uint64_t frame = 0;
    std::vector<uint32_t> seqs;
};
std::array<SubmittedBreadcrumbs, 64> g_submit_bc;  // guarded by g_trace_mtx, indexed by submit_no
std::unordered_map<const void*, std::string> g_pass_trace;  // render encoder -> PSOs bound in the pass

void trace_submit(const void* cb, uint64_t frame) {
    std::lock_guard lock(g_trace_mtx);
    auto it = g_cb_trace.find(cb);
    std::string t = it != g_cb_trace.end() ? std::move(it->second) : std::string();
    if (it != g_cb_trace.end()) g_cb_trace.erase(it);
    g_recent_submits[g_recent_submit_seq % g_recent_submits.size()] =
        "#" + std::to_string(g_recent_submit_seq) + " frame=" + std::to_string(frame) + ": " + (t.empty() ? "(no shaders)" : t);
    SubmittedBreadcrumbs& sb = g_submit_bc[g_recent_submit_seq % g_submit_bc.size()];
    sb.submit_no = g_recent_submit_seq;
    sb.frame = frame;
    sb.seqs.clear();
    if (auto bit = g_cb_bc.find(cb); bit != g_cb_bc.end()) {
        sb.seqs = std::move(bit->second);
        g_cb_bc.erase(bit);
    }
    ++g_recent_submit_seq;
}

// --- GPU timing ---------------------------------------------------------------------------------
// Every breadcrumb also writes a GPU timestamp into query slot (seq % kBcSlots); each command buffer
// starts with one ("command buffer start"). When the command buffer completes, the completion thread
// turns consecutive timestamps into per-unit GPU durations: the frame-pacing log then names the slowest
// dispatches / render passes of the window and the real GPU execution time (not submit->done latency).
VkQueryPool g_ts_pool = VK_NULL_HANDLE;
double g_ts_period_ns = 1.0;
uint64_t g_ts_mask = ~0ULL;
std::mutex g_ts_mtx;
std::unordered_map<uint64_t, std::vector<uint32_t>> g_ts_pending;  // submit_seq -> breadcrumb seqs
struct SlowUnit {
    double max_ms = 0.0;
    double sum_ms = 0.0;
    uint32_t count = 0;
    std::string desc;
};
std::vector<SlowUnit> g_ts_slowest;  // top distinct units of the current window (guarded by g_ts_mtx)
double g_ts_window_gpu_ms = 0.0;      // sum of command buffer GPU spans (guarded by g_ts_mtx)
uint64_t g_ts_window_cbs = 0;
double g_ts_window_max_cb_ms = 0.0;
std::atomic<uint64_t> g_gpu_busy_ns_total{0};  // all command buffer GPU spans (HUD GPU load when kgsl is closed)
// Per-shader aggregate of EVERY timed unit of the window (not only the slowest ones): where the GPU time goes.
struct ProfileAgg {
    double sum_ms = 0.0;
    double max_ms = 0.0;
    uint64_t count = 0;
    uint64_t draws = 0;   // render passes: summed "{d=..}"
    uint64_t verts = 0;   // render passes: summed "{v=..}"
    std::string example;  // description of the slowest instance
};
std::unordered_map<std::string, ProfileAgg> g_ts_agg;  // guarded by g_ts_mtx

// Driver compile statistics (VK_KHR_pipeline_executable_properties) per shader combination, keyed like the GPU
// profile tokens ("vs:<hash>+fs:<hash>", "cs:<hash>"). First pipeline of a combination wins (variants for other
// render pass signatures compile the same code). Printed once, under the first "GPU top" row that uses them.
std::mutex g_drv_stats_mtx;
std::unordered_map<std::string, std::string> g_drv_stats;  // key -> stats text
std::unordered_set<std::string> g_drv_stats_logged;         // keys already printed

int64_t steady_now_ns();

// Returns the statistics when this call recorded them (first pipeline of `key`), empty otherwise.
std::string note_driver_stats(const std::string& key, VkPipeline pipe) {
    if (!g_perf_diag || !g_vk || !g_vk->supports_executable_stats() || pipe == VK_NULL_HANDLE) return {};
    {
        std::lock_guard<std::mutex> lk(g_drv_stats_mtx);
        if (g_drv_stats.count(key)) return {};
        g_drv_stats[key];  // reserve: a concurrent compile of the same key skips the query
    }
    std::string s = g_vk->pipeline_executable_stats(pipe);
    std::lock_guard<std::mutex> lk(g_drv_stats_mtx);
    g_drv_stats[key] = s;
    return s;
}

// Value of statistic `stat` ("lc", "sc", ...) of executable `exe` ("VS", "FS", "Binning VS") in a
// pipeline_executable_stats() string; -1 when absent.
long long driver_stat(const std::string& stats, const char* exe, const char* stat) {
    const std::string head = std::string(exe) + "[";
    size_t p = std::string::npos;
    for (size_t s = stats.find(head); s != std::string::npos; s = stats.find(head, s + 1)) {
        const bool word_start = s == 0 || stats[s - 1] == ' ';
        const bool in_binning = s >= 8 && stats.compare(s - 8, 8, "Binning ") == 0;  // "VS[" inside "Binning VS["
        if (word_start && !in_binning) {
            p = s + head.size();
            break;
        }
    }
    if (p == std::string::npos) return -1;
    const size_t end = std::min(stats.find(']', p), stats.size());
    for (size_t t = p; t < end;) {
        size_t sp = stats.find(' ', t);
        if (sp == std::string::npos || sp > end) sp = end;
        const size_t eq = stats.find('=', t);
        if (eq < sp && stats.compare(t, eq - t, stat) == 0 && std::strlen(stat) == eq - t) {
            return std::atoll(stats.c_str() + eq + 1);
        }
        t = sp + 1;
    }
    return -1;
}

// Vertex shaders that spill heavily (driver statistic LDP >= kIrDumpMinLdp): the pipeline is compiled a second
// time with VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR (no cache) and the driver's final
// assembly of VS / Binning VS goes to the log ("IR3 <tag> | ..."), at most kIrDumpMax shaders per session.
// Shows where the register allocator spills (docs/performance.md).
constexpr long long kIrDumpMinLdp = 150;
constexpr int kIrDumpMax = 2;
std::atomic<int> g_ir_dumps{0};

// Hot pipelines across sessions: every GPU timing window records the "vs:..+fs:.." combinations of its heaviest
// render passes with their ms/frame (g_hot_ms, session maximum); the top kHotKeep are written to
// <pipeline cache>.hot. The next session reads that file and dumps the full driver assembly (VS, Binning VS, FS)
// of those pipelines when they are created (at most kHotDumpMax), so the costliest shaders of the last run can be
// inspected without knowing them in advance.
constexpr size_t kHotKeep = 4;   // per category (render pipelines, compute pipelines)
constexpr int kHotDumpMax = 8;
std::mutex g_hot_mtx;
std::unordered_map<std::string, double> g_hot_ms;      // pipeline key -> max ms/frame seen this session
std::unordered_set<std::string> g_hot_wanted;          // keys from the previous session's .hot file
std::atomic<int> g_hot_dumps{0};

std::string hot_file_path();         // <shader_cache>/hot_pipelines.txt, defined after g_debug_opts
std::string legacy_hot_file_path();  // <pipeline cache>.hot (0.1.68 / 0.1.69)

// Pipeline keys of a .hot / .hot.done file, one "vs:..+fs:.." per line.
std::vector<std::string> read_hot_keys(const std::string& path) {
    std::vector<std::string> keys;
    FILE* f = std::fopen(path.c_str(), "r");
    if (!f) return keys;
    char line[256];
    while (std::fgets(line, sizeof(line), f)) {
        std::string k(line);
        while (!k.empty() && (k.back() == '\n' || k.back() == '\r' || k.back() == ' ')) k.pop_back();
        if ((k.rfind("vs:", 0) == 0 && k.find("+fs:") != std::string::npos) || k.rfind("cs:", 0) == 0) {
            keys.push_back(std::move(k));
        }
    }
    std::fclose(f);
    return keys;
}

// Dumped keys of the current translator version: a new kShaderCacheVersion changes the code of the same keys, so
// they are dumped again.
std::string hot_done_path(const std::string& hot_path) {
    return hot_path + ".v" + std::to_string(kShaderCacheVersion) + ".done";
}

// Each hot pipeline is dumped once per translator version: dumped keys go to hot_done_path() and are skipped later.
void load_hot_pipelines() {
    const std::string path = hot_file_path();
    if (path.empty()) return;
    const std::vector<std::string> done = read_hot_keys(hot_done_path(path));
    std::vector<std::string> keys = read_hot_keys(path);
    if (keys.empty()) keys = read_hot_keys(legacy_hot_file_path());  // 0.1.68/0.1.69 location
    std::string list;
    std::lock_guard<std::mutex> lk(g_hot_mtx);
    for (auto& k : keys) {
        if (std::find(done.begin(), done.end(), k) != done.end()) continue;
        if (g_hot_wanted.insert(k).second) list += " " + k;
    }
    if (!list.empty()) {
        CYP_LOGI(kTag, "Hot pipelines of the previous session (driver assembly dumped once, when created):%s",
                 list.c_str());
    } else {
        CYP_LOGI(kTag, "Hot pipelines: nothing to dump (%zu recorded in %s, %zu already dumped)", keys.size(),
                 path.c_str(), done.size());
    }
}

void mark_hot_dumped(const std::string& key) {
    const std::string path = hot_file_path();
    if (path.empty()) return;
    if (FILE* f = std::fopen(hot_done_path(path).c_str(), "a")) {
        std::fprintf(f, "%s\n", key.c_str());
        std::fclose(f);
    }
}

// Called per GPU timing window with a render-pass row key and its ms/frame.
void note_hot_pipelines(const std::string& row_key, double ms_per_frame) {
    std::lock_guard<std::mutex> lk(g_hot_mtx);
    size_t pos = 0;
    while (pos < row_key.size()) {
        size_t end = row_key.find(' ', pos);
        if (end == std::string::npos) end = row_key.size();
        const std::string tok = row_key.substr(pos, end - pos);
        pos = end + 1;
        if ((tok.rfind("vs:", 0) != 0 || tok.find("+fs:") == std::string::npos) && tok.rfind("cs:", 0) != 0) continue;
        double& m = g_hot_ms[tok];
        m = std::max(m, ms_per_frame);
    }
}

// The file keeps this session's top kHotKeep render pipelines AND top kHotKeep compute pipelines (one shared top 4
// let render passes crowd out dispatches: cs:9e8b, the #1 GPU row of 0.1.77, was never dumped), plus the previous
// session's keys that were not dumped yet: a short session (menu only) no longer erases them.
void save_hot_pipelines() {
    const std::string path = hot_file_path();
    if (path.empty()) return;
    std::vector<std::pair<std::string, double>> v;
    std::vector<std::string> carried;
    {
        std::lock_guard<std::mutex> lk(g_hot_mtx);
        v.assign(g_hot_ms.begin(), g_hot_ms.end());
        carried.assign(g_hot_wanted.begin(), g_hot_wanted.end());
    }
    if (v.empty() && carried.empty()) return;
    std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.second > b.second; });
    std::vector<std::string> out;
    size_t n_render = 0, n_compute = 0;
    for (const auto& [key, ms] : v) {
        size_t& n = key.rfind("cs:", 0) == 0 ? n_compute : n_render;
        if (n < kHotKeep) {
            out.push_back(key);
            ++n;
        }
    }
    std::sort(carried.begin(), carried.end());
    for (auto& k : carried) {
        if (std::find(out.begin(), out.end(), k) == out.end()) out.push_back(std::move(k));
    }
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "w");
    if (!f) return;
    for (const auto& k : out) std::fprintf(f, "%s\n", k.c_str());
    std::fclose(f);
    std::rename(tmp.c_str(), path.c_str());
}

void maybe_dump_driver_ir(const std::string& key, const std::string& stats, VkGraphicsPipelineCreateInfo gpci) {
    bool hot = false;
    {
        std::lock_guard<std::mutex> lk(g_hot_mtx);
        hot = g_hot_wanted.erase(key) != 0;
    }
    if (hot) {
        if (g_hot_dumps.fetch_add(1, std::memory_order_relaxed) >= kHotDumpMax) hot = false;
    }
    if (!hot) {
        if (driver_stat(stats, "VS", "lc") < kIrDumpMinLdp) return;
        if (g_ir_dumps.fetch_add(1, std::memory_order_relaxed) >= kIrDumpMax) return;
    }
    gpci.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VkPipeline p = VK_NULL_HANDLE;
    const int64_t t0 = steady_now_ns();
    if (vkCreateGraphicsPipelines(g_vk->device(), VK_NULL_HANDLE, 1, &gpci, nullptr, &p) != VK_SUCCESS) {
        CYP_LOGW(kTag, "IR dump %s: recompiling with CAPTURE_INTERNAL_REPRESENTATIONS failed", key.c_str());
        return;
    }
    const auto irs = g_vk->pipeline_executable_ir(p, "Assembly");
    CYP_LOGI(kTag, "IR dump %s%s (recompiled in %.0f ms, %zu representations; stats %s)", key.c_str(),
             hot ? " [hot pipeline of the previous session]" : "",
             static_cast<double>(steady_now_ns() - t0) * 1e-6, irs.size(), stats.c_str());
    const std::string vs_tag = hot ? key : key.substr(0, key.find('+'));
    for (const auto& ir : irs) {
        // Spill dumps: VS and Binning VS only; hot pipelines: every stage.
        if (!hot && ir.executable.find("VS") == std::string::npos) continue;
        size_t pos = 0, n = 0;
        while (pos < ir.text.size()) {
            size_t e = ir.text.find('\n', pos);
            if (e == std::string::npos) e = ir.text.size();
            if (e > pos) CYP_LOGI(kTag, "IR3 %s %s | %s", vs_tag.c_str(), ir.executable.c_str(), ir.text.substr(pos, e - pos).c_str());
            pos = e + 1;
            ++n;
        }
        CYP_LOGI(kTag, "IR3 %s %s: end (%zu lines)", vs_tag.c_str(), ir.executable.c_str(), n);
    }
    vkDestroyPipeline(g_vk->device(), p, nullptr);
    if (hot) mark_hot_dumped(key);
}

// Compute counterpart of maybe_dump_driver_ir for hot "cs:<hash>" keys (cs:9e8b, 0.1.76: 31-40 ms per frame):
// recompiles with CAPTURE_INTERNAL_REPRESENTATIONS and logs the driver assembly plus statistics once per
// translator version. Also runs for pipelines built by the PSO warm-up, which otherwise record no statistics.
void maybe_dump_compute_ir(const std::string& key, VkComputePipelineCreateInfo cpci) {
    if (!g_perf_diag || !g_vk || !g_vk->supports_executable_stats()) return;
    {
        std::lock_guard<std::mutex> lk(g_hot_mtx);
        if (g_hot_wanted.erase(key) == 0) return;
    }
    if (g_hot_dumps.fetch_add(1, std::memory_order_relaxed) >= kHotDumpMax) return;
    cpci.flags |= VK_PIPELINE_CREATE_CAPTURE_INTERNAL_REPRESENTATIONS_BIT_KHR | VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
    VkPipeline p = VK_NULL_HANDLE;
    const int64_t t0 = steady_now_ns();
    if (vkCreateComputePipelines(g_vk->device(), VK_NULL_HANDLE, 1, &cpci, nullptr, &p) != VK_SUCCESS) {
        CYP_LOGW(kTag, "IR dump %s: recompiling with CAPTURE_INTERNAL_REPRESENTATIONS failed", key.c_str());
        return;
    }
    const std::string stats = g_vk->pipeline_executable_stats(p);
    const auto irs = g_vk->pipeline_executable_ir(p, "Assembly");
    CYP_LOGI(kTag, "IR dump %s [hot pipeline of the previous session] (recompiled in %.0f ms, %zu representations; "
             "stats %s)", key.c_str(), static_cast<double>(steady_now_ns() - t0) * 1e-6, irs.size(), stats.c_str());
    for (const auto& ir : irs) {
        size_t pos = 0, n = 0;
        while (pos < ir.text.size()) {
            size_t e = ir.text.find('\n', pos);
            if (e == std::string::npos) e = ir.text.size();
            if (e > pos) CYP_LOGI(kTag, "IR3 %s %s | %s", key.c_str(), ir.executable.c_str(), ir.text.substr(pos, e - pos).c_str());
            pos = e + 1;
            ++n;
        }
        CYP_LOGI(kTag, "IR3 %s %s: end (%zu lines)", key.c_str(), ir.executable.c_str(), n);
    }
    vkDestroyPipeline(g_vk->device(), p, nullptr);
    mark_hot_dumped(key);
    std::lock_guard<std::mutex> lk(g_drv_stats_mtx);
    if (g_drv_stats[key].empty()) g_drv_stats[key] = stats;
}

// Under a "GPU top" row: driver statistics of the shader combinations named in its key that were not printed yet.
void log_driver_stats_for_key(const std::string& key) {
    size_t pos = 0;
    while (pos < key.size()) {
        size_t end = key.find(' ', pos);
        if (end == std::string::npos) end = key.size();
        const std::string tok = key.substr(pos, end - pos);
        pos = end + 1;
        if (tok.rfind("vs:", 0) != 0 && tok.rfind("cs:", 0) != 0) continue;
        std::string stats;
        {
            std::lock_guard<std::mutex> lk(g_drv_stats_mtx);
            auto it = g_drv_stats.find(tok);
            if (it == g_drv_stats.end() || it->second.empty() || !g_drv_stats_logged.insert(tok).second) continue;
            stats = it->second;
        }
        CYP_LOGI(kTag, "      driver stats %s: %s", tok.c_str(), stats.c_str());
    }
}
double g_ts_cat_ms[3]{};                               // render passes, compute, other (guarded by g_ts_mtx)
uint64_t g_ts_cat_n[3]{};

// Render-pass GPU time per first attachment (texture id + mip + size), whatever pipelines drew into it: shows what
// a render target costs when the game splits its work into many short passes (0.1.85, log 172512: ~35 passes per
// frame on one 1080p HDR target, each loading and storing it). Guarded by g_ts_mtx.
struct RtAgg {
    double sum_ms = 0.0;
    uint64_t passes = 0;
    uint64_t loads = 0;  // passes whose first attachment had MTLLoadActionLoad
    uint64_t draws = 0;
    uint32_t fmt = 0, n_color = 0;
    int ds = 0;
};
std::unordered_map<std::string, RtAgg> g_ts_rt;

// "render pass: [rt id=0x.. fmt=.. WxH mip=a/b layer=c/d load=L n=N ds=D] {d=.. v=..} ..." -> per-target row.
void note_render_target_time(const std::string& d, double ms) {
    const size_t b = d.find("[rt id=0x");
    if (b == std::string::npos) return;
    unsigned long long id = 0, load = 0;
    int fmt = 0, ds = 0;
    unsigned w = 0, h = 0, mip = 0, mips = 0, layer = 0, layers = 0, n = 0;
    if (std::sscanf(d.c_str() + b, "[rt id=0x%llx fmt=%d %ux%u mip=%u/%u layer=%u/%u load=%llu n=%u ds=%d]", &id, &fmt,
                    &w, &h, &mip, &mips, &layer, &layers, &load, &n, &ds) != 11) {
        return;
    }
    char key[96];
    std::snprintf(key, sizeof(key), "0x%llx %ux%u mip%u", id, w, h, mip);
    RtAgg& a = g_ts_rt[key];
    a.sum_ms += ms;
    a.passes += 1;
    if (load == 1) a.loads += 1;
    if (const size_t p = d.find("{d="); p != std::string::npos) {
        unsigned dr = 0;
        if (std::sscanf(d.c_str() + p, "{d=%u", &dr) == 1) a.draws += dr;
    }
    a.fmt = static_cast<uint32_t>(fmt);
    a.n_color = std::max(a.n_color, n);
    a.ds |= ds;
}

// Aggregation key of a breadcrumb description: render passes by attachment signature + first two pipelines,
// dispatches by kind + compute shader tag; `cat` = 0 render pass, 1 compute, 2 other.
std::string profile_unit_key(const std::string& d, int& cat) {
    auto token_end = [&](size_t p) {
        const size_t e = d.find(' ', p);
        return e == std::string::npos ? d.size() : e;
    };
    if (d.rfind("render pass", 0) == 0 || d.rfind("draw", 0) == 0) {
        cat = 0;
        const size_t rb = d.find(']');
        size_t p = rb == std::string::npos ? token_end(0) : rb + 1;
        std::string key = d.substr(0, p);
        for (int k = 0; k < 2 && p < d.size();) {
            while (p < d.size() && d[p] == ' ') ++p;
            if (p < d.size() && d[p] == '{') {  // "{d=.. v=..}" draw counts are not part of the key
                const size_t close = d.find('}', p);
                p = close == std::string::npos ? d.size() : close + 1;
                continue;
            }
            const size_t e = token_end(p);
            if (e > p) {
                key += " " + d.substr(p, e - p);
                ++k;
            }
            p = e;
        }
        return key;
    }
    if (d.rfind("dispatch", 0) == 0) {
        cat = 1;
        const size_t e1 = token_end(0);
        const size_t e2 = e1 < d.size() ? token_end(e1 + 1) : e1;
        std::string key = d.substr(0, e2);
        if (const size_t tg = d.find(" tg=", e2); tg != std::string::npos) {
            key += d.substr(tg, token_end(tg + 1) - tg);
        }
        return key;
    }
    cat = 2;
    return d.substr(0, std::min<size_t>(d.size(), 60));
}

void init_gpu_timestamps(VkDevice dev) {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_vk->physical_device(), &props);
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(g_vk->physical_device(), &nq, nullptr);
    std::vector<VkQueueFamilyProperties> qf(nq);
    vkGetPhysicalDeviceQueueFamilyProperties(g_vk->physical_device(), &nq, qf.data());
    const uint32_t fam = g_vk->graphics_queue_family();
    const uint32_t bits = fam < nq ? qf[fam].timestampValidBits : 0;
    if (bits == 0 || props.limits.timestampPeriod <= 0.0f) {
        CYP_LOGW(kTag, "GPU timestamps unsupported on the graphics queue: no per-unit GPU timing");
        return;
    }
    VkQueryPoolCreateInfo qci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qci.queryCount = kBcSlots;
    if (vkCreateQueryPool(dev, &qci, nullptr, &g_ts_pool) != VK_SUCCESS) {
        g_ts_pool = VK_NULL_HANDLE;
        return;
    }
    g_ts_period_ns = props.limits.timestampPeriod;
    g_ts_mask = bits >= 64 ? ~0ULL : ((1ULL << bits) - 1);
    CYP_LOGI(kTag, "GPU timestamps on: period %.3f ns, %u valid bits", g_ts_period_ns, bits);
}

// Completion thread, after the command buffer's fence signalled.
void gpu_timing_collect(uint64_t submit_seq) {
    if (g_ts_pool == VK_NULL_HANDLE || !g_vk) return;
    std::vector<uint32_t> seqs;
    {
        std::lock_guard lock(g_ts_mtx);
        auto it = g_ts_pending.find(submit_seq);
        if (it == g_ts_pending.end()) return;
        seqs = std::move(it->second);
        g_ts_pending.erase(it);
    }
    if (seqs.size() < 2) return;
    std::vector<uint64_t> ts(seqs.size(), 0);
    for (size_t i = 0; i < seqs.size();) {
        const uint32_t first_slot = seqs[i] % kBcSlots;
        size_t run = 1;
        while (i + run < seqs.size() && (seqs[i + run] % kBcSlots) == first_slot + run) ++run;
        uint64_t stack_raw[64];
        std::vector<uint64_t> heap_raw;
        uint64_t* raw = stack_raw;
        if (run * 2 > 64) {
            heap_raw.resize(run * 2, 0);
            raw = heap_raw.data();
        }
        if (vkGetQueryPoolResults(g_vk->device(), g_ts_pool, first_slot, static_cast<uint32_t>(run),
                                  run * 2 * sizeof(uint64_t), raw, 2 * sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != VK_SUCCESS) {
            return;  // slot reused or not written: skip this command buffer
        }
        for (size_t k = 0; k < run; ++k) {
            if (raw[k * 2 + 1] == 0) return;
            ts[i + k] = raw[k * 2] & g_ts_mask;
        }
        i += run;
    }
    auto span_ms = [](uint64_t a, uint64_t b) {
        return b >= a ? static_cast<double>(b - a) * g_ts_period_ns * 1e-6 : 0.0;
    };
    const double cb_ms = span_ms(ts.front(), ts.back());
    // Sampled profiling: one frame in kProfileEvery carries timestamps; scale to an every-frame estimate.
    const double sample_scale = g_bc_forensic ? 1.0 : static_cast<double>(kProfileEvery);
    g_gpu_busy_ns_total.fetch_add(static_cast<uint64_t>(cb_ms * 1e6 * sample_scale), std::memory_order_relaxed);
    std::vector<std::pair<double, uint32_t>> units;
    units.reserve(seqs.size() - 1);
    for (size_t i = 1; i < seqs.size(); ++i) units.emplace_back(span_ms(ts[i - 1], ts[i]), seqs[i]);
    // Every unit's description, for the per-shader aggregate (profile_unit_key).
    std::vector<std::pair<double, std::string>> all;
    all.reserve(units.size());
    {
        std::lock_guard lock(g_trace_mtx);
        for (const auto& [ms, s] : units) all.emplace_back(ms, g_bc_desc[s % kBcSlots].substr(0, 240));
    }
    std::vector<std::pair<double, std::string>> named;
    {
        std::vector<size_t> order(all.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return all[a].first > all[b].first; });
        for (size_t i = 0; i < std::min<size_t>(6, order.size()); ++i) named.push_back(all[order[i]]);
    }
    std::lock_guard lock(g_ts_mtx);
    g_ts_window_gpu_ms += cb_ms;
    g_ts_window_max_cb_ms = std::max(g_ts_window_max_cb_ms, cb_ms);
    ++g_ts_window_cbs;
    for (const auto& [ms, desc] : all) {
        int cat = 2;
        const std::string key = profile_unit_key(desc, cat);
        ProfileAgg& a = g_ts_agg[key];
        a.sum_ms += ms;
        a.count += 1;
        if (const size_t b = desc.find("{d="); b != std::string::npos) {
            unsigned dr = 0;
            unsigned long long vt = 0;
            if (std::sscanf(desc.c_str() + b, "{d=%u v=%llu}", &dr, &vt) == 2) {
                a.draws += dr;
                a.verts += vt;
            }
        }
        if (ms >= a.max_ms) {
            a.max_ms = ms;
            a.example = desc;
        }
        g_ts_cat_ms[cat] += ms;
        g_ts_cat_n[cat] += 1;
        if (cat == 0) note_render_target_time(desc, ms);
    }
    for (auto& [ms, desc] : named) {
        auto it = std::find_if(g_ts_slowest.begin(), g_ts_slowest.end(),
                               [&](const SlowUnit& x) { return x.desc == desc; });
        if (it != g_ts_slowest.end()) {
            it->max_ms = std::max(it->max_ms, ms);
            it->sum_ms += ms;
            it->count += 1;
        } else if (g_ts_slowest.size() < 48 || ms > g_ts_slowest.back().max_ms) {
            if (g_ts_slowest.size() >= 48) g_ts_slowest.pop_back();
            g_ts_slowest.push_back({ms, ms, 1, std::move(desc)});
        }
    }
    std::sort(g_ts_slowest.begin(), g_ts_slowest.end(),
              [](const SlowUnit& a, const SlowUnit& b) { return a.max_ms > b.max_ms; });
}

// Frame-pacing log: GPU execution time of the window and its slowest units; resets the window.
void log_gpu_timing_window(double secs, uint64_t frames) {
    if (g_ts_pool == VK_NULL_HANDLE) return;
    std::vector<SlowUnit> top;
    std::unordered_map<std::string, ProfileAgg> agg;
    std::unordered_map<std::string, RtAgg> rt;
    double gpu_ms, max_cb, cat_ms[3];
    uint64_t cbs, cat_n[3];
    {
        std::lock_guard lock(g_ts_mtx);
        top.swap(g_ts_slowest);
        agg.swap(g_ts_agg);
        rt.swap(g_ts_rt);
        gpu_ms = g_ts_window_gpu_ms;
        max_cb = g_ts_window_max_cb_ms;
        cbs = g_ts_window_cbs;
        for (int i = 0; i < 3; ++i) {
            cat_ms[i] = g_ts_cat_ms[i];
            cat_n[i] = g_ts_cat_n[i];
            g_ts_cat_ms[i] = 0.0;
            g_ts_cat_n[i] = 0;
        }
        g_ts_window_gpu_ms = 0.0;
        g_ts_window_max_cb_ms = 0.0;
        g_ts_window_cbs = 0;
    }
    // Timed frames of the window: every frame in forensic mode, else one in kProfileEvery.
    const double sample = g_bc_forensic ? 1.0 : static_cast<double>(kProfileEvery);
    const double fdiv = std::max(1.0, static_cast<double>(frames) / sample);
    CYP_LOGI(kTag, "GPU timing %.1fs (%s): executing %.0f%% of the time (%.1f ms/frame over %llu timed cmdbufs, longest "
             "cmdbuf %.1f ms)",
             secs, g_bc_forensic ? "every frame, forensic breadcrumbs" : "sampled 1 frame in 8",
             secs > 0 ? 100.0 * gpu_ms * sample / (secs * 1000.0) : 0.0, gpu_ms / fdiv,
             static_cast<unsigned long long>(cbs), max_cb);
    CYP_LOGI(kTag, "GPU profile per frame: render passes %.2f ms (%.1f units) | compute %.2f ms (%.1f dispatches) | "
             "other %.2f ms (%.1f units)",
             cat_ms[0] / fdiv, static_cast<double>(cat_n[0]) / fdiv, cat_ms[1] / fdiv,
             static_cast<double>(cat_n[1]) / fdiv, cat_ms[2] / fdiv, static_cast<double>(cat_n[2]) / fdiv);
    std::vector<std::pair<std::string, ProfileAgg>> rows(agg.begin(), agg.end());
    std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) { return a.second.sum_ms > b.second.sum_ms; });
    const double total = cat_ms[0] + cat_ms[1] + cat_ms[2];
    for (size_t i = 0; i < std::min<size_t>(16, rows.size()); ++i) {
        const ProfileAgg& a = rows[i].second;
        char dv[96] = "";
        if (a.draws) {
            std::snprintf(dv, sizeof(dv), " draws=%.0f verts=%.0fk/frame", static_cast<double>(a.draws) / fdiv,
                          static_cast<double>(a.verts) / fdiv / 1000.0);
        }
        CYP_LOGI(kTag, "  GPU top %2zu: %6.2f ms/frame (%4.1f%%) x%.1f/frame max %.2f ms%s: %s", i + 1, a.sum_ms / fdiv,
                 total > 0 ? 100.0 * a.sum_ms / total : 0.0, static_cast<double>(a.count) / fdiv, a.max_ms, dv,
                 rows[i].first.c_str());
        if (i < 8) log_driver_stats_for_key(rows[i].first);
        note_hot_pipelines(rows[i].first, a.sum_ms / fdiv);  // all 16 rows: save_hot_pipelines picks per category
    }
    save_hot_pipelines();
    if (!rt.empty()) {
        std::vector<std::pair<std::string, RtAgg>> rows_rt(rt.begin(), rt.end());
        std::sort(rows_rt.begin(), rows_rt.end(),
                  [](const auto& a, const auto& b) { return a.second.sum_ms > b.second.sum_ms; });
        const uint32_t null_fs = g_null_fs_pipelines.load(std::memory_order_relaxed);
        const std::string null_note =
            (g_gbuffer_null_fs || g_gbuffer_null_vs)
                ? (std::string(g_gbuffer_null_vs ? " EXPERIMENT: null vertex + fragment shader in "
                                                 : " EXPERIMENT: null fragment shader in ") +
                   std::to_string(null_fs) + " G-buffer pipelines")
                : "";
        CYP_LOGI(kTag, "GPU per render target (render passes by first attachment, %zu targets)%s:", rows_rt.size(),
                 null_note.c_str());
        for (size_t i = 0; i < std::min<size_t>(8, rows_rt.size()); ++i) {
            const RtAgg& a = rows_rt[i].second;
            CYP_LOGI(kTag, "  GPU rt %2zu: %6.2f ms/frame (%4.1f%% of render passes) %5.1f passes/frame, %5.1f load it, "
                     "%4.0f draws/frame (%4.1f us/draw): %s fmt=%u n=%u%s",
                     i + 1, a.sum_ms / fdiv, cat_ms[0] > 0 ? 100.0 * a.sum_ms / cat_ms[0] : 0.0,
                     static_cast<double>(a.passes) / fdiv, static_cast<double>(a.loads) / fdiv,
                     static_cast<double>(a.draws) / fdiv, a.draws ? 1000.0 * a.sum_ms / static_cast<double>(a.draws) : 0.0,
                     rows_rt[i].first.c_str(), a.fmt, a.n_color,
                     a.ds ? " +ds" : "");
        }
    }
    for (size_t i = 0; i < std::min<size_t>(3, top.size()); ++i) {
        const SlowUnit& u = top[i];
        CYP_LOGI(kTag, "  slow GPU unit %8.2f ms (avg %.2f ms/frame, x%u): %s",
                 u.max_ms, u.sum_ms / fdiv, u.count, u.desc.c_str());
        log_driver_stats_for_key(u.desc);
    }
}

// cb_commit, right after trace_submit(): the just-submitted command buffer's breadcrumbs become its
// timestamp list, read back by gpu_timing_collect() on completion.
void gpu_timing_note_submit(uint64_t submit_seq) {
    if (g_ts_pool == VK_NULL_HANDLE) return;
    std::vector<uint32_t> seqs;
    {
        std::lock_guard lock(g_trace_mtx);
        if (g_recent_submit_seq == 0) return;
        seqs = g_submit_bc[(g_recent_submit_seq - 1) % g_submit_bc.size()].seqs;
    }
    if (seqs.size() < 2) return;
    std::lock_guard lock(g_ts_mtx);
    g_ts_pending[submit_seq] = std::move(seqs);
}

// GPU address of the indirect arguments of a dispatchIndirect breadcrumb (0 = none), guarded by g_trace_mtx.
// Every MTLBuffer is host-mapped, so a hang dump can show the group counts the GPU actually read.
std::array<uint64_t, kBcSlots> g_bc_indirect_addr{};
std::string describe_indirect_args(uint64_t addr);  // defined with the buffer-range registry
void log_53f4_slot_at_fault();                       // defined with the bindless slot diagnostics

// True when `cb` records breadcrumbs (callers skip building the description and the pre-breadcrumb barrier otherwise).
bool bc_wanted(const CypMTLCommandBuffer* cb) {
    return g_breadcrumb_buf.buffer != VK_NULL_HANDLE && cb && cb->profiled &&
           (g_bc_forensic || g_ts_pool != VK_NULL_HANDLE);
}

// Caller holds g_vk_cmd_mtx. In forensic mode it has recorded a barrier ordering the previous work before TRANSFER
// (bc_barrier_needed()). `owner` is the CypMTLCommandBuffer that `cmd` belongs to (the key trace_submit uses).
uint32_t breadcrumb(const void* owner, VkCommandBuffer cmd, std::string desc, uint64_t indirect_addr = 0) {
    if (cmd == VK_NULL_HANDLE || !bc_wanted(static_cast<const CypMTLCommandBuffer*>(owner))) return 0;
    uint32_t seq = g_bc_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    if (seq == 0) seq = g_bc_seq.fetch_add(1, std::memory_order_relaxed) + 1;  // 0 means "never written"
    {
        std::lock_guard lock(g_trace_mtx);
        g_bc_desc[seq % kBcSlots] = std::move(desc);
        g_bc_indirect_addr[seq % kBcSlots] = indirect_addr;
        g_cb_bc[owner].push_back(seq);
    }
    if (g_bc_forensic) {
        vkCmdFillBuffer(cmd, g_breadcrumb_buf.buffer, static_cast<VkDeviceSize>(seq % kBcSlots) * 4, 4, seq);
    }
    if (g_ts_pool != VK_NULL_HANDLE) {
        vkCmdResetQueryPool(cmd, g_ts_pool, seq % kBcSlots, 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_ts_pool, seq % kBcSlots);
    }
    return seq;
}

// Splits a breadcrumb description into its pipeline tags: "cs:<hash12>[(stub)]" or
// "vs:<hash12>[(stub)]+fs:<hash12>[(stub)]" (trace_fn_tag format; "-" for a missing stage).
std::vector<std::string> breadcrumb_shader_tokens(const std::string& d) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < d.size()) {
        size_t end = d.find(' ', pos);
        if (end == std::string::npos) end = d.size();
        const std::string tok = d.substr(pos, end - pos);
        if (tok.rfind("cs:", 0) == 0 || tok.rfind("vs:", 0) == 0) out.push_back(tok);
        pos = end + 1;
    }
    return out;
}

// One stage tag "<st>:<hash12>" if the token names a real (non-stub) shader of that stage, else "".
std::string breadcrumb_stage_tag(const std::string& tok, const char* stage) {
    const size_t p = tok.find(stage);
    if (p == std::string::npos || tok.size() < p + 15) return {};
    if (tok.compare(p + 15, 6, "(stub)") == 0) return {};
    return tok.substr(p, 15);
}

// Set once a suspect was picked while the GPU was still stuck (5 s watchdog). The DEVICE_LOST dump that usually
// follows seconds later sees a window of newer submissions that never started and must not blame those.
std::atomic<bool> g_bc_hang_dumped{false};

void dump_breadcrumbs(bool from_hang_watchdog = false) {
    if (!g_breadcrumb_buf.mapped) return;
    if (!g_bc_forensic) {
        CYP_LOGW(kTag, "GPU breadcrumbs are off: no faulting-unit report. Create an empty file "
                       "\"cyport_gpu_breadcrumbs\" next to the game folder and reproduce to get one.");
        return;
    }
    const auto* slots = static_cast<const uint32_t*>(g_breadcrumb_buf.mapped);
    const uint32_t issued = g_bc_seq.load(std::memory_order_relaxed);
    // A slot is reused kBcSlots breadcrumbs later; anything that old is treated as completed.
    auto landed = [&](uint32_t s) {
        return issued - s >= kBcSlots || __atomic_load_n(&slots[s % kBcSlots], __ATOMIC_ACQUIRE) == s;
    };
    std::lock_guard lock(g_trace_mtx);
    const uint64_t total = g_recent_submit_seq;
    const uint64_t n = std::min<uint64_t>(total, g_submit_bc.size());
    const SubmittedBreadcrumbs* sus_sb = nullptr;
    size_t sus_idx = 0;
    uint64_t complete_cbs = 0, untouched_cbs = 0, partial_cbs = 0;
    for (uint64_t i = total - n; i < total; ++i) {
        const SubmittedBreadcrumbs& sb = g_submit_bc[i % g_submit_bc.size()];
        if (sb.seqs.empty()) continue;
        size_t done = 0, first_open = sb.seqs.size();
        for (size_t k = 0; k < sb.seqs.size(); ++k) {
            if (landed(sb.seqs[k])) {
                ++done;
            } else if (first_open == sb.seqs.size()) {
                first_open = k;
            }
        }
        if (done == sb.seqs.size()) {
            ++complete_cbs;
        } else if (done == 0) {
            ++untouched_cbs;
        } else {
            ++partial_cbs;
        }
        if (!sus_sb && first_open < sb.seqs.size()) {
            sus_sb = &sb;
            sus_idx = first_open;
        }
    }
    CYP_LOGE("CYP_MTL", "GPU breadcrumbs%s (%u recorded): of the last %llu submitted command buffers with breadcrumbs, "
             "%llu completed, %llu partially, %llu not started", from_hang_watchdog ? " [GPU stuck for 5 s]" : "", issued,
             static_cast<unsigned long long>(n), static_cast<unsigned long long>(complete_cbs),
             static_cast<unsigned long long>(partial_cbs), static_cast<unsigned long long>(untouched_cbs));
    // Nothing in the window started: the stuck work was submitted before it (the queue executes in order), so
    // the first unit of the window is not the culprit.
    const bool window_untouched = complete_cbs == 0 && partial_cbs == 0;
    if (!sus_sb) {
        CYP_LOGE("CYP_MTL", "  every breadcrumb of the last %llu submissions landed: the fault is in work without "
                 "breadcrumbs (blit/copy/present) or in an older submission", static_cast<unsigned long long>(n));
        return;
    }
    const auto& seqs = sus_sb->seqs;
    CYP_LOGE("CYP_MTL", "  first unfinished work is in command buffer #%llu (frame %llu), unit %zu of %zu:",
             static_cast<unsigned long long>(sus_sb->submit_no), static_cast<unsigned long long>(sus_sb->frame),
             sus_idx + 1, seqs.size());
    const size_t from = sus_idx > 2 ? sus_idx - 2 : 0;
    const size_t to = std::min(seqs.size(), sus_idx + 6);
    for (size_t k = from; k < to; ++k) {
        const uint32_t s = seqs[k];
        const uint64_t ia = g_bc_indirect_addr[s % kBcSlots];
        CYP_LOGE("CYP_MTL", "  %s #%u: %s%s", k == sus_idx ? "SUSPECT  " : (landed(s) ? "completed" : "pending  "), s,
                 g_bc_desc[s % kBcSlots].c_str(), ia ? (" " + describe_indirect_args(ia)).c_str() : "");
    }
    if (window_untouched) {
        CYP_LOGE("CYP_MTL", "  none of these %llu command buffers started: the stuck work is older than the breadcrumb "
                 "window%s; nothing auto-disabled", static_cast<unsigned long long>(n),
                 g_bc_hang_dumped.load() ? " (see the [GPU stuck for 5 s] dump above)" : "");
        return;
    }
    if (!from_hang_watchdog && g_bc_hang_dumped.load()) {
        CYP_LOGE("CYP_MTL", "  a suspect was already picked while the GPU was stuck (dump above): nothing auto-disabled");
        return;
    }
    if (from_hang_watchdog) g_bc_hang_dumped.store(true);

    // Pick the culprit to disable on the next launch. Work that binds no shader (a clear-only render pass)
    // cannot fault by itself: the GPU overlaps consecutive passes, so blame the next unfinished unit of the
    // same command buffer that does run shaders.
    size_t pick = seqs.size();
    std::vector<std::string> toks;
    for (size_t k = sus_idx; k < seqs.size() && k < sus_idx + 8; ++k) {
        if (k != sus_idx && landed(seqs[k])) continue;
        toks = breadcrumb_shader_tokens(g_bc_desc[seqs[k] % kBcSlots]);
        if (!toks.empty()) {
            pick = k;
            break;
        }
    }
    if (pick == seqs.size()) {
        CYP_LOGE("CYP_MTL", "  no shader-running work near the suspect: nothing auto-disabled");
        return;
    }
    const std::string& d = g_bc_desc[seqs[pick] % kBcSlots];
    if (pick != sus_idx) {
        CYP_LOGE("CYP_MTL", "  suspect #%u runs no shaders; blaming the next unfinished unit #%u instead", seqs[sus_idx],
                 seqs[pick]);
    }
    // A dispatch names exactly one shader. A render pass is only auto-disabled when it binds one PSO:
    // its fragment shader first, its vertex shader if the fragment shader is already a stub.
    std::string tag;
    if (toks.size() != 1) {
        CYP_LOGE("CYP_MTL", "  #%u binds %zu pipelines: not auto-disabled (see the tags above)", seqs[pick], toks.size());
        return;
    }
    if (d.rfind("dispatch", 0) == 0) {
        tag = breadcrumb_stage_tag(toks[0], "cs:");
    } else {
        tag = breadcrumb_stage_tag(toks[0], "fs:");
        if (tag.empty()) tag = breadcrumb_stage_tag(toks[0], "vs:");
    }
    if (tag.empty()) {
        CYP_LOGE("CYP_MTL", "  #%u already runs only stubs: nothing left to disable", seqs[pick]);
        return;
    }
    if (tag == "cs:53f4e96f7f11") log_53f4_slot_at_fault();
    const uint32_t strikes = record_gpu_fault_shader(tag, "breadcrumb #" + std::to_string(seqs[pick]) + ": " + d);
    if (strikes >= kGpuFaultStrikes) {
        CYP_LOGE("CYP_MTL", "Shader %s blamed for GPU fault #%u with this driver: it runs as a STUB from the next "
                 "launch, the picture will be incomplete (list: shader_cache/v<N>/gpu_faults.txt, kept across "
                 "versions; the launcher resets it)", tag.c_str(), strikes);
    } else if (strikes != 0) {
        CYP_LOGE("CYP_MTL", "Shader %s blamed for GPU fault #%u with this driver: it still runs for real on the next "
                 "launch, a stub after %u (list: shader_cache/v<N>/gpu_faults.txt)", tag.c_str(), strikes,
                 kGpuFaultStrikes);
    }
}

void dump_recent_submits() {
    std::lock_guard lock(g_trace_mtx);
    const size_t n = std::min<uint64_t>(g_recent_submit_seq, g_recent_submits.size());
    CYP_LOGE("CYP_MTL", "Last %zu submitted command buffers before the failure (oldest first):", n);
    for (uint64_t i = g_recent_submit_seq - n; i < g_recent_submit_seq; ++i) {
        const std::string& s = g_recent_submits[i % g_recent_submits.size()];
        for (size_t off = 0; off < s.size(); off += 1800) {
            CYP_LOGE("CYP_MTL", "  %s%s", off ? "... " : "", s.substr(off, 1800).c_str());
        }
    }
}

// Fixed-function state of a render encoder that Vulkan pipelines take as dynamic state (Metal defaults).
struct EncoderRasterState {
    DepthStencilValues ds{};
    uint32_t stencil_ref_front = 0, stencil_ref_back = 0;
    uint32_t cull = 0;     // MTLCullModeNone
    uint32_t winding = 0;  // MTLWindingClockwise
    uint32_t depth_clip_mode = 0;  // MTLDepthClipModeClip (0 = Clip, 1 = Clamp)
    float bias = 0.0f, bias_slope = 0.0f, bias_clamp = 0.0f;
    float blend_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool dirty = true;     // re-applied before the next draw
};

struct CypMTLRenderCommandEncoder : objc::ObjcObject {
    CypMTLCommandBuffer* cmd_buf = nullptr;
    // Where draws and state are recorded (cmd, raster_owner, bound descriptor set, topology): cmd_buf itself, or
    // for a sub-encoder of a parallel encoder a private recording state whose cmd is the sub-encoder's secondary
    // command buffer. cmd_buf stays the Metal command buffer (traces, breadcrumbs, owned Vulkan objects).
    CypMTLCommandBuffer* rec = nullptr;
    CypMTLRenderCommandEncoder* parallel_root = nullptr;  // root encoder when parallel_child == true
    CypMTLRenderPipelineState* active_pso = nullptr;
    VkPipeline bound_pipeline = VK_NULL_HANDLE;
    VkFramebuffer active_fb = VK_NULL_HANDLE;
    VkRenderPass active_render_pass = VK_NULL_HANDLE;
    RtSignature active_sig{};  // attachment formats of the open render pass
    EncoderRasterState raster{};  // objects are calloc'ed: cb_render_encoder assigns the defaults explicitly
    uint64_t att_hash = 0;  // attachment views + extent of the pass (render pass statistics)
    bool in_render_pass = false;
    bool parallel_child = false;
    bool is_swapchain_pass = false;
    VkViewport cur_vp{};
    VkRect2D cur_sc{};
    StageArgs vs_args{};
    StageArgs fs_args{};
    uint64_t vs_args_bda = 0;
    uint64_t fs_args_bda = 0;
    bool vs_args_dirty = true;
    bool fs_args_dirty = true;
    uint64_t vs_buf_base[32]{};
    uint64_t fs_buf_base[32]{};
    // Vertex buffers as VkBuffer + offset, for the PSO's vertex input bindings (vkCmdBindVertexBuffers).
    VkBuffer vb_buf[32]{};
    VkDeviceSize vb_off[32]{};
    VkDeviceSize vb_base_off[32]{};  // offset of the bound MTLBuffer inside vb_buf (setVertexBufferOffset: adds to it)
    uint64_t vb_stride[32]{};        // attributeStride of the *:attributeStride: setters (0 = not given)
    // Vertex / index buffer bindings this encoder last recorded into rec->cmd (redundant binds are skipped). Valid
    // only while the encoder stays rec's raster owner: apply_raster_state_locked clears the flags on an owner change.
    // Zero (calloc) = invalid. vb_last_stride is kVbStrideStatic for a bind without a stride (non-dynamic PSO).
    bool vb_cache_valid = false;
    bool ib_cache_valid = false;
    bool vb_pipe_rebound = false;  // setRenderPipelineState: changed the pipeline since the last vertex-buffer bind
    VkBuffer vb_last_buf[32]{};
    VkDeviceSize vb_last_off[32]{};
    VkDeviceSize vb_last_stride[32]{};
    VkBuffer ib_last_buf = VK_NULL_HANDLE;
    VkDeviceSize ib_last_off = 0;
    VkIndexType ib_last_type = VK_INDEX_TYPE_UINT16;
    // Frame probe (see frame_probe): attachments of a probed pass (absolute mip/layer), sampled after the pass,
    // and the first fragment textures (sampled after a swapchain pass: the image that ends up on screen).
    CypMTLTexture* probe_tex[kMaxColorAttachments + 1]{};
    uint32_t probe_mip[kMaxColorAttachments + 1]{};
    uint32_t probe_layer[kMaxColorAttachments + 1]{};
    uint32_t probe_n = 0;
    uint32_t probe_pass = 0;
    uint32_t probe_draws = 0;  // draws of the probed pass whose descriptor-table textures were logged
    // GPU profile: draws and vertex invocations (indices/vertices x instances; indirect draws count as draws only)
    // recorded in this pass, reported with its timing as "{d=<draws> v=<vertices>}".
    uint32_t prof_draws = 0;
    uint64_t prof_verts = 0;
    // Skinning statistics (skin_stats): vertex invocations of draws whose vertex shader skins (CypMTLFunction::skinned)
    // and of the others, and the pass kind (0 other, 1 G-buffer, 2 depth only).
    uint64_t skin_verts = 0, static_verts = 0;
    uint32_t skin_draws = 0;
    uint8_t pass_kind = 0;
    // LRZ / stencil statistics (lrz_stats): draws by stencil class into a depth-stencil target with stencil, and the
    // stencil write mask of the tagging draws (lrz_tag_mask 0 = none yet, lrz_mask_mixed = two different masks).
    uint32_t lrz_cls[5]{};
    uint8_t lrz_tag_mask = 0;
    bool lrz_mask_mixed = false;
    CypMTLTexture* fs_tex_obj[4]{};
};

struct CypMTLComputeCommandEncoder : objc::ObjcObject {
    CypMTLCommandBuffer* cmd_buf = nullptr;
    CypMTLComputePipelineState* active_pso = nullptr;
    VkPipeline bound_pipeline = VK_NULL_HANDLE;
    StageArgs cs_args{};
    // Address of the copy of cs_args the last dispatch used (0 = none yet: the object is calloc'ed) and whether a
    // table slot the shaders read changed since (see stage_args_slot_in_table).
    uint64_t cs_args_bda = 0;
    bool cs_args_dirty = false;
    uint64_t cs_buf_base[32]{};
    // Frame probe: shader tags of the dispatches recorded by this encoder in a probed frame.
    char probe_tags[240]{};
    uint32_t probe_ndisp = 0;
    uint32_t probe_cs = 0;  // probe sequence number of this encoder (assigned at its first probed dispatch)
};

// Frame probe (defined with the render-pass code): registry of large storage textures (compute outputs).
namespace frame_probe {
void watch_add(CypMTLTexture* t);
void watch_remove(CypMTLTexture* t);
}  // namespace frame_probe

objc::ObjcClass* g_cls_device = nullptr;
objc::ObjcClass* g_cls_queue = nullptr;
objc::ObjcClass* g_cls_cmd_buf = nullptr;
objc::ObjcClass* g_cls_render_enc = nullptr;
objc::ObjcClass* g_cls_compute_enc = nullptr;
objc::ObjcClass* g_cls_buffer = nullptr;
objc::ObjcClass* g_cls_texture = nullptr;
objc::ObjcClass* g_cls_tex_desc = nullptr;
objc::ObjcClass* g_cls_library = nullptr;
objc::ObjcClass* g_cls_function = nullptr;
objc::ObjcClass* g_cls_rp_desc = nullptr;
objc::ObjcClass* g_cls_rp_color_arr = nullptr;
objc::ObjcClass* g_cls_rp_color = nullptr;
objc::ObjcClass* g_cls_pso_desc = nullptr;
objc::ObjcClass* g_cls_pso_color_arr = nullptr;
objc::ObjcClass* g_cls_vtx_desc = nullptr;
objc::ObjcClass* g_cls_vtx_attr = nullptr;
objc::ObjcClass* g_cls_vtx_attr_arr = nullptr;
objc::ObjcClass* g_cls_vtx_layout = nullptr;
objc::ObjcClass* g_cls_vtx_layout_arr = nullptr;
objc::ObjcClass* g_cls_pso_color = nullptr;
objc::ObjcClass* g_cls_pso = nullptr;
objc::ObjcClass* g_cls_compute_pso = nullptr;
objc::ObjcClass* g_cls_layer = nullptr;
objc::ObjcClass* g_cls_drawable = nullptr;

CypMTLDevice* g_default_device = nullptr;

int64_t mono_now_ns();

// g_vk_cmd_mtx guards every Vulkan recording call of every game thread. To see whether it serializes the game's
// parallel render threads (the CPU sits half-idle while GPU busy is < 50%), it counts acquisitions, contended
// acquisitions with their wait time, and the time it is held, per thread (logged next to "Frame pacing").
struct LockThreadStat {
    std::atomic<int> tid{0};
    std::atomic<uint64_t> acq{0}, contended{0}, wait_ns{0}, hold_ns{0};
};
constexpr int kLockThreadSlots = 48;
std::array<LockThreadStat, kLockThreadSlots> g_lock_thread_stats;
std::atomic<int> g_lock_thread_next{0};
LockThreadStat* lock_thread_stat() {
    thread_local LockThreadStat* t_stat = nullptr;
    thread_local bool t_init = false;
    if (!t_init) {
        t_init = true;
        const int i = g_lock_thread_next.fetch_add(1, std::memory_order_relaxed);
        if (i < kLockThreadSlots) {
            t_stat = &g_lock_thread_stats[static_cast<size_t>(i)];
            t_stat->tid.store(static_cast<int>(gettid()), std::memory_order_relaxed);
        }
    }
    return t_stat;
}
// The recording lock is a reader-writer lock (0.1.83; it was one mutex for everything, and the game's 7 render
// threads waited ~88 ms per frame on it in 0.1.78):
//   * shared ("recording") mode: a thread records into ONE recording target -- a primary command buffer or a
//     parallel sub-encoder's secondary -- under that target's rec_mtx (RecGuard). Every recording target owns its
//     VkCommandPool, so targets of different threads record at the same time (Vulkan only requires the pool to be
//     externally synchronised). Shared holders may only touch their own target and encoder, read global state, and
//     use global state that has a lock of its own (g_cmd_handles_mtx, g_trace_mtx, the bindless and args-ring locks,
//     g_rp_fb_mtx) or atomic access (tracked image layouts: layout_now / set_layout). Render pass begin is one of
//     them since 2026-11-28 (except with the frame probe or into a swapchain image);
//   * exclusive mode (lock_guard, every other site): no recording runs. Encoder begin / end, blits, commit, resource
//     creation, the init batch, caches and the global pool keep the old "one thread at a time" guarantee and need no
//     further locking against recording threads.
// Writer-preferring: a waiting exclusive locker (commit, a new encoder) holds back new shared lockers, so a stream
// of draws on 7 threads cannot starve it. Never re-acquire it shared while holding it (a waiting writer deadlocks).
// Counts acquisitions, contended acquisitions with their wait time, and (perf diagnostics) the time it is held, per
// mode and per thread ("Recording lock" line next to "Frame pacing").
class RecordingLock {
public:
    RecordingLock() {
        pthread_rwlockattr_t a;
        pthread_rwlockattr_init(&a);
        pthread_rwlockattr_setkind_np(&a, PTHREAD_RWLOCK_PREFER_WRITER_NONRECURSIVE_NP);
        pthread_rwlock_init(&rw_, &a);
        pthread_rwlockattr_destroy(&a);
    }
    RecordingLock(const RecordingLock&) = delete;
    RecordingLock& operator=(const RecordingLock&) = delete;

    void lock() {
        LockThreadStat* ts = lock_thread_stat();
        if (pthread_rwlock_trywrlock(&rw_) != 0) {
            const int64_t t0 = mono_now_ns();
            pthread_rwlock_wrlock(&rw_);
            note_wait(ts, static_cast<uint64_t>(mono_now_ns() - t0), contended_, wait_ns_);
        }
        acq_.fetch_add(1, std::memory_order_relaxed);
        if (ts) ts->acq.fetch_add(1, std::memory_order_relaxed);
        owner_ = ts;
        // Hold time (two clock reads per acquisition) only with performance diagnostics; the "Recording lock" line
        // then reports no hold share. Acquisitions and waits (contended path only) are always counted.
        locked_ns_ = g_perf_diag ? mono_now_ns() : 0;
    }
    bool try_lock() {
        if (pthread_rwlock_trywrlock(&rw_) != 0) return false;
        LockThreadStat* ts = lock_thread_stat();
        acq_.fetch_add(1, std::memory_order_relaxed);
        if (ts) ts->acq.fetch_add(1, std::memory_order_relaxed);
        owner_ = ts;
        locked_ns_ = g_perf_diag ? mono_now_ns() : 0;
        return true;
    }
    void unlock() {
        if (locked_ns_ != 0) {
            const uint64_t h = static_cast<uint64_t>(mono_now_ns() - locked_ns_);
            hold_ns_.fetch_add(h, std::memory_order_relaxed);
            if (owner_) owner_->hold_ns.fetch_add(h, std::memory_order_relaxed);
        }
        pthread_rwlock_unlock(&rw_);
    }
    void lock_shared() {
        LockThreadStat* ts = lock_thread_stat();
        if (pthread_rwlock_tryrdlock(&rw_) != 0) {
            const int64_t t0 = mono_now_ns();
            pthread_rwlock_rdlock(&rw_);
            note_wait(ts, static_cast<uint64_t>(mono_now_ns() - t0), sh_contended_, sh_wait_ns_);
        }
        sh_acq_.fetch_add(1, std::memory_order_relaxed);
        if (ts) ts->acq.fetch_add(1, std::memory_order_relaxed);
        t_shared_since_ = g_perf_diag ? mono_now_ns() : 0;
    }
    void unlock_shared() {
        if (t_shared_since_ != 0) {
            const uint64_t h = static_cast<uint64_t>(mono_now_ns() - t_shared_since_);
            sh_hold_ns_.fetch_add(h, std::memory_order_relaxed);
            if (LockThreadStat* ts = lock_thread_stat()) ts->hold_ns.fetch_add(h, std::memory_order_relaxed);
        }
        pthread_rwlock_unlock(&rw_);
    }
    // Exclusive mode, then shared mode (hold time of shared holders overlaps: it is CPU time spent recording).
    std::atomic<uint64_t> acq_{0}, contended_{0}, wait_ns_{0}, hold_ns_{0};
    std::atomic<uint64_t> sh_acq_{0}, sh_contended_{0}, sh_wait_ns_{0}, sh_hold_ns_{0};

private:
    static void note_wait(LockThreadStat* ts, uint64_t w, std::atomic<uint64_t>& n, std::atomic<uint64_t>& ns) {
        n.fetch_add(1, std::memory_order_relaxed);
        ns.fetch_add(w, std::memory_order_relaxed);
        if (ts) {
            ts->contended.fetch_add(1, std::memory_order_relaxed);
            ts->wait_ns.fetch_add(w, std::memory_order_relaxed);
        }
    }
    pthread_rwlock_t rw_;
    LockThreadStat* owner_ = nullptr;  // exclusive holder only
    int64_t locked_ns_ = 0;            // 0 = hold time not measured for this acquisition
    static inline thread_local int64_t t_shared_since_ = 0;
};
RecordingLock g_vk_cmd_mtx;

// --- Stage-0 measurements (docs/optimization-audit-4.md) -----------------------------------------------------------
// M2 "Thread scheduling": how the busiest threads are scheduled -- run / user / kernel time, waiting for a core,
//    sleeps and preemptions, and (sampled 20 times a second) which cores they are on and at what clock.
// M3 "GPU gaps": the completion thread knows when the GPU finished each command buffer; when the next one reached
//    the driver only later, the GPU had nothing queued. Each gap is split by what that next command buffer was doing:
//    not yet created by the game, being encoded (and how much of that our own frame pacing slept or waited), or
//    inside our commit (frame-generation plan, recording lock, submit). Work waiting on a semaphore inside the driver
//    counts as busy, as in "GPU busy".
// M4 "Heaps": what the game keeps alive in heaps (Metal sizes, aliasable resources included), what it marked
//    aliasable while still alive, and what usedSize / maxAvailableSizeWithAlignment: told it (the heap's usedSize only
//    grows). Up to 0.1.176 each of those resources was a separate allocation; the memory they really take since then
//    is the "Heap memory" line (heapmem).
// Logged every ~10 s next to "Frame pacing" (stage0::log_window).
namespace stage0 {

uint64_t rec_lock_wait_ns() {
    return g_vk_cmd_mtx.wait_ns_.load(std::memory_order_relaxed) +
           g_vk_cmd_mtx.sh_wait_ns_.load(std::memory_order_relaxed);
}

std::string thread_name(int tid) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%d/comm", tid);
    std::string name;
    if (FILE* f = std::fopen(path, "re")) {
        char b[64] = {};
        if (std::fgets(b, sizeof(b), f)) name = b;
        std::fclose(f);
    }
    while (!name.empty() && (name.back() == '\n' || name.back() == ' ')) name.pop_back();
    if (name.empty()) name = "tid" + std::to_string(tid);  // the thread is gone
    return name;
}

// Small text files of /proc and /sys: 0 / empty when unreadable.
size_t read_small(const char* path, char* buf, size_t cap) {
    const int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return 0;
    const ssize_t n = read(fd, buf, cap - 1);
    close(fd);
    buf[n > 0 ? n : 0] = 0;
    return n > 0 ? static_cast<size_t>(n) : 0;
}
uint64_t read_u64_file(const char* path) {
    char b[64];
    return read_small(path, b, sizeof(b)) ? std::strtoull(b, nullptr, 10) : 0;
}

// ---- M3: GPU gaps ----
enum PaceKind : uint8_t { kPaceInFlight, kPaceLowLatency, kPaceFpsLimit, kPaceAcquire, kPaceKinds };
struct PaceSpan {
    int64_t a = 0, b = 0;
    uint8_t kind = 0;
};
std::mutex g_pace_mtx;
std::array<PaceSpan, 64> g_pace_spans CYP_GUARDED_BY(g_pace_mtx) = {};
uint32_t g_pace_next CYP_GUARDED_BY(g_pace_mtx) = 0;

// A wait or sleep of the runtime's own frame pacing on a game thread, [a, b) in mono_now_ns.
void note_pace(PaceKind k, int64_t a, int64_t b) {
    vk::perf_hint::note_wait(b - a);  // ADPF (P1): the CPU part of a frame leaves out the runtime's own pacing
    if (b - a < 20'000) return;
    std::lock_guard lk(g_pace_mtx);
    g_pace_spans[g_pace_next++ % g_pace_spans.size()] = {a, b, static_cast<uint8_t>(k)};
}

struct GapStats {
    uint64_t gaps = 0, gaps_1ms = 0, gap_ns = 0;
    uint64_t between_ns = 0, inside_ns = 0;      // before the first command buffer of a frame / inside a frame
    uint64_t not_created_ns = 0, encoding_ns = 0;  // the game's part (encoding includes our pacing below)
    uint64_t pace_ns[kPaceKinds] = {};
    uint64_t fg_plan_ns = 0, commit_lock_ns = 0, submit_ns = 0;  // our commit
    uint64_t lock_waits_ns = 0;  // recording-lock waits of all threads during the game's part (summed over threads)
    std::array<std::pair<int, uint64_t>, 12> by_tid{};  // committing thread -> game's part
    struct Top {
        uint64_t gap = 0, not_created = 0, encoding = 0, pace = 0, ours = 0, encode_span = 0;
        uint32_t index = 0;
        int tid = 0;
        bool between = false;
    };
    std::array<Top, 3> top{};
};
std::mutex g_gap_mtx;
GapStats g_gap CYP_GUARDED_BY(g_gap_mtx);

// Completion thread only, for every command buffer in submission order, when it completed at `done_ns`. `ran_on_gpu`
// is false for command buffers without a fence (nothing recorded): they only move the frame position.
void note_cmdbuf_done(const CypMTLCommandBuffer* cb, int64_t done_ns, bool ran_on_gpu) {
    static bool s_frame_start = true;  // the next command buffer is the first after a presenting one
    static uint32_t s_index = 0;       // position of the next command buffer in its frame
    static uint64_t s_lock_prev = 0;   // recording-lock waits when the command buffer before completed
    static int64_t s_prev_done = 0;    // when the GPU finished the last command buffer that ran on it
    const bool between = s_frame_start;
    const uint32_t index = s_index;
    s_frame_start = cb->presents || (s_frame_start && !ran_on_gpu);
    s_index = cb->presents ? 0 : index + 1;
    if (!ran_on_gpu) return;
    const int64_t prev_done = s_prev_done;
    s_prev_done = done_ns;
    const uint64_t lock_prev = s_lock_prev;
    s_lock_prev = rec_lock_wait_ns();
    const int64_t queued = cb->queued_ns ? cb->queued_ns : cb->submit_ns;
    if (prev_done == 0 || cb->commit_call_ns == 0 || queued <= prev_done) return;
    auto part = [&](int64_t a, int64_t b) -> int64_t {
        a = std::max(a, prev_done);
        b = std::min(b, queued);
        return b > a ? b - a : 0;
    };
    const int64_t call = cb->commit_call_ns;
    const int64_t unlocked = std::max(call, cb->commit_unlocked_ns);
    const int64_t created = cb->created_ns ? std::min(cb->created_ns, call) : call;
    const int64_t gap = queued - prev_done;
    const int64_t game = part(prev_done, call);
    const int64_t not_created = part(prev_done, created);
    const int64_t fg_plan = part(call, unlocked);
    const int64_t lock = part(unlocked, cb->submit_ns);
    const int64_t submit = part(std::max(unlocked, cb->submit_ns), queued);
    int64_t pace[kPaceKinds] = {};
    int64_t pace_sum = 0;
    if (game > 0) {
        const int64_t a = prev_done, b = prev_done + game;
        {
            std::lock_guard lk(g_pace_mtx);
            for (const PaceSpan& s : g_pace_spans) {
                const int64_t o = std::min(b, s.b) - std::max(a, s.a);
                if (o > 0 && s.kind < kPaceKinds) pace[s.kind] += o;
            }
        }
        for (int64_t p : pace) pace_sum += p;
        if (pace_sum > game) {  // spans of different threads can overlap: scale them down to the game's part
            for (int64_t& p : pace) p = p * game / pace_sum;
            pace_sum = game;
        }
    }
    const uint64_t lock_at_call = cb->lock_wait_at_commit_ns;
    std::lock_guard lk(g_gap_mtx);
    GapStats& g = g_gap;
    ++g.gaps;
    if (gap >= 1'000'000) ++g.gaps_1ms;
    g.gap_ns += static_cast<uint64_t>(gap);
    (between ? g.between_ns : g.inside_ns) += static_cast<uint64_t>(gap);
    g.not_created_ns += static_cast<uint64_t>(not_created);
    g.encoding_ns += static_cast<uint64_t>(game - not_created);
    for (int k = 0; k < kPaceKinds; ++k) g.pace_ns[k] += static_cast<uint64_t>(pace[k]);
    g.fg_plan_ns += static_cast<uint64_t>(fg_plan);
    g.commit_lock_ns += static_cast<uint64_t>(lock);
    g.submit_ns += static_cast<uint64_t>(submit);
    if (call > prev_done && lock_at_call > lock_prev) g.lock_waits_ns += lock_at_call - lock_prev;
    if (game > 0) {
        auto* slot = &g.by_tid.back();  // the last slot collects threads that found no slot of their own
        for (auto& e : g.by_tid) {
            if (e.first == cb->commit_tid || e.first == 0) {
                slot = &e;
                break;
            }
        }
        if (slot->first == 0) slot->first = (slot == &g.by_tid.back()) ? -1 : cb->commit_tid;
        slot->second += static_cast<uint64_t>(game);
    }
    auto* low = &g.top[0];
    for (auto& t : g.top) {
        if (t.gap < low->gap) low = &t;
    }
    if (static_cast<uint64_t>(gap) > low->gap) {
        *low = GapStats::Top{static_cast<uint64_t>(gap), static_cast<uint64_t>(not_created),
                             static_cast<uint64_t>(game - not_created), static_cast<uint64_t>(pace_sum),
                             static_cast<uint64_t>(fg_plan + lock + submit),
                             static_cast<uint64_t>(std::max<int64_t>(0, call - (cb->created_ns ? cb->created_ns : call))),
                             index, cb->commit_tid, between};
    }
}

void log_gaps(double secs, uint64_t frames) {
    GapStats g;
    {
        std::lock_guard lk(g_gap_mtx);
        g = g_gap;
        g_gap = GapStats{};
    }
    const double f = static_cast<double>(std::max<uint64_t>(1, frames));
    auto pf = [&](uint64_t ns) { return static_cast<double>(ns) * 1e-6 / f; };
    auto ms = [](uint64_t ns) { return static_cast<double>(ns) * 1e-6; };
    std::sort(g.by_tid.begin(), g.by_tid.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
    std::string by;
    char b[320];
    for (size_t i = 0; i < g.by_tid.size() && i < 6 && g.by_tid[i].second; ++i) {
        std::snprintf(b, sizeof(b), " %s %.1f", g.by_tid[i].first > 0 ? thread_name(g.by_tid[i].first).c_str() : "other",
                      pf(g.by_tid[i].second));
        by += b;
    }
    CYP_LOGI(kTag,
             "GPU gaps %.1fs (M3): the GPU had nothing queued %.1f ms/frame (%.0f%% of the time) in %.1f gaps/frame, "
             "%.2f/frame over 1 ms | where: between frames %.1f, inside a frame %.1f | the next command buffer was: not "
             "created yet %.1f, being encoded %.1f, in our commit %.1f (frame-generation plan %.1f, recording lock "
             "%.1f, submit %.1f) ms/frame | the game's part (not created + encoding) overlapped our own pacing: waiting "
             "for the frame before %.1f, low-latency delay %.1f, fps limit %.1f, swapchain acquire %.1f ms/frame | "
             "recording-lock waits of all threads during the game's part %.1f ms/frame | game's part by committing "
             "thread (ms/frame):%s",
             secs, pf(g.gap_ns), 100.0 * static_cast<double>(g.gap_ns) / (secs * 1e9),
             static_cast<double>(g.gaps) / f, static_cast<double>(g.gaps_1ms) / f, pf(g.between_ns), pf(g.inside_ns),
             pf(g.not_created_ns), pf(g.encoding_ns), pf(g.fg_plan_ns + g.commit_lock_ns + g.submit_ns),
             pf(g.fg_plan_ns), pf(g.commit_lock_ns), pf(g.submit_ns), pf(g.pace_ns[kPaceInFlight]),
             pf(g.pace_ns[kPaceLowLatency]), pf(g.pace_ns[kPaceFpsLimit]), pf(g.pace_ns[kPaceAcquire]),
             pf(g.lock_waits_ns), by.c_str());
    std::sort(g.top.begin(), g.top.end(), [](const auto& x, const auto& y) { return x.gap > y.gap; });
    std::string top;
    for (const auto& t : g.top) {
        if (!t.gap) break;
        std::snprintf(b, sizeof(b),
                      " %.1f ms %s (command buffer #%u of its frame): not created %.1f, encoding %.1f (created %.1f ms "
                      "before its commit), overlapping our pacing %.1f, our commit %.1f, committed by %s;",
                      ms(t.gap), t.between ? "between frames" : "inside a frame", t.index, ms(t.not_created),
                      ms(t.encoding), ms(t.encode_span), ms(t.pace), ms(t.ours), thread_name(t.tid).c_str());
        top += b;
    }
    if (!top.empty()) CYP_LOGI(kTag, "GPU gaps %.1fs (M3), longest:%s", secs, top.c_str());
}

// ---- M4: heaps ----
struct HeapRec {
    uint64_t size = 0, live = 0, alias = 0;
    uint32_t n = 0;
};
struct HeapRes {
    const void* heap = nullptr;
    uint64_t bytes = 0;
    bool alias = false;
};
struct HeapTotals {
    uint64_t live = 0, alias = 0, alias_n = 0, peak = 0, created = 0, released = 0, alias_calls = 0,
             alias_calls_other = 0, heaps_created = 0;
};
std::mutex g_heap_mtx;
std::unordered_map<const void*, HeapRec> g_heaps CYP_GUARDED_BY(g_heap_mtx);
std::unordered_map<const void*, HeapRes> g_heap_res CYP_GUARDED_BY(g_heap_mtx);
HeapTotals g_heap_tot CYP_GUARDED_BY(g_heap_mtx);
std::atomic<bool> g_heap_any{false};  // a resource from a heap exists: the resource destructors look it up
std::atomic<uint64_t> g_maxavail_calls{0}, g_maxavail_short{0}, g_maxavail_zero{0}, g_maxavail_short_max{0},
    g_used_calls{0};

void heap_created(const void* h, uint64_t size) {
    std::lock_guard lk(g_heap_mtx);
    g_heaps[h] = HeapRec{size, 0, 0, 0};  // a heap at the address of a released one starts empty
    ++g_heap_tot.heaps_created;
}

// The game released the heap (its resources may live on; heapmem keeps their memory until they go).
void heap_gone(const void* h) {
    std::lock_guard lk(g_heap_mtx);
    g_heaps.erase(h);
}

void drop_res_locked(std::unordered_map<const void*, HeapRes>::iterator it) CYP_REQUIRES(g_heap_mtx) {
    auto h = g_heaps.find(it->second.heap);
    const uint64_t bytes = it->second.bytes;
    if (h != g_heaps.end()) {
        h->second.live -= std::min(h->second.live, bytes);
        if (h->second.n) --h->second.n;
        if (it->second.alias) h->second.alias -= std::min(h->second.alias, bytes);
    }
    g_heap_tot.live -= std::min(g_heap_tot.live, bytes);
    if (it->second.alias) {
        g_heap_tot.alias -= std::min(g_heap_tot.alias, bytes);
        if (g_heap_tot.alias_n) --g_heap_tot.alias_n;
    }
    ++g_heap_tot.released;
    g_heap_res.erase(it);
}

void heap_resource(const void* h, const void* res, uint64_t bytes) {
    if (!h || !res) return;
    std::lock_guard lk(g_heap_mtx);
    if (auto old = g_heap_res.find(res); old != g_heap_res.end()) drop_res_locked(old);  // address reused
    g_heap_res[res] = HeapRes{h, bytes, false};
    HeapRec& r = g_heaps[h];
    r.live += bytes;
    ++r.n;
    g_heap_tot.live += bytes;
    g_heap_tot.peak = std::max(g_heap_tot.peak, g_heap_tot.live);
    ++g_heap_tot.created;
    g_heap_any.store(true, std::memory_order_relaxed);
}

// From the MTLBuffer / MTLTexture destructors.
void resource_gone(const void* res) {
    if (!g_heap_any.load(std::memory_order_relaxed)) return;
    std::lock_guard lk(g_heap_mtx);
    if (auto it = g_heap_res.find(res); it != g_heap_res.end()) drop_res_locked(it);
}

void make_aliasable(const void* res) {
    std::lock_guard lk(g_heap_mtx);
    ++g_heap_tot.alias_calls;
    auto it = g_heap_res.find(res);
    if (it == g_heap_res.end()) {
        ++g_heap_tot.alias_calls_other;
        return;
    }
    if (it->second.alias) return;
    it->second.alias = true;
    if (auto h = g_heaps.find(it->second.heap); h != g_heaps.end()) h->second.alias += it->second.bytes;
    g_heap_tot.alias += it->second.bytes;
    ++g_heap_tot.alias_n;
}

// -[MTLHeap maxAvailableSizeWithAlignment:] answered `answered`: compare with the free space a Metal heap of this size
// would have with what the game keeps alive in it now.
void note_max_available(const void* h, uint64_t size, uint64_t answered) {
    g_maxavail_calls.fetch_add(1, std::memory_order_relaxed);
    if (answered == 0) g_maxavail_zero.fetch_add(1, std::memory_order_relaxed);
    uint64_t live = 0;
    {
        std::lock_guard lk(g_heap_mtx);
        if (auto it = g_heaps.find(h); it != g_heaps.end()) live = it->second.live;
    }
    const uint64_t real = size > live ? size - live : 0;
    if (real > answered + (1u << 20)) {
        g_maxavail_short.fetch_add(1, std::memory_order_relaxed);
        uint64_t mx = g_maxavail_short_max.load(std::memory_order_relaxed);
        const uint64_t d = real - answered;
        while (d > mx && !g_maxavail_short_max.compare_exchange_weak(mx, d, std::memory_order_relaxed)) {
        }
    }
}

void log_heaps(double secs) {
    HeapTotals t;
    size_t heaps = 0;
    uint64_t declared = 0, res_live = 0;
    {
        std::lock_guard lk(g_heap_mtx);
        t = g_heap_tot;
        heaps = g_heaps.size();
        for (const auto& [h, r] : g_heaps) declared += r.size;
        res_live = g_heap_res.size();
    }
    if (heaps == 0 && t.alias_calls == 0) return;
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    static uint64_t s_calls = 0, s_short = 0, s_zero = 0, s_used = 0;
    const uint64_t calls = g_maxavail_calls.load(std::memory_order_relaxed);
    const uint64_t sh = g_maxavail_short.load(std::memory_order_relaxed);
    const uint64_t zero = g_maxavail_zero.load(std::memory_order_relaxed);
    const uint64_t used = g_used_calls.load(std::memory_order_relaxed);
    CYP_LOGI(kTag,
             "Heaps %.1fs (M4): %zu heaps alive (%llu created over the run), %.0f MiB declared | from heaps now: %llu resources, "
             "%.1f MiB (peak %.1f MiB); made aliasable while still alive: %.1f MiB in %llu resources | run: %llu "
             "resources from heaps, %llu released, makeAliasable %llu calls (%llu on resources not from a heap) | "
             "usedSize asked %llu x; maxAvailableSizeWithAlignment: asked %llu x, answered below the free space a Metal "
             "heap would have %llu x (by up to %.1f MiB over the run), answered 0 %llu x",
             secs, heaps, static_cast<unsigned long long>(t.heaps_created), mib(declared),
             static_cast<unsigned long long>(res_live), mib(t.live), mib(t.peak), mib(t.alias),
             static_cast<unsigned long long>(t.alias_n), static_cast<unsigned long long>(t.created),
             static_cast<unsigned long long>(t.released), static_cast<unsigned long long>(t.alias_calls),
             static_cast<unsigned long long>(t.alias_calls_other), static_cast<unsigned long long>(used - s_used),
             static_cast<unsigned long long>(calls - s_calls), static_cast<unsigned long long>(sh - s_short),
             mib(g_maxavail_short_max.load(std::memory_order_relaxed)), static_cast<unsigned long long>(zero - s_zero));
    s_calls = calls;
    s_short = sh;
    s_zero = zero;
    s_used = used;
}

// ---- M2: thread scheduling ----
// CPU clusters by cpuinfo_max_freq (or cpu_capacity when the clock files are closed), slowest first. Built once by
// the first log window, read-only afterwards.
struct Cluster {
    std::vector<int> cpus;
    uint64_t key = 0;  // max kHz, or capacity
};
std::vector<Cluster> g_clusters;
std::vector<int> g_cpu_cluster;  // cpu -> cluster index
bool g_clusters_by_khz = false;

void build_topology() {
    std::vector<std::pair<int, uint64_t>> cpus;
    char path[128];
    bool khz = true;
    for (int c = 0; c < 32; ++c) {
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d", c);
        if (access(path, F_OK) != 0) break;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/cpuinfo_max_freq", c);
        cpus.emplace_back(c, read_u64_file(path));
    }
    if (std::all_of(cpus.begin(), cpus.end(), [](const auto& p) { return p.second == 0; })) {
        khz = false;
        for (auto& [c, k] : cpus) {
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpu_capacity", c);
            k = read_u64_file(path);
        }
    }
    g_clusters_by_khz = khz;
    g_cpu_cluster.assign(cpus.size(), 0);
    std::vector<uint64_t> keys;
    for (const auto& p : cpus) keys.push_back(p.second);
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    g_clusters.assign(keys.size(), Cluster{});
    for (size_t i = 0; i < keys.size(); ++i) g_clusters[i].key = keys[i];
    for (const auto& [c, k] : cpus) {
        const size_t i = static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), k) - keys.begin());
        g_clusters[i].cpus.push_back(c);
        g_cpu_cluster[static_cast<size_t>(c)] = static_cast<int>(i);
    }
}

std::string cluster_label(size_t i) {
    const auto& c = g_clusters[i];
    if (c.cpus.empty()) return "?";
    std::string s = std::to_string(c.cpus.front());
    if (c.cpus.size() > 1) s += "-" + std::to_string(c.cpus.back());
    char b[32];
    if (g_clusters_by_khz) {
        std::snprintf(b, sizeof(b), " (max %.2f GHz)", static_cast<double>(c.key) * 1e-6);
    } else {
        std::snprintf(b, sizeof(b), " (capacity %llu)", static_cast<unsigned long long>(c.key));
    }
    return s + b;
}

constexpr int kMaxClusters = 8;
struct SmpAcc {
    uint32_t samples = 0, runnable = 0;
    uint32_t by_cluster[kMaxClusters] = {};
    uint64_t khz_sum = 0;  // clock of the thread's cluster, summed over its runnable samples (0 when unreadable)
};
std::mutex g_smp_mtx;
std::vector<int> g_smp_tids CYP_GUARDED_BY(g_smp_mtx);
std::unordered_map<int, SmpAcc> g_smp_acc CYP_GUARDED_BY(g_smp_mtx);
std::array<uint64_t, kMaxClusters> g_cl_khz_sum CYP_GUARDED_BY(g_smp_mtx) = {};
uint32_t g_cl_samples CYP_GUARDED_BY(g_smp_mtx) = 0;

// /proc/self/task/<tid>/stat: state and the CPU it last ran on.
bool read_task_state(int tid, char& state, int& cpu) {
    char path[64], b[1024];
    std::snprintf(path, sizeof(path), "/proc/self/task/%d/stat", tid);
    if (!read_small(path, b, sizeof(b))) return false;
    const char* rp = std::strrchr(b, ')');
    if (!rp || !rp[1] || !rp[2]) return false;
    state = rp[2];
    // Fields after ")": state is the 1st, processor the 37th.
    const char* p = rp + 2;
    for (int i = 0; i < 36 && p; ++i) {
        p = std::strchr(p, ' ');
        if (p) ++p;
    }
    cpu = p ? std::atoi(p) : -1;
    return true;
}

void sampler_main() {
    pthread_setname_np(pthread_self(), "cyp-sched-smp");
    const size_t ncl = std::min<size_t>(g_clusters.size(), kMaxClusters);
    std::vector<int> tids;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        {
            std::lock_guard lk(g_smp_mtx);
            tids = g_smp_tids;
        }
        std::array<uint64_t, kMaxClusters> khz{};
        char path[128];
        for (size_t i = 0; i < ncl && g_clusters_by_khz; ++i) {
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%d/cpufreq/scaling_cur_freq",
                          g_clusters[i].cpus.front());
            khz[i] = read_u64_file(path);
        }
        struct S {
            int tid;
            char st;
            int cpu;
        };
        std::vector<S> ss;
        ss.reserve(tids.size());
        for (int tid : tids) {
            S s{tid, 0, -1};
            if (read_task_state(tid, s.st, s.cpu)) ss.push_back(s);
        }
        std::lock_guard lk(g_smp_mtx);
        for (size_t i = 0; i < ncl; ++i) g_cl_khz_sum[i] += khz[i];
        ++g_cl_samples;
        for (const S& s : ss) {
            SmpAcc& a = g_smp_acc[s.tid];
            ++a.samples;
            if (s.st != 'R') continue;
            ++a.runnable;
            if (s.cpu >= 0 && static_cast<size_t>(s.cpu) < g_cpu_cluster.size()) {
                const size_t cl = static_cast<size_t>(g_cpu_cluster[static_cast<size_t>(s.cpu)]);
                if (cl < ncl) {
                    ++a.by_cluster[cl];
                    a.khz_sum += khz[cl];
                }
            }
        }
    }
}

struct TaskCounters {
    std::string name;
    uint64_t ut = 0, st = 0, run = 0, wait = 0, vol = 0, invol = 0;
};
bool read_task_counters(int tid, TaskCounters& c) {
    char path[64], b[4096];
    std::snprintf(path, sizeof(path), "/proc/self/task/%d/stat", tid);
    if (!read_small(path, b, sizeof(b))) return false;
    const char* lp = std::strchr(b, '(');
    const char* rp = std::strrchr(b, ')');
    if (!lp || !rp || rp < lp) return false;
    c.name.assign(lp + 1, rp);
    unsigned long long ut = 0, st = 0;
    if (std::sscanf(rp + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &ut, &st) != 2) return false;
    c.ut = ut;
    c.st = st;
    std::snprintf(path, sizeof(path), "/proc/self/task/%d/schedstat", tid);
    if (read_small(path, b, sizeof(b))) {
        unsigned long long run = 0, wait = 0;
        if (std::sscanf(b, "%llu %llu", &run, &wait) == 2) {
            c.run = run;
            c.wait = wait;
        }
    }
    std::snprintf(path, sizeof(path), "/proc/self/task/%d/status", tid);
    if (read_small(path, b, sizeof(b))) {
        if (const char* v = std::strstr(b, "\nvoluntary_ctxt_switches:")) c.vol = std::strtoull(v + 25, nullptr, 10);
        if (const char* v = std::strstr(b, "\nnonvoluntary_ctxt_switches:")) c.invol = std::strtoull(v + 28, nullptr, 10);
    }
    return true;
}

void log_sched(double secs) {
    static bool s_started = false;
    if (!s_started) {
        s_started = true;
        build_topology();
        std::string topo;
        for (size_t i = 0; i < g_clusters.size(); ++i) topo += (i ? ", " : " ") + cluster_label(i);
        CYP_LOGI(kTag, "Thread scheduling (M2): CPU clusters:%s; the busiest threads are sampled 20 times a second "
                 "(thread cyp-sched-smp)", topo.c_str());
        if (!g_clusters.empty()) std::thread(sampler_main).detach();
    }
    static std::unordered_map<int, TaskCounters> s_prev;
    std::unordered_map<int, TaskCounters> cur;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        const int tid = std::atoi(de.path().filename().c_str());
        TaskCounters c;
        if (tid > 0 && read_task_counters(tid, c)) cur.emplace(tid, std::move(c));
    }
    struct Delta {
        int tid = 0;
        std::string name;
        uint64_t ut = 0, st = 0, run = 0, wait = 0, vol = 0, invol = 0;
    };
    std::vector<Delta> ds;
    for (const auto& [tid, c] : cur) {
        auto p = s_prev.find(tid);
        if (p == s_prev.end()) continue;  // new this window
        auto d = [](uint64_t a, uint64_t b) { return a > b ? a - b : 0; };
        ds.push_back({tid, c.name, d(c.ut, p->second.ut), d(c.st, p->second.st), d(c.run, p->second.run),
                      d(c.wait, p->second.wait), d(c.vol, p->second.vol), d(c.invol, p->second.invol)});
    }
    s_prev.swap(cur);
    if (ds.empty()) return;
    std::sort(ds.begin(), ds.end(), [](const Delta& a, const Delta& b) { return a.run > b.run; });
    std::unordered_map<int, SmpAcc> acc;
    std::array<uint64_t, kMaxClusters> cl_khz{};
    uint32_t cl_n = 0;
    {
        std::lock_guard lk(g_smp_mtx);
        acc.swap(g_smp_acc);
        cl_khz = g_cl_khz_sum;
        cl_n = g_cl_samples;
        g_cl_khz_sum = {};
        g_cl_samples = 0;
    }
    const size_t ncl = std::min<size_t>(g_clusters.size(), kMaxClusters);
    static const long hz = sysconf(_SC_CLK_TCK) > 0 ? sysconf(_SC_CLK_TCK) : 100;
    auto describe = [&](const char* label, const std::vector<const Delta*>& g) {
        if (g.empty()) return std::string();
        Delta s;
        SmpAcc a;
        for (const Delta* d : g) {
            s.ut += d->ut;
            s.st += d->st;
            s.run += d->run;
            s.wait += d->wait;
            s.vol += d->vol;
            s.invol += d->invol;
            if (auto it = acc.find(d->tid); it != acc.end()) {
                a.samples += it->second.samples;
                a.runnable += it->second.runnable;
                a.khz_sum += it->second.khz_sum;
                for (size_t i = 0; i < ncl; ++i) a.by_cluster[i] += it->second.by_cluster[i];
            }
        }
        const double n = static_cast<double>(g.size());
        const double tick_pct = 100.0 / (static_cast<double>(hz) * secs);
        char b[512];
        int o = std::snprintf(b, sizeof(b),
                              "%s: running %.0f%% of a core (user %.0f, kernel %.0f), waiting for a core %.1f ms/s, "
                              "sleeps %.0f/s, preemptions %.0f/s",
                              label, static_cast<double>(s.run) / (secs * 1e7) / n,
                              static_cast<double>(s.ut) * tick_pct / n, static_cast<double>(s.st) * tick_pct / n,
                              static_cast<double>(s.wait) * 1e-6 / secs / n, static_cast<double>(s.vol) / secs / n,
                              static_cast<double>(s.invol) / secs / n);
        if (a.samples && o > 0 && o < static_cast<int>(sizeof(b))) {
            o += std::snprintf(b + o, sizeof(b) - static_cast<size_t>(o), "; runnable in %.0f%% of samples, on cores",
                               100.0 * a.runnable / a.samples);
            for (size_t i = 0; i < ncl && o > 0 && o < static_cast<int>(sizeof(b)); ++i) {
                o += std::snprintf(b + o, sizeof(b) - static_cast<size_t>(o), " %s %.0f%%",
                                   cluster_label(i).substr(0, cluster_label(i).find(' ')).c_str(),
                                   a.runnable ? 100.0 * a.by_cluster[i] / a.runnable : 0.0);
            }
            if (a.khz_sum && a.runnable && o > 0 && o < static_cast<int>(sizeof(b))) {
                std::snprintf(b + o, sizeof(b) - static_cast<size_t>(o), " at avg %.2f GHz",
                              static_cast<double>(a.khz_sum) * 1e-6 / a.runnable);
            }
        }
        return std::string(b);
    };
    std::vector<const Delta*> workers;
    std::vector<const Delta*> others;
    for (const Delta& d : ds) {
        if (d.name.rfind("redDispatcher", 0) == 0) {
            workers.push_back(&d);
        } else if (others.size() < 5 && d.run > 0) {
            others.push_back(&d);
        }
    }
    std::string clk;
    for (size_t i = 0; i < ncl && cl_n; ++i) {
        char b[96];
        std::snprintf(b, sizeof(b), " %s %.2f GHz", cluster_label(i).substr(0, cluster_label(i).find(' ')).c_str(),
                      static_cast<double>(cl_khz[i]) * 1e-6 / cl_n);
        clk += b;
    }
    char wl[48];
    std::snprintf(wl, sizeof(wl), "redDispatcher x%zu (each)", workers.size());
    CYP_LOGI(kTag, "Thread scheduling %.1fs (M2): %s | cluster clocks avg:%s", secs, describe(wl, workers).c_str(),
             clk.empty() ? " n/a" : clk.c_str());
    std::string line;
    for (const Delta* d : others) {
        char lb[64];
        std::snprintf(lb, sizeof(lb), "%s(%d)", d->name.c_str(), d->tid);
        const std::string one = describe(lb, {d});
        if (!line.empty() && line.size() + one.size() > 1500) {  // the logger formats up to 2 KiB a line
            CYP_LOGI(kTag, "Thread scheduling %.1fs (M2), other busy threads%s", secs, line.c_str());
            line.clear();
        }
        line += " | " + one;
    }
    if (!line.empty()) CYP_LOGI(kTag, "Thread scheduling %.1fs (M2), other busy threads%s", secs, line.c_str());
    // Next window samples the workers and these threads.
    std::lock_guard lk(g_smp_mtx);
    g_smp_tids.clear();
    for (const Delta* d : workers) g_smp_tids.push_back(d->tid);
    for (const Delta* d : others) g_smp_tids.push_back(d->tid);
}

void log_window(double secs, uint64_t frames) {
    log_sched(secs);
    log_gaps(secs, frames);
    log_heaps(secs);
}

}  // namespace stage0

// Guards g_cmd_handles against shared-mode (recording) threads; exclusive holders of g_vk_cmd_mtx need not take it.
std::mutex g_cmd_handles_mtx;
extern std::atomic<uint64_t> g_stat_cmd_pools_created;  // command pools of recording targets (defined with them)

// Recording into one target (see RecordingLock): g_vk_cmd_mtx shared, then the target's own lock. Functions named
// *_locked that only touch `rec`, its encoder and read-only globals may run under it.
// DIAGNOSTIC (marker cyport_sync_test, docs/optimization-audit-4.md P6, idle black silhouettes): the 0.1.186
// frame probe showed that a frame with a full barrier around every sampled image renders clean while the frames
// around it show the silhouettes, and a single CPU core makes them rarer. Both experiments are off by default:
//  - "barriers": a full barrier (all commands, all memory) before and after every render pass, before every dispatch
//    and before every blit copy. If the silhouettes go, a GPU hazard between passes is missing a barrier.
//  - "serial": all recording into command buffers (everything under RecGuard) is serialized by one global lock
//    instead of running per command buffer in parallel. If the silhouettes go, shared runtime state is raced.
// 0.1.191 run (log 231431, Turnip): "barriers" cured them (4 min idle clean, no fps loss). From 0.1.194 the words
// pick the sites one by one: "rpbegin", "rpend", "dispatch", "blit" ("barriers" = all four), and "depgap" adds at
// every render pass start only what its external dependency (deps[0] in the render pass cache) lacks: writes of the
// vertex shader as a source, and indirect arguments / vertex and index buffers as destinations.
namespace sync_test {
enum Site : uint32_t { kRpBegin = 1, kRpEnd = 2, kDispatch = 4, kBlit = 8, kAllSites = 15, kDepGap = 16 };
std::atomic<uint32_t> g_sites{0};
std::atomic<bool> g_serial{false};
std::recursive_mutex g_serial_mtx;  // taken before g_vk_cmd_mtx, never after it
std::atomic<uint64_t> g_full_barriers{0};

void full_barrier(VkCommandBuffer cmd, Site site) {
    const uint32_t sites = g_sites.load(std::memory_order_relaxed);
    if (cmd == VK_NULL_HANDLE) return;
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    if ((sites & site) != 0) {
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        g_full_barriers.fetch_add(1, std::memory_order_relaxed);
    } else if (site == kRpBegin && (sites & kDepGap) != 0) {
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                           VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                             0, 1, &mb, 0, nullptr, 0, nullptr);
        g_full_barriers.fetch_add(1, std::memory_order_relaxed);
    }
}

std::string sites_text(uint32_t sites) {
    std::string s;
    const char* names[] = {"render pass start", "render pass end", "dispatch", "blit copy", "deps[0] gap at pass start"};
    for (uint32_t i = 0; i < 5; ++i) {
        if ((sites & (1u << i)) == 0) continue;
        if (!s.empty()) s += ", ";
        s += names[i];
    }
    return s;
}
}  // namespace sync_test

class RecGuard {
public:
    explicit RecGuard(CypMTLCommandBuffer* rec)
        : rec_(rec), serial_(sync_test::g_serial.load(std::memory_order_relaxed)) {
        if (serial_) sync_test::g_serial_mtx.lock();
        g_vk_cmd_mtx.lock_shared();
        rec_->rec_mtx.lock();
    }
    ~RecGuard() {
        rec_->rec_mtx.unlock();
        g_vk_cmd_mtx.unlock_shared();
        if (serial_) sync_test::g_serial_mtx.unlock();
    }
    RecGuard(const RecGuard&) = delete;
    RecGuard& operator=(const RecGuard&) = delete;

private:
    CypMTLCommandBuffer* rec_;
    bool serial_;
};
// Tracked layout (vk_img.current_layout) of an image that recording threads share. Several threads in recording mode
// (RecGuard) read and write it at once: render pass begin (in recording mode since 2026-11-28,
// docs/optimization-audit-7.md, 3.1) and the MetalFX / frame generation passes. These accesses are atomic; relaxed is
// enough, since the value orders no other memory and the GPU's order comes from submission. Code under the exclusive
// lock may keep plain access. NDK r26's libc++ has no std::atomic_ref; the clang builtins do the same.
inline VkImageLayout layout_now(const vk::VkAllocatedImage& img) {
    return __atomic_load_n(&img.current_layout, __ATOMIC_RELAXED);
}
inline void set_layout(vk::VkAllocatedImage& img, VkImageLayout l) {
    __atomic_store_n(&img.current_layout, l, __ATOMIC_RELAXED);
}
// Init batch (defined next to the command-buffer lifecycle code); callers hold g_vk_cmd_mtx.
VkCommandBuffer init_cmd_locked();
void flush_init_locked();
void init_image_create_locked(VkImage img, VkImageAspectFlags aspect, uint32_t mips, uint32_t layers, VkImageLayout home);
extern std::vector<vk::VkAllocatedBuffer> g_init_staging;
// GPU completion tracking (defined with the completion thread).
extern std::atomic<uint64_t> g_completed_seq;
extern std::atomic<uint64_t> g_present_count;
std::atomic<uint64_t> g_last_submitted_seq{0};
extern std::atomic<uint64_t> g_stat_init_batches;
extern std::atomic<uint64_t> g_stat_init_ops;
extern std::atomic<uint64_t> g_stat_staging_new, g_stat_staging_reuse;
std::atomic<uint64_t> g_stat_new_buffers{0}, g_stat_new_buffer_bytes{0};
// newBuffer* by MTLResourceOptions: [storage mode Shared/Managed/Private/Memoryless][CPU cache Default/WriteCombined].
// Evidence for the memory type choice (every MTLBuffer is HOST_VISIBLE|HOST_COHERENT, uncached on Turnip).
std::atomic<uint64_t> g_stat_buf_opt_n[4][2]{}, g_stat_buf_opt_bytes[4][2]{};
std::atomic<uint64_t> g_stat_buf_gpu_zeroed{0};  // Private buffers zeroed by vkCmdFillBuffer instead of memset
// Where the "image layout" barriers of the Barriers log line come from (audit 3, D1): layout transitions recorded by
// buffer->texture uploads, texture->buffer readbacks, texture->texture copies and mipmap generation, and how many
// uploads targeted the same image as the previous upload of their command buffer (those could share one transition
// pair instead of two each).
enum LayoutSite : size_t { kLaySiteUpload, kLaySiteReadback, kLaySiteTexCopy, kLaySiteMipmap, kLaySiteCount };
std::atomic<uint64_t> g_stat_layout_site[kLaySiteCount]{};
std::atomic<uint64_t> g_stat_uploads{0}, g_stat_uploads_same_image{0};
// Texture -> texture copies by kind, for the 10 s "Texture copies" line. Until 0.1.184 copyFromTexture:toTexture:
// copied level 0 to level 0 even when the textures differ in size (Metal pairs the levels of equal size: a texture
// grown by one level gets the old levels at level 1 and up), copied a single scaled level in that case, and every
// blit copy / buffer upload ignored the first mip and slice of a texture view.
enum TexCopyStat : size_t {
    kTcRegion,        // copyFromTexture:...sourceOrigin:sourceSize:...destinationOrigin:
    kTcSurfaces,      // copyFromTexture:...sliceCount:levelCount:
    kTcWhole,         // copyFromTexture:toTexture:
    kTcShifted,       // whole copies whose levels pair with an offset (source level n -> destination level n + k)
    kTcLevels,        // mip levels copied
    kTcViews,         // copies from or to a view that starts past mip 0 / slice 0 of its image
    kTcSizeMismatch,  // source and destination level of different size (invalid in Metal): the overlap is copied
    kTcBlit,          // format conversion or swapchain scaling by vkCmdBlitImage
    kTcSkipped,       // nothing copied (no level of equal size, outside the textures, formats neither copy nor blit)
    kTcUploadViews,   // buffer -> texture uploads into a view that starts past mip 0 / slice 0
    kTcCount
};
std::atomic<uint64_t> g_stat_tex_copy[kTcCount]{};
// cb_commit_locked waiting for the queue mutex while it holds the recording lock exclusively (audit 3, B1): the
// present holds that mutex for as long as vkQueuePresentKHR waits for the GPU. Waits above 50 us are counted.
std::atomic<uint64_t> g_stat_qlock_waits{0}, g_stat_qlock_wait_ns{0}, g_stat_qlock_wait_max_ns{0};
std::atomic<uint64_t> g_stat_rp_created{0}, g_stat_fb_created{0}, g_stat_rp_cache_hits{0};  // mirror of the newest submit_seq (set in cb_commit)
// Render pass statistics (cb_render_encoder_impl): passes begun, attachments, attachments loaded / cleared /
// stored, and passes that directly follow a pass of the same command buffer on the same attachments (no other
// encoder in between) - with no CLEAR such a pair could continue one VkRenderPass instead of a GMEM store+load.
std::atomic<uint64_t> g_stat_rp_begun{0}, g_stat_rp_atts{0}, g_stat_rp_att_load{0}, g_stat_rp_att_clear{0},
    g_stat_rp_att_store{0}, g_stat_rp_b2b_same{0}, g_stat_rp_b2b_mergeable{0};

// "Has the GPU finished everything that could still reference X?" for objects the CPU stops using
// at an arbitrary moment (released MTLBuffers/MTLTextures, args-ring chunks). Command buffers being
// recorded at that moment are committed later, so the ticket first waits 3 presents (or 256 submissions
// when nothing is presented, e.g. loading screens), then for completion of everything submitted by then.
struct RetireTicket {
    uint64_t present = 0;
    uint64_t submits = 0;
    uint64_t seq_target = 0;
};
RetireTicket make_retire_ticket() {
    return {g_present_count.load(std::memory_order_relaxed), g_last_submitted_seq.load(std::memory_order_relaxed), 0};
}
bool retire_ticket_ready(RetireTicket& t) {
    if (t.seq_target == 0) {
        const uint64_t subs = g_last_submitted_seq.load(std::memory_order_relaxed);
        if (g_present_count.load(std::memory_order_relaxed) < t.present + 3 && subs < t.submits + 256) return false;
        t.seq_target = std::max<uint64_t>(subs, 1);
    }
    return g_completed_seq.load(std::memory_order_acquire) >= t.seq_target;
}
std::mutex g_bindless_mtx;
std::atomic<uint64_t> g_present_count{0};
std::atomic<int64_t> g_last_present_ns{0};       // steady_clock ns of the last present (stall sampler)
std::atomic<int32_t> g_pipeline_compile_depth{0};  // threads currently inside vkCreate*Pipelines

// Pipelines being compiled right now, one slot per thread inside vkCreate*Pipelines. Read by the crash
// handler (report_pipelines_in_flight) when the driver's compiler faults: names the shaders and dumps
// their SPIR-V. Filled before the call and released after it; the SPIR-V pointers stay valid meanwhile
// because the MTLFunctions are held by the PSO being built.
struct InflightPipeline {
    std::atomic<int32_t> tid{0};
    char desc[448];
    const uint32_t* spv[2];
    size_t spv_words[2];
    const uint8_t* air[2];  // the AIR bitcode it was translated from (offline repro: air_corpus)
    size_t air_bytes[2];
    char spv_tag[2][32];
    // Where the SPIR-V / AIR can be read when the function no longer holds them in memory (drop_fn_sources).
    char spv_file[2][224];
    char air_file[2][224];
};
InflightPipeline g_inflight[8];
CypMTLFunction* valid_fn(CypMTLFunction* f);
extern MetalDebugOptions g_debug_opts;

InflightPipeline* inflight_begin() {
    const int32_t tid = static_cast<int32_t>(gettid());
    for (auto& s : g_inflight) {
        int32_t expected = 0;
        if (s.tid.compare_exchange_strong(expected, tid, std::memory_order_acq_rel)) return &s;
    }
    return nullptr;  // more than 8 concurrent compiles: not tracked
}
void inflight_set_stage(InflightPipeline* s, int i, CypMTLFunction* f) {
    if (!s) return;
    f = valid_fn(f);
    s->spv[i] = (f && !f->spirv.empty()) ? f->spirv.data() : nullptr;
    s->spv_words[i] = f ? f->spirv.size() : 0;
    s->air[i] = (f && !f->meta.bitcode.empty()) ? f->meta.bitcode.data() : nullptr;
    s->air_bytes[i] = f ? f->meta.bitcode.size() : 0;
    s->spv_file[i][0] = '\0';
    s->air_file[i][0] = '\0';
    if (f) {
        std::snprintf(s->spv_tag[i], sizeof(s->spv_tag[i]), "%s_%s", shader_stage_tag(f->meta.stage),
                      shader_hash_hex(f->meta, 6).c_str());
        if (!s->spv[i]) std::snprintf(s->spv_file[i], sizeof(s->spv_file[i]), "%s", f->spv_cache_path.c_str());
        if (!s->air[i] && f->lib_key) {
            std::snprintf(s->air_file[i], sizeof(s->air_file[i]), "%s/fn_%016llx.bin",
                          g_debug_opts.pso_library_dir.c_str(), static_cast<unsigned long long>(f->lib_key));
        }
    } else {
        s->spv_tag[i][0] = '\0';
    }
}
void inflight_end(InflightPipeline* s) {
    if (!s) return;
    std::atomic_signal_fence(std::memory_order_seq_cst);
    s->tid.store(0, std::memory_order_release);
}
std::atomic<uint64_t> g_total_draw_count{0};
std::atomic<uint64_t> g_swap_draw_count{0};
std::atomic<uint64_t> g_swap_pass_count{0};       // render passes into a drawable (flash_probe frame context)
std::atomic<uint64_t> g_total_dispatch_count{0};  // compute dispatches recorded (flash_probe frame context)
std::atomic<uint32_t> g_fps_x10{0};
std::atomic<uint32_t> g_draws_per_sec{0};
std::atomic<uint64_t> g_draw_log_count{0};
std::atomic<uint64_t> g_swap_rp_log_count{0};
std::atomic<uint64_t> g_swap_draw_log_count{0};
std::atomic<uint64_t> g_copy_tex_log_count{0};
std::atomic<uint64_t> g_upload_log_count{0};
std::atomic<uint64_t> g_rp_log_count{0};

MetalDebugOptions g_debug_opts;

// Present-time upscaler settings the in-game settings panel changes while the game runs (set_present_upscaler /
// set_present_sharpness, any thread; read at every present). The mode is seeded from
// MetalDebugOptions::output_upscaler.
std::atomic<uint32_t> g_present_mode{0};        // 0 = bilinear blit, 1 = FSR 1, 2 = SGSR 1
std::atomic<float> g_present_sharp_fsr{0.9f};   // 0..1 -> RCAS sharpness 2..0 stops (0.9 = 0.2 stops, the FSR 1 default)
std::atomic<float> g_present_sharp_sgsr{1.0f};  // 0..1 -> SGSR 1 edge sharpness 1..2 (1.0 = 2.0, the reference value)
// Last composited present: sw << 48 | sh << 32 | dw << 16 | dh (0 = no composited present yet, i.e. the game draws
// straight into the swapchain and no upscaler can run).
std::atomic<uint64_t> g_present_src_dst{0};

// Thermal state next to every frame-pacing line, so a slower window can be told apart from a heavier scene:
// Android's thermal status (AThermal, API 30, looked up at run time) and the GPU clock / its current cap from
// kgsl sysfs when the device lets an app read them ("n/a" otherwise).
long long read_sysfs_ll(const char* path) {
    FILE* f = std::fopen(path, "r");
    if (!f) return -1;
    long long v = -1;
    if (std::fscanf(f, "%lld", &v) != 1) v = -1;
    std::fclose(f);
    return v;
}
void log_device_thermal_state() {
    using AcquireFn = void* (*)();
    using StatusFn = int (*)(void*);
    static void* s_mgr = nullptr;
    static StatusFn s_status = nullptr;
    static bool s_init = false;
    if (!s_init) {
        s_init = true;
        if (void* lib = dlopen("libandroid.so", RTLD_NOW)) {
            auto acq = reinterpret_cast<AcquireFn>(dlsym(lib, "AThermal_acquireManager"));
            s_status = reinterpret_cast<StatusFn>(dlsym(lib, "AThermal_getCurrentThermalStatus"));
            if (acq && s_status) s_mgr = acq();
        }
    }
    static const char* const kStatus[] = {"none", "light", "moderate", "severe", "critical", "emergency", "shutdown"};
    const int st = (s_mgr && s_status) ? s_status(s_mgr) : -1;
    auto mhz = [](long long hz) { return hz > 0 ? (hz > 100000 ? hz / 1000000 : hz) : -1; };  // Hz or MHz files
    long long cur = read_sysfs_ll("/sys/class/kgsl/kgsl-3d0/gpuclk");
    if (cur <= 0) cur = read_sysfs_ll("/sys/class/kgsl/kgsl-3d0/devfreq/cur_freq");
    long long cap = read_sysfs_ll("/sys/class/kgsl/kgsl-3d0/devfreq/max_freq");
    if (cap <= 0) cap = read_sysfs_ll("/sys/class/kgsl/kgsl-3d0/max_gpuclk");
    char clk[64] = "n/a", capb[64] = "n/a";
    if (mhz(cur) > 0) std::snprintf(clk, sizeof(clk), "%lld MHz", mhz(cur));
    if (mhz(cap) > 0) std::snprintf(capb, sizeof(capb), "%lld MHz", mhz(cap));
    // Thermal headroom (10 s forecast): 1.0 = the device starts throttling (severe), a forecast, not the status now.
    const float headroom = vk::perf_hint::thermal_headroom();
    char hb[24] = "n/a";
    if (!std::isnan(headroom)) std::snprintf(hb, sizeof(hb), "%.2f", headroom);
    CYP_LOGI(kTag, "Device state: thermal status %s, headroom %s | GPU clock %s (cap %s)",
             st >= 0 && st <= 6 ? kStatus[st] : "n/a", hb, clk, capb);
}

// <shader_cache>/hot_pipelines.txt: the pipeline cache lives in a per-shader-cache-version directory
// (.../shader_cache/vNN/vk_pipeline_cache.bin), but the hot list holds AIR shader hashes, which survive a
// translator change; keeping it next to the cache lost it on every kShaderCacheVersion bump (0.1.69).
std::string hot_file_path() {
    const std::string& p = g_debug_opts.pipeline_cache_path;
    if (p.empty()) return std::string();
    const size_t f = p.find_last_of('/');
    if (f == std::string::npos || f == 0) return p + ".hot";
    const size_t v = p.find_last_of('/', f - 1);
    const std::string dir = (v != std::string::npos && p.compare(v + 1, 1, "v") == 0) ? p.substr(0, v) : p.substr(0, f);
    return dir + "/hot_pipelines.txt";
}
std::string legacy_hot_file_path() {
    return g_debug_opts.pipeline_cache_path.empty() ? std::string() : g_debug_opts.pipeline_cache_path + ".hot";
}
std::mutex g_dump_mtx;
uint32_t g_dump_seq = 0;            // guarded by g_dump_mtx
bool g_dump_dir_ready = false;      // guarded by g_dump_mtx
bool g_dump_dir_failed = false;     // guarded by g_dump_mtx
std::atomic<uint64_t> g_swap_debug_vs_overrides{0};
std::atomic<uint64_t> g_last_logged_shader_total{0};

// 65536 since 0.1.38: the open world keeps > 15000 textures live (8192 overflowed ~100 s into the game: ids past the
// table wrapped onto other slots / texture-buffer entries, then a GPU fault). Must match air_to_spirv.cpp.
constexpr uint32_t kMaxBindlessTextures = 65536;
constexpr uint32_t kMaxBindlessSamplers = 1024;
constexpr VkDeviceSize kArgsRingBytes = 16ULL * 1024 * 1024;

// Null-page guard: translated shaders redirect buffer addresses below kNullGuardLimit (nil Metal buffer
// pointers + offset) into this zero-filled scratch buffer instead of faulting the GPU. Its address is
// passed in push-constant member 3 (air_to_spirv: kNullGuardLimit must match).
constexpr VkDeviceSize kNullBufBytes = 1024 * 1024;
vk::VkAllocatedBuffer g_null_buf{};
uint64_t g_null_bda = 0;

// Texture buffers (MTLTextureTypeTextureBuffer) have no VkImage: translated shaders read/write/atomically
// update the backing MTLBuffer memory through BDA. This table, indexed by bindless texture slot, holds
// {u64 address, u32 element count, u32 meta = bytes_per_element | kind << 8} (air_to_spirv kTexBufKind*).
// Its address is push-constant member 4.
struct TexBufEntry {
    uint64_t addr;
    uint32_t elems;
    uint32_t meta;
};
vk::VkAllocatedBuffer g_tbuf_table{};
uint64_t g_tbuf_table_bda = 0;

// What each bindless texture / sampler slot holds, for 53F4SLOT (cs:53f4e96f7f11 shadow-map fault diagnosis:
// is the shadow map a dispatch references live, released by the game, or a recycled slot?). Guarded by
// g_bindless_mtx; sized on first use.
struct SlotDiag {
    uint32_t vk_fmt = 0, mtl_fmt = 0, tex_type = 0;
    uint32_t w = 0, h = 0, layers = 0, mips = 0;
    uint8_t state = 0;        // 0 never registered, 1 live, 2 released by the game (GPU retire pending), 3 reset
    uint8_t depth_view = 0;   // binding 6 holds this texture's own depth view (else the D32 fallback)
    uint32_t generation = 0;  // registrations of this slot so far (> 1: recycled id)
    uint64_t live_frame = 0, released_frame = 0;
};
std::vector<SlotDiag> g_slot_diag;
struct SamplerDiag {
    uint8_t used = 0, cmp_twin = 0;
    uint8_t compare_fn = 0, s_addr = 0, t_addr = 0, r_addr = 0, border = 0;
    uint8_t min_filter = 0, mag_filter = 0, mip_filter = 0, aniso = 0;
};
std::vector<SamplerDiag> g_sampler_diag;
SlotDiag* slot_diag_locked(uint64_t gpu_id) {
    if (gpu_id < 0x10000001ULL || gpu_id - 0x10000001ULL >= kMaxBindlessTextures) return nullptr;
    if (g_slot_diag.empty()) g_slot_diag.resize(kMaxBindlessTextures);
    return &g_slot_diag[gpu_id - 0x10000001ULL];
}
SamplerDiag* sampler_diag_locked(uint64_t gpu_id) {
    if (gpu_id < 0x20000001ULL || gpu_id - 0x20000001ULL >= kMaxBindlessSamplers) return nullptr;
    if (g_sampler_diag.empty()) g_sampler_diag.resize(kMaxBindlessSamplers);
    return &g_sampler_diag[gpu_id - 0x20000001ULL];
}
// Shadow-map texture id of the newest cs:53f4e96f7f11 dispatch (53F4SLOT), re-checked when DEVICE_LOST hits.
std::atomic<uint64_t> g_53f4_last_tex_id{~0ULL};
void log_53f4_slot_at_fault() {
    const uint64_t id = g_53f4_last_tex_id.load(std::memory_order_relaxed);
    if (id == ~0ULL) return;
    std::lock_guard lock(g_bindless_mtx);
    const SlotDiag* d = slot_diag_locked(id);
    if (!d) {
        CYP_LOGE("CYP_MTL", "53F4SLOT at DEVICE_LOST: last shadow tex id=0x%llx is outside the bindless table",
                 static_cast<unsigned long long>(id));
        return;
    }
    CYP_LOGE("CYP_MTL", "53F4SLOT at DEVICE_LOST: last shadow tex id=0x%llx state=%u (1 live, 2 released, 3 reset) "
             "gen=%u vk_fmt=%u %ux%u layers=%u depth_view=%u live@%llu released@%llu now=%llu",
             static_cast<unsigned long long>(id), d->state, d->generation, d->vk_fmt, d->w, d->h, d->layers,
             d->depth_view, static_cast<unsigned long long>(d->live_frame),
             static_cast<unsigned long long>(d->released_frame),
             static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)));
}
// Call before the texture's slot descriptors are written (register_bindless_depth_texture_id sets depth_view).
void note_slot_live(const CypMTLTexture* t) {
    if (!t) return;
    std::lock_guard lock(g_bindless_mtx);
    SlotDiag* d = slot_diag_locked(t->gpu_id);
    if (!d) return;
    d->vk_fmt = static_cast<uint32_t>(t->vk_img.format);
    d->mtl_fmt = static_cast<uint32_t>(t->mtl_pixel_format);
    d->tex_type = static_cast<uint32_t>(t->texture_type);
    d->w = t->vk_img.width;
    d->h = t->vk_img.height;
    d->layers = t->vk_img.array_layers;
    d->mips = t->vk_img.mip_levels;
    d->state = 1;
    d->depth_view = 0;
    ++d->generation;
    d->live_frame = g_present_count.load(std::memory_order_relaxed);
    d->released_frame = 0;
}

struct PushConstantsData {
    uint64_t vs_args_bda = 0;
    uint64_t fs_args_bda = 0;
    uint64_t cs_args_bda = 0;
    uint64_t null_bda = g_null_bda;
    uint64_t tbuf_table_bda = g_tbuf_table_bda;
    // [[buffer(0..7)]] of the vertex / compute stage (bufs_a) and the fragment stage (bufs_b), copies of the StageArgs
    // slots: the translator reads them here (kPcInlineBufs, metal_shaders.hpp), saving the table load per draw.
    uint64_t bufs_a[kPcInlineBufs]{};
    uint64_t bufs_b[kPcInlineBufs]{};
};
static_assert(offsetof(PushConstantsData, bufs_a) == kPcFirstInlineBuf * 8 &&
                  offsetof(PushConstantsData, bufs_b) == (kPcFirstInlineBuf + kPcInlineBufs) * 8,
              "PushConstantsData layout must match the AIR->SPIR-V translator");

// GPU address ranges of every MTLBuffer (and runtime buffers), to explain VK_EXT_device_fault addresses.
std::mutex g_buf_range_mtx;
struct BufRange {
    uint64_t size = 0;
    std::string label;
    const void* mapped = nullptr;  // host mapping (MTLBuffer contents), for the fault-pointer scan
};
std::map<uint64_t, BufRange> g_buf_ranges;  // base -> range
// Ring of the most recently destroyed buffers (guarded by g_buf_range_mtx), for use-after-free diagnosis.
struct FreedRange {
    uint64_t base = 0, size = 0;
    std::string label;
    uint64_t released_frame = 0, destroyed_frame = 0;
};
constexpr size_t kFreedRangeHistory = 8192;
std::vector<FreedRange> g_freed_ranges;
size_t g_freed_ranges_next = 0;
void register_buffer_range(uint64_t base, uint64_t size, std::string label, const void* mapped = nullptr) {
    if (!base || !size) return;
    // air_to_spirv's pointer guard treats addresses >= 1 TiB as wild (reads go to the null buffer).
    constexpr uint64_t kMaxGuardedBda = 1ULL << 40;
    if (base + size > kMaxGuardedBda) {
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
            CYP_LOGE("CYP_MTL", "Buffer '%s' at 0x%llx (+%llu) is above the shader pointer guard limit 0x%llx: "
                     "shaders will read zeros from it (raise kWildAddrLimit in air_to_spirv.cpp)",
                     label.c_str(), static_cast<unsigned long long>(base), static_cast<unsigned long long>(size),
                     static_cast<unsigned long long>(kMaxGuardedBda));
        }
    }
    std::lock_guard lock(g_buf_range_mtx);
    g_buf_ranges[base] = {size, std::move(label), mapped};
}
// "args=(x,y,z) in <buffer>": the threadgroup counts at a dispatchIndirect argument address, read through the
// buffer's host mapping (what the GPU reads, once the writing work has finished).
std::string describe_indirect_args(uint64_t addr) {
    std::lock_guard lock(g_buf_range_mtx);
    auto it = g_buf_ranges.upper_bound(addr);
    if (it == g_buf_ranges.begin()) return "args=(buffer gone)";
    --it;
    if (addr + 12 > it->first + it->second.size || !it->second.mapped) return "args=(buffer gone or unmapped)";
    uint32_t a[3];
    std::memcpy(a, static_cast<const uint8_t*>(it->second.mapped) + (addr - it->first), sizeof(a));
    char buf[96];
    std::snprintf(buf, sizeof(buf), "args=(%u,%u,%u)%s", a[0], a[1], a[2],
                  (a[0] > 65535 || a[1] > 65535 || a[2] > 65535) ? " EXCEEDS maxComputeWorkGroupCount" : "");
    return std::string(buf) + " in " + it->second.label + " +0x" + [&] {
        char o[24];
        std::snprintf(o, sizeof(o), "%llx", static_cast<unsigned long long>(addr - it->first));
        return std::string(o);
    }();
}
// Reads a qword at GPU address `addr` through the owning buffer's host mapping (false: unknown/unmapped).
bool read_gpu_qword(uint64_t addr, uint64_t& out, std::string* label = nullptr) {
    std::lock_guard lock(g_buf_range_mtx);
    auto it = g_buf_ranges.upper_bound(addr);
    if (it == g_buf_ranges.begin()) return false;
    --it;
    if (addr + 8 > it->first + it->second.size || !it->second.mapped) return false;
    std::memcpy(&out, static_cast<const uint8_t*>(it->second.mapped) + (addr - it->first), 8);
    if (label) *label = it->second.label;
    return true;
}
std::string describe_gpu_address(uint64_t addr) {
    std::lock_guard lock(g_buf_range_mtx);
    auto it = g_buf_ranges.upper_bound(addr);
    if (it == g_buf_ranges.begin()) return "?";
    --it;
    if (addr >= it->first + it->second.size) return "?";
    char o[48];
    std::snprintf(o, sizeof(o), " +0x%llx", static_cast<unsigned long long>(addr - it->first));
    return it->second.label + o;
}
// Returns true when addr is inside a known buffer.
bool describe_fault_address(uint64_t addr) {
    std::lock_guard lock(g_buf_range_mtx);
    auto it = g_buf_ranges.upper_bound(addr);
    if (it == g_buf_ranges.begin()) {
        CYP_LOGE("CYP_MTL", "  addr 0x%llx: below every known buffer", static_cast<unsigned long long>(addr));
        return false;
    }
    --it;
    const uint64_t base = it->first, size = it->second.size;
    if (addr < base + size) {
        CYP_LOGE("CYP_MTL", "  addr 0x%llx: INSIDE %s [0x%llx, +0x%llx) at +0x%llx", static_cast<unsigned long long>(addr),
                 it->second.label.c_str(), static_cast<unsigned long long>(base), static_cast<unsigned long long>(size),
                 static_cast<unsigned long long>(addr - base));
        return true;
    }
    auto next = std::next(it);
    CYP_LOGE("CYP_MTL", "  addr 0x%llx: 0x%llx bytes PAST END of %s [0x%llx, +0x%llx)%s",
             static_cast<unsigned long long>(addr), static_cast<unsigned long long>(addr - (base + size)),
             it->second.label.c_str(), static_cast<unsigned long long>(base), static_cast<unsigned long long>(size),
             next != g_buf_ranges.end() ? "" : " (last buffer)");
    // Use after free? The address may belong to a buffer the runtime already destroyed.
    bool freed_hit = false;
    for (const FreedRange& f : g_freed_ranges) {
        if (f.base == 0 || addr < f.base || addr >= f.base + f.size) continue;
        CYP_LOGE("CYP_MTL", "  addr 0x%llx: inside FREED %s [0x%llx, +0x%llx) at +0x%llx: released at frame %llu, "
                 "destroyed at frame %llu (USE AFTER FREE)", static_cast<unsigned long long>(addr), f.label.c_str(),
                 static_cast<unsigned long long>(f.base), static_cast<unsigned long long>(f.size),
                 static_cast<unsigned long long>(addr - f.base), static_cast<unsigned long long>(f.released_frame),
                 static_cast<unsigned long long>(f.destroyed_frame));
        freed_hit = true;
    }
    if (!freed_hit) {
        CYP_LOGE("CYP_MTL", "  addr 0x%llx: not in any of the last %zu destroyed buffers either (image memory, or a "
                 "pointer computed past a buffer)", static_cast<unsigned long long>(addr), g_freed_ranges.size());
    }
    return false;
}
// A faulting address outside every buffer is usually `pointer + field offset`, where the pointer was read
// from game memory (argument buffers / descriptor tables). Scans every host-mapped MTLBuffer for 64-bit values
// in [addr - 64 KiB, addr] and logs where they live plus the neighbouring qwords, so the bad pointer can be
// traced to the code that wrote it. Runs once, at device loss (~0.5 s for ~500 MiB).
void scan_buffers_for_fault_pointers(std::vector<uint64_t> addrs) {
    std::sort(addrs.begin(), addrs.end());
    addrs.erase(std::unique(addrs.begin(), addrs.end()), addrs.end());
    if (addrs.size() > 8) addrs.resize(8);
    if (addrs.empty()) return;
    constexpr uint64_t kWindow = 0x10000;
    const uint64_t lo_all = addrs.front() > kWindow ? addrs.front() - kWindow : 0, hi_all = addrs.back();
    std::lock_guard lock(g_buf_range_mtx);
    uint32_t hits = 0;
    uint64_t scanned = 0;
    for (const auto& [base, r] : g_buf_ranges) {
        if (!r.mapped || r.size < 8) continue;
        const auto* q = static_cast<const uint64_t*>(r.mapped);
        const size_t n = static_cast<size_t>(r.size / 8);
        scanned += r.size;
        for (size_t i = 0; i < n && hits < 16; ++i) {
            const uint64_t v = q[i];
            if (v < lo_all || v > hi_all) continue;
            for (uint64_t a : addrs) {
                if (v <= a && a - v <= kWindow) {
                    auto qw = [&](ptrdiff_t k) -> unsigned long long {
                        const ptrdiff_t j = static_cast<ptrdiff_t>(i) + k;
                        return (j >= 0 && static_cast<size_t>(j) < n) ? q[j] : 0ULL;
                    };
                    CYP_LOGE("CYP_MTL",
                             "  bad pointer 0x%llx (fault 0x%llx = ptr+0x%llx) stored in %s [0x%llx] at +0x%llx; qwords "
                             "[-2..+2]: %llx %llx [%llx] %llx %llx",
                             static_cast<unsigned long long>(v), static_cast<unsigned long long>(a),
                             static_cast<unsigned long long>(a - v), r.label.c_str(), static_cast<unsigned long long>(base),
                             static_cast<unsigned long long>(i * 8), qw(-2), qw(-1), qw(0), qw(1), qw(2));
                    ++hits;
                    break;
                }
            }
        }
    }
    CYP_LOGE("CYP_MTL", "  fault-pointer scan: %u hit(s) in %llu MiB of mapped buffers%s", hits,
             static_cast<unsigned long long>(scanned >> 20),
             hits ? "" : " (the pointer was computed by a shader or lives in GPU-only memory)");
}

VkDescriptorSetLayout g_bindless_set_layout = VK_NULL_HANDLE;
VkDescriptorPool g_bindless_pool = VK_NULL_HANDLE;
VkDescriptorSet g_bindless_set = VK_NULL_HANDLE;
VkPipelineLayout g_shared_pipeline_layout = VK_NULL_HANDLE;
vk::VkAllocatedBuffer g_args_ring{};
VkDeviceSize g_args_ring_cursor = 0;
vk::VkAllocatedImage g_fallback_img{};
VkImageView g_fallback_view = VK_NULL_HANDLE;
vk::VkAllocatedImage g_fallback_img3d{};
VkImageView g_fallback_view3d = VK_NULL_HANDLE;
vk::VkAllocatedImage g_fallback_imgcube{};
VkImageView g_fallback_view_cube = VK_NULL_HANDLE;  // cube-array view of g_fallback_imgcube (binding 4)
VkSampler g_fallback_sampler = VK_NULL_HANDLE;
// Depth-compare tables (air.sample_compare_depth_2d*): binding 6 = depth 2D-array views (fallback: 1x1 D32
// cleared to 1.0), binding 7 = compareEnable samplers (fallback: LESS_OR_EQUAL). Same slot numbering as 0/1.
vk::VkAllocatedImage g_fallback_img_depth{};
VkImageView g_fallback_view_depth = VK_NULL_HANDLE;
VkSampler g_fallback_cmp_sampler = VK_NULL_HANDLE;
// Set once (release) at the end of ensure_bindless_infra: draws and dispatches test it without g_bindless_mtx.
std::atomic<bool> g_bindless_ready{false};
uint32_t g_max_bindless_storage = 0;  // binding 2 descriptor count (0 = no storage images)
uint32_t g_max_bindless_extra = 0;    // binding 3 (3D) and binding 4 (cube array) descriptor counts
uint32_t g_max_bindless_depth = 0;    // binding 6 (depth-compare views) descriptor count

// Metal passes the primitive type per draw; Vulkan bakes it into the pipeline unless the topology is
// dynamic (core in Vulkan 1.3). Pipelines are created as triangle lists with dynamic topology and
// primitive restart, and every draw sets list/strip explicitly.
bool g_dyn_topology = false;
PFN_vkCmdSetPrimitiveTopology g_pfn_set_topology = nullptr;
PFN_vkCmdSetPrimitiveRestartEnable g_pfn_set_restart = nullptr;
// Vulkan 1.3 core: per-draw vertex binding strides (VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE). Metal Shader
// Converter pipelines declare their vertex buffers with MTLBufferLayoutStrideDynamic and pass the stride with
// setVertexBuffer:offset:attributeStride:atIndex: on every draw.
PFN_vkCmdBindVertexBuffers2 g_pfn_bind_vb2 = nullptr;
// Vulkan 1.3 core extended dynamic state: depth/stencil/cull/winding come from the MTLDepthStencilState and the
// encoder setters, which Metal changes per draw without a new PSO.
struct DynDepthStencilFns {
    PFN_vkCmdSetCullMode cull = nullptr;
    PFN_vkCmdSetFrontFace front_face = nullptr;
    PFN_vkCmdSetDepthTestEnable depth_test = nullptr;
    PFN_vkCmdSetDepthWriteEnable depth_write = nullptr;
    PFN_vkCmdSetDepthCompareOp depth_cmp = nullptr;
    PFN_vkCmdSetDepthBoundsTestEnable depth_bounds = nullptr;
    PFN_vkCmdSetStencilTestEnable stencil_test = nullptr;
    PFN_vkCmdSetStencilOp stencil_op = nullptr;
    PFN_vkCmdSetDepthBiasEnable depth_bias_enable = nullptr;
    PFN_vkCmdSetDepthClampEnableEXT depth_clamp_enable = nullptr;
    bool ok = false;
};
DynDepthStencilFns g_dyn_ds;
// false = marker cyport_no_depth_clamp (MetalDebugOptions::depth_clamp): Clamp requests get VK_FALSE, as on a
// driver without dynamic depth clamp. g_depth_clamp_states counts raster-state flushes that asked for Clamp.
std::atomic<bool> g_depth_clamp_allowed{true};
std::atomic<uint64_t> g_depth_clamp_states{0};

void init_dynamic_topology() {
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_vk->physical_device(), &props);
    if (props.apiVersion >= VK_API_VERSION_1_3) {
        auto load = [](const char* n) { return vkGetDeviceProcAddr(g_vk->device(), n); };
        g_dyn_ds.cull = reinterpret_cast<PFN_vkCmdSetCullMode>(load("vkCmdSetCullMode"));
        g_dyn_ds.front_face = reinterpret_cast<PFN_vkCmdSetFrontFace>(load("vkCmdSetFrontFace"));
        g_dyn_ds.depth_test = reinterpret_cast<PFN_vkCmdSetDepthTestEnable>(load("vkCmdSetDepthTestEnable"));
        g_dyn_ds.depth_write = reinterpret_cast<PFN_vkCmdSetDepthWriteEnable>(load("vkCmdSetDepthWriteEnable"));
        g_dyn_ds.depth_cmp = reinterpret_cast<PFN_vkCmdSetDepthCompareOp>(load("vkCmdSetDepthCompareOp"));
        g_dyn_ds.depth_bounds = reinterpret_cast<PFN_vkCmdSetDepthBoundsTestEnable>(load("vkCmdSetDepthBoundsTestEnable"));
        g_dyn_ds.stencil_test = reinterpret_cast<PFN_vkCmdSetStencilTestEnable>(load("vkCmdSetStencilTestEnable"));
        g_dyn_ds.stencil_op = reinterpret_cast<PFN_vkCmdSetStencilOp>(load("vkCmdSetStencilOp"));
        g_dyn_ds.depth_bias_enable = reinterpret_cast<PFN_vkCmdSetDepthBiasEnable>(load("vkCmdSetDepthBiasEnable"));
        if (g_vk->depth_clamp_dynamic_enabled()) {
            g_dyn_ds.depth_clamp_enable =
                reinterpret_cast<PFN_vkCmdSetDepthClampEnableEXT>(load("vkCmdSetDepthClampEnableEXT"));
        }
        g_dyn_ds.ok = g_dyn_ds.cull && g_dyn_ds.front_face && g_dyn_ds.depth_test && g_dyn_ds.depth_write &&
                      g_dyn_ds.depth_cmp && g_dyn_ds.depth_bounds && g_dyn_ds.stencil_test && g_dyn_ds.stencil_op &&
                      g_dyn_ds.depth_bias_enable;
    }
    CYP_LOGI(kTag, "Dynamic depth/stencil/cull state: %s (depthClampDyn=%s)",
             g_dyn_ds.ok ? "on" : "OFF (depth test, stencil and culling disabled)",
             g_dyn_ds.depth_clamp_enable ? "on" : "off");
    if (props.apiVersion >= VK_API_VERSION_1_3) {
        g_pfn_set_topology = reinterpret_cast<PFN_vkCmdSetPrimitiveTopology>(
            vkGetDeviceProcAddr(g_vk->device(), "vkCmdSetPrimitiveTopology"));
        g_pfn_set_restart = reinterpret_cast<PFN_vkCmdSetPrimitiveRestartEnable>(
            vkGetDeviceProcAddr(g_vk->device(), "vkCmdSetPrimitiveRestartEnable"));
        g_pfn_bind_vb2 = reinterpret_cast<PFN_vkCmdBindVertexBuffers2>(
            vkGetDeviceProcAddr(g_vk->device(), "vkCmdBindVertexBuffers2"));
    }
    CYP_LOGI(kTag, "Dynamic vertex binding strides: %s", g_pfn_bind_vb2 ? "on" : "OFF (dynamic strides read as 0)");
    g_dyn_topology = g_pfn_set_topology != nullptr && g_pfn_set_restart != nullptr;
    CYP_LOGI(kTag, "Dynamic primitive topology: %s (device api %u.%u)", g_dyn_topology ? "on" : "OFF (strips drawn as lists)",
             VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion));
}

// Applies Metal's MTLPrimitiveType for the next draw. Returns false when the draw must be skipped
// (points/lines need a different pipeline topology class, not implemented yet).
// `no_raster`: the bound PSO has rasterizationEnabled = NO (vertex shader used for buffer writes, e.g.
// the engine's CopyBufferRender / ClearBufferRender drawn as points). Such pipelines are built as point
// lists so every vertex runs exactly once, whatever MTLPrimitiveType the draw uses.
bool cmd_set_primitive_type(CypMTLCommandBuffer* cb, uint64_t prim, bool no_raster) {
    static std::atomic<uint32_t> seen_mask{0};
    if (prim < 32) {
        uint32_t bit = 1u << prim;
        if ((seen_mask.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
            CYP_LOGI(kTag, "First draw with MTLPrimitiveType %llu%s", static_cast<unsigned long long>(prim),
                     no_raster ? " (rasterization disabled)" : "");
        }
    }
    if (!no_raster && prim != 3 && prim != 4) {
        static std::atomic<uint32_t> warn{0};
        if (warn.fetch_add(1, std::memory_order_relaxed) < 10) {
            CYP_LOGW(kTag, "draw with MTLPrimitiveType %llu (0=point 1=line 2=lineStrip) skipped: not supported yet",
                     static_cast<unsigned long long>(prim));
        }
        return false;
    }
    if (!g_dyn_topology) return true;
    const VkPrimitiveTopology topo =
        no_raster ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                  : (prim == 4 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    const VkBool32 restart = (!no_raster && prim == 4) ? VK_TRUE : VK_FALSE;
    if (cb->cur_prim_topology != static_cast<int32_t>(topo)) {
        g_pfn_set_topology(cb->cmd, topo);
        cb->cur_prim_topology = static_cast<int32_t>(topo);
    }
    if (cb->cur_prim_restart != static_cast<int32_t>(restart)) {
        // Metal always restarts strips at 0xFFFF / 0xFFFFFFFF indices.
        g_pfn_set_restart(cb->cmd, restart);
        cb->cur_prim_restart = static_cast<int32_t>(restart);
    }
    return true;
}

// Persistent pipeline cache: saved in the background once enough new pipelines were compiled.
std::atomic<uint64_t> g_pipelines_created{0};
std::atomic<uint64_t> g_pipeline_compile_ns{0};  // time spent inside vkCreate*Pipelines (blocks the caller)
std::atomic<uint64_t> g_shader_translate_ns{0};  // time spent in AIR->SPIR-V (newFunctionWithName:)
std::atomic<uint64_t> g_pipelines_at_last_save{0};
std::atomic<bool> g_cache_save_busy{false};
std::atomic<int64_t> g_last_cache_save_ns{0};
std::atomic<bool> g_gpu_device_lost{false};
std::atomic<bool> g_pipeline_cache_loaded{false};  // the persisted VkPipelineCache was accepted at startup

int64_t steady_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// Pipeline compiles slower than this are logged by name (first 80): they stall the calling game thread.
constexpr int64_t kSlowPipelineNs = 150'000'000LL;
bool note_slow_pipeline() {
    static std::atomic<uint32_t> s_logged{0};
    return s_logged.fetch_add(1, std::memory_order_relaxed) < 80;
}

// The whole VkPipelineCache blob is rewritten on every save (57 MiB in log 204307, 132 MiB earlier), and
// vkGetPipelineCacheData serialises it under the driver's cache lock. Until 0.1.95 a save was due 5 s after 16 new
// pipelines or 30 s after one: while the game streams new materials (68 pipelines per 10 s in that log) the file
// was rewritten every 5 s. Nothing is lost by saving rarely: every pipeline state is in the PSO library as soon as
// it is created, and the warm-up of the next start rebuilds what the saved cache lacks. Saves now happen
//   - 2 min after the last one when at least 256 pipelines are new (a cold first run), or 10 min after one;
//   - when the app goes to the background (on_app_background) and on an orderly exit (shutdown_flush);
//   - on DEVICE_LOST and after the PSO warm-up (unchanged).
constexpr int64_t kCacheSaveBulkNs = 120'000'000'000LL;
constexpr int64_t kCacheSaveIdleNs = 600'000'000'000LL;
constexpr uint64_t kCacheSaveBulkPipelines = 256;

// `force`: save whenever a pipeline is new. `wait`: on the calling thread (shutdown), else on a worker thread.
void save_pipeline_cache_now(bool force, bool wait) {
    const std::string& path = g_debug_opts.pipeline_cache_path;
    if (path.empty() || !g_vk || g_gpu_device_lost.load(std::memory_order_relaxed)) return;
    const uint64_t created = g_pipelines_created.load(std::memory_order_relaxed);
    const uint64_t fresh = created - g_pipelines_at_last_save.load(std::memory_order_relaxed);
    if (fresh == 0) return;
    const int64_t now = steady_now_ns();
    int64_t last = g_last_cache_save_ns.load(std::memory_order_relaxed);
    if (last == 0) {
        // First new pipeline of the run: the intervals count from here (the loaded cache is on disk already).
        g_last_cache_save_ns.compare_exchange_strong(last, now, std::memory_order_relaxed);
        last = now;
    }
    const int64_t since = now - last;
    const bool due = force || (fresh >= kCacheSaveBulkPipelines && since >= kCacheSaveBulkNs) || since >= kCacheSaveIdleNs;
    if (!due) return;
    bool expected = false;
    if (!g_cache_save_busy.compare_exchange_strong(expected, true)) {
        if (!wait) return;
        // A background save is running: let it finish (it holds the newest blob or close to it).
        for (int i = 0; i < 500 && g_cache_save_busy.load(std::memory_order_acquire); ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        return;
    }
    g_pipelines_at_last_save.store(created, std::memory_order_relaxed);
    g_last_cache_save_ns.store(now, std::memory_order_relaxed);
    if (wait) {
        g_vk->save_pipeline_cache(path);
        g_cache_save_busy.store(false, std::memory_order_release);
        return;
    }
    std::thread([path] {
        g_vk->save_pipeline_cache(path);
        g_cache_save_busy.store(false, std::memory_order_release);
    }).detach();
}

// Called after every pipeline compile and every present; cheap when there is nothing to do.
void maybe_save_pipeline_cache() { save_pipeline_cache_now(/*force=*/false, /*wait=*/false); }

std::mutex g_pso_variant_mtx;
std::unordered_map<uint64_t, VkPipeline> g_pso_variants;

VkImageView create_2d_array_view(VkImage img, VkFormat fmt, VkImageAspectFlags aspect, uint32_t mips, uint32_t layers,
                                 uint32_t base_mip = 0, uint32_t base_layer = 0,
                                 VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
                                 VkImageUsageFlags view_usage = 0 /* 0 = image usage */,
                                 bool alpha_only = false /* MTLPixelFormatA8Unorm stored as R8: sample (0,0,0,R) */) {
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE || img == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = img;
    ivci.viewType = view_type;
    ivci.format = fmt;
    if (alpha_only) {
        ivci.components = {VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO,
                           VK_COMPONENT_SWIZZLE_R};
    }
    ivci.subresourceRange = {aspect, base_mip, std::max(1u, mips), base_layer, std::max(1u, layers)};
    VkImageViewUsageCreateInfo ivuci{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    if (view_usage != 0) {
        ivuci.usage = view_usage;
        ivci.pNext = &ivuci;
    }
    VkImageView view = VK_NULL_HANDLE;
    if (vkCreateImageView(g_vk->device(), &ivci, nullptr, &view) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return view;
}

bool vk_format_is_depth(VkFormat f) {
    return f == VK_FORMAT_D16_UNORM || f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D24_UNORM_S8_UINT ||
           f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_S8_UINT;
}
bool vk_format_has_depth(VkFormat f) { return vk_format_is_depth(f) && f != VK_FORMAT_S8_UINT; }
bool vk_format_has_stencil(VkFormat f) {
    return f == VK_FORMAT_S8_UINT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT;
}
// Aspects of a framebuffer attachment view: depth/stencil attachments of combined formats need both.
VkImageAspectFlags vk_attachment_aspect(VkFormat f) {
    if (!vk_format_is_depth(f)) return VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageAspectFlags a = 0;
    if (vk_format_has_depth(f)) a |= VK_IMAGE_ASPECT_DEPTH_BIT;
    if (vk_format_has_stencil(f)) a |= VK_IMAGE_ASPECT_STENCIL_BIT;
    return a;
}

// True when `fmt` can back a storage image with optimal tiling (cached per format).
// Optimal-tiling format features of the device (cached per format).
VkFormatFeatureFlags vk_format_features(VkFormat fmt) {
    static std::mutex mtx;
    static std::unordered_map<uint32_t, VkFormatFeatureFlags> cache;
    if (!g_vk || fmt == VK_FORMAT_UNDEFINED) return 0;
    std::lock_guard lock(mtx);
    auto it = cache.find(static_cast<uint32_t>(fmt));
    if (it != cache.end()) return it->second;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(g_vk->physical_device(), fmt, &fp);
    cache.emplace(static_cast<uint32_t>(fmt), fp.optimalTilingFeatures);
    return fp.optimalTilingFeatures;
}

// True when sampled views of `fmt` may be read with Dref (depth-compare) instructions:
// VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT (Vulkan 1.3). Pre-1.3 devices have no query;
// every depth format is assumed to qualify there. Cached per format.
bool format_supports_depth_compare(VkFormat fmt) {
    if (!vk_format_has_depth(fmt) || !g_vk) return false;
    static std::mutex mtx;
    static std::unordered_map<uint32_t, bool> cache;
    std::lock_guard lock(mtx);
    auto it = cache.find(static_cast<uint32_t>(fmt));
    if (it != cache.end()) return it->second;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_vk->physical_device(), &props);
    bool ok = (vk_format_features(fmt) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0;
    if (ok && props.apiVersion >= VK_API_VERSION_1_3) {
        VkFormatProperties3 fp3{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 fp2{VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2};
        fp2.pNext = &fp3;
        vkGetPhysicalDeviceFormatProperties2(g_vk->physical_device(), fmt, &fp2);
        ok = (fp3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT) != 0;
    }
    if (!ok) {
        CYP_LOGW(kTag, "VkFormat %u has no SAMPLED_IMAGE_DEPTH_COMPARISON support: sample_compare reads the fallback",
                 static_cast<unsigned>(fmt));
    }
    cache.emplace(static_cast<uint32_t>(fmt), ok);
    return ok;
}

bool format_supports_storage(VkFormat fmt) {
    static std::mutex mtx;
    static std::unordered_set<uint32_t> warned;
    const bool ok = (vk_format_features(fmt) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) != 0;
    if (!ok && fmt != VK_FORMAT_UNDEFINED) {
        std::lock_guard lock(mtx);
        if (warned.insert(static_cast<uint32_t>(fmt)).second) {
            CYP_LOGW(kTag, "VkFormat %u has no STORAGE_IMAGE support", static_cast<unsigned>(fmt));
        }
    }
    return ok;
}

// sRGB formats and their UNORM bit-compatible twin (Metal's *_sRGB <-> plain pixel-format views).
VkFormat srgb_to_unorm(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        default: return f;
    }
}
bool formats_view_compatible(VkFormat a, VkFormat b) {
    return a == b || srgb_to_unorm(a) == srgb_to_unorm(b);
}

// Usage for a view of `t` in `fmt`: an EXTENDED_USAGE image may carry STORAGE that `fmt` (sRGB) cannot
// support; such views must drop it (VkImageViewUsageCreateInfo). 0 = inherit the image usage.
VkImageUsageFlags view_usage_for(const CypMTLTexture* t, VkFormat fmt) {
    if (t && t->mutable_any && fmt != t->vk_img.format) {
        // Reinterpreting view: keep only the usages the view format supports (e.g. no STORAGE for an sRGB view,
        // no COLOR_ATTACHMENT for a format without it).
        const VkFormatFeatureFlags feat = vk_format_features(fmt);
        VkImageUsageFlags u = t->vk_usage;
        if (!(feat & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) u &= ~VK_IMAGE_USAGE_STORAGE_BIT;
        if (!(feat & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) u &= ~VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (!(feat & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) u &= ~VK_IMAGE_USAGE_SAMPLED_BIT;
        return u == t->vk_usage ? 0 : u;
    }
    if (!t || !t->mutable_srgb || !(t->vk_usage & VK_IMAGE_USAGE_STORAGE_BIT)) return 0;
    if (srgb_to_unorm(fmt) == fmt) return 0;  // UNORM view: storage is supported
    return t->vk_usage & ~VK_IMAGE_USAGE_STORAGE_BIT;
}

// Render-target views: a framebuffer attachment must be a single-mip 2D view (VUID-VkFramebufferCreateInfo
// -pAttachments-00883) of exactly the MTLRenderPassAttachment level/slice. The texture's own vk_img.view
// spans every mip and layer, so attachments get dedicated views, cached per image subresource (texture
// objects never release their images, so the views live as long as the images).
std::mutex g_rt_view_mtx;
std::map<std::tuple<VkImage, uint32_t, uint32_t, VkFormat>, VkImageView> g_rt_views;

// Returns VK_NULL_HANDLE (and logs) when the level/slice is outside the image.
VkImageView render_target_view(const CypMTLTexture* tex, uint64_t level, uint64_t slice, VkExtent2D& out_ext) {
    const auto& img = tex->vk_img;
    const uint64_t mip = static_cast<uint64_t>(tex->view_base_mip) + level;
    const uint64_t layer = static_cast<uint64_t>(tex->view_base_layer) + slice;
    if (mip >= img.mip_levels || layer >= img.array_layers) {
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 10) {
            CYP_LOGW(kTag, "Render target level %llu / slice %llu outside texture id=0x%llx (%u mips, %u layers): pass skipped",
                     static_cast<unsigned long long>(mip), static_cast<unsigned long long>(layer),
                     static_cast<unsigned long long>(tex->gpu_id), img.mip_levels, img.array_layers);
        }
        return VK_NULL_HANDLE;
    }
    out_ext = {std::max(1u, img.width >> mip), std::max(1u, img.height >> mip)};
    // Swapchain images and plain single-subresource color textures can use their own view (the sampling view of
    // a depth/stencil texture has the depth aspect only, an attachment needs every aspect of the format).
    const bool is_ds = vk_format_is_depth(img.format);
    if (tex->is_swapchain_image || (!is_ds && img.mip_levels == 1 && img.array_layers == 1)) return img.view;
    const VkImageAspectFlags aspect = vk_attachment_aspect(img.format);
    const auto key = std::make_tuple(img.image, static_cast<uint32_t>(mip), static_cast<uint32_t>(layer), img.format);
    std::lock_guard lock(g_rt_view_mtx);
    auto it = g_rt_views.find(key);
    if (it != g_rt_views.end()) return it->second;
    VkImageView v = create_2d_array_view(img.image, img.format, aspect, 1, 1, static_cast<uint32_t>(mip),
                                         static_cast<uint32_t>(layer), VK_IMAGE_VIEW_TYPE_2D,
                                         view_usage_for(tex, img.format));
    if (v != VK_NULL_HANDLE) g_rt_views.emplace(key, v);
    return v;
}

// Pipeline barriers recorded by the runtime, by reason ("Barriers" line of the frame-pacing log): each one drains
// the GPU on Adreno, so the per-frame mix shows which ones are worth avoiding.
enum BarrierSite : size_t {
    kBarDispatchCc,     // compute -> compute before a dispatch (serial compute encoder)
    kBarDispatchFull,   // first dispatch after non-compute work
    kBarComputeFinish,  // compute (and / or blit) writes -> everything, at encoder end / commit
    kBarCbStart,        // full barrier at the start of every command buffer (and chunk split)
    kBarXferIn,         // everything -> transfer, before the first blit copy of a run
    kBarXferBetween,    // transfer -> transfer between overlapping blit copies
    kBarImageLayout,    // single image layout transitions (blit encoders, mipmaps, fallback images)
    kBarInitBatch,      // init batch (texture creation / replaceRegion uploads): opening, image work, closing
    kBarSiteCount
};
constexpr const char* kBarrierSiteNames[kBarSiteCount] = {"dispatch c->c", "dispatch after other work",
                                                          "compute/blit finish", "cmdbuf start", "blit in",
                                                          "blit between copies", "image layout", "init batch"};
std::array<std::atomic<uint64_t>, kBarSiteCount> g_barrier_sites{};
std::atomic<uint64_t> g_xfer_barriers_skipped{0};  // blit copies that needed no barrier (disjoint ranges)
std::atomic<uint64_t> g_stat_vb_calls{0}, g_stat_vb_bindings{0};  // vertex buffer bind calls / bindings they carried
inline void count_barrier(BarrierSite s) { g_barrier_sites[s].fetch_add(1, std::memory_order_relaxed); }

void cmd_transition_image(
    VkCommandBuffer cmd,
    VkImage img,
    VkImageAspectFlags aspect,
    uint32_t mips,
    uint32_t layers,
    VkImageLayout old_layout,
    VkImageLayout new_layout) {
    if (cmd == VK_NULL_HANDLE || img == VK_NULL_HANDLE || old_layout == new_layout) return;
    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    bar.oldLayout = old_layout;
    bar.newLayout = new_layout;
    bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.image = img;
    bar.subresourceRange = {aspect, 0, std::max(1u, mips), 0, std::max(1u, layers)};

    VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
    VkPipelineStageFlags dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        src_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        bar.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        bar.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        src_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        bar.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    } else if (old_layout == VK_IMAGE_LAYOUT_GENERAL) {
        src_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        bar.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    if (new_layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
        dst_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        bar.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
        dst_stage = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    } else if (new_layout == VK_IMAGE_LAYOUT_GENERAL) {
        dst_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    vkCmdPipelineBarrier(cmd, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &bar);
    count_barrier(kBarImageLayout);
}

// --- Driver self-test ----------------------------------------------------------------------------------------
// One compute dispatch (shaders/driver_selftest.comp) before the first shader is translated: does the driver's
// compiler split a u64 into its two 32-bit words correctly through OpBitcast? The address guard of every translated
// shader does exactly that. Mesa Turnip does; Qualcomm's proprietary compiler returns the low word with its upper
// 16 bits cleared when the value was loaded from a push constant or from memory, and the game lost the GPU device
// in its first frames (0.1.106-0.1.119). A wrong answer switches the translator to convert + shift
// (set_u64_split_by_bitcast_ok). The result is measured, not assumed from the driver's name, so a driver that
// fixes or shares the defect is handled without a new build.
const uint32_t kDriverSelftestSpv[] = {
#include "shaders/driver_selftest.spv.inc"
};

void run_driver_selftest() {
    const VkDevice dev = g_vk->device();
    const uint64_t kValue = 0x0000004012345678ULL, kMemValue = 0x00000040FEDCBA98ULL;
    vk::VkAllocatedBuffer buf{};
    VkShaderModule mod = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const char* failed = nullptr;
    uint64_t r[8] = {};
    do {
        if (!g_vk->create_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buf) ||
            !buf.mapped || buf.device_address == 0) {
            failed = "buffer";
            break;
        }
        auto* words = static_cast<uint64_t*>(buf.mapped);
        std::memset(words, 0, 256);
        words[16] = kMemValue;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = sizeof(kDriverSelftestSpv);
        smci.pCode = kDriverSelftestSpv;
        if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS) {
            failed = "shader module";
            break;
        }
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = g_shared_pipeline_layout;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) != VK_SUCCESS) {
            failed = "pipeline";
            break;
        }
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = g_vk->command_pool();
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(dev, &cai, &cmd) != VK_SUCCESS) {
            failed = "command buffer";
            break;
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        uint64_t pc[sizeof(PushConstantsData) / sizeof(uint64_t)] = {};
        pc[0] = buf.device_address;        // results
        pc[1] = buf.device_address + 128;  // words[16]
        pc[2] = kValue;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushConstants(cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd, 1, 1, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VkResult res;
        {
            std::lock_guard qlock(g_vk->queue_mutex());
            res = vkQueueSubmit(g_vk->graphics_queue(), 1, &si, VK_NULL_HANDLE);
            if (res == VK_SUCCESS) res = vkQueueWaitIdle(g_vk->graphics_queue());
        }
        if (res != VK_SUCCESS) {
            failed = "submit";
            break;
        }
        std::memcpy(r, words, sizeof(r));
        if (r[7] != 0x600DC0DEu) failed = "the shader did not write its results";
    } while (false);
    if (cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(dev, g_vk->command_pool(), 1, &cmd);
    if (pipe != VK_NULL_HANDLE) vkDestroyPipeline(dev, pipe, nullptr);
    if (mod != VK_NULL_HANDLE) vkDestroyShaderModule(dev, mod, nullptr);
    if (buf.buffer != VK_NULL_HANDLE) g_vk->destroy_buffer(buf);
    if (failed) {
        // Nothing measured: keep the form that is right on the driver the runtime was developed on.
        CYP_LOGW(kTag, "Driver self-test did not run (%s): the translator keeps its default 64-bit split", failed);
        return;
    }
    const bool bitcast_ok = r[0] == (kValue & 0xFFFFFFFFu) && r[1] == (kValue >> 32) &&
                            r[2] == (kMemValue & 0xFFFFFFFFu) && r[3] == (kMemValue >> 32);
    const bool convert_ok = r[4] == (kValue & 0xFFFFFFFFu) && r[5] == (kValue >> 32) && r[6] == kMemValue;
    set_u64_split_by_bitcast_ok(bitcast_ok && !(g_force_shader_quirks.load(std::memory_order_relaxed) & 2u));
    if (bitcast_ok) {
        CYP_LOGI(kTag, "Driver self-test: u64 -> 2 x u32 by OpBitcast is correct");
    } else {
        CYP_LOGW(kTag, "Driver self-test: OpBitcast u64 -> uvec2 is WRONG on this driver (words 0x%llx / 0x%llx of "
                 "0x%llx, 0x%llx / 0x%llx of 0x%llx from memory): the translator splits with convert + shift instead",
                 static_cast<unsigned long long>(r[0]), static_cast<unsigned long long>(r[1]),
                 static_cast<unsigned long long>(kValue), static_cast<unsigned long long>(r[2]),
                 static_cast<unsigned long long>(r[3]), static_cast<unsigned long long>(kMemValue));
        if (!convert_ok) {
            CYP_LOGE(kTag, "Driver self-test: convert + shift is wrong as well (0x%llx / 0x%llx, joined 0x%llx): "
                     "translated shaders cannot guard their addresses on this driver",
                     static_cast<unsigned long long>(r[4]), static_cast<unsigned long long>(r[5]),
                     static_cast<unsigned long long>(r[6]));
        }
    }
}

bool ensure_bindless_infra() {
    if (g_bindless_ready.load(std::memory_order_acquire)) return true;
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return false;
    std::lock_guard lock(g_bindless_mtx);
    if (g_bindless_ready.load(std::memory_order_relaxed)) return true;

    VkDevice dev = g_vk->device();
    // Storage images (binding 2) share the sampled-texture slot numbering; clamp to device limits.
    {
        VkPhysicalDeviceDescriptorIndexingProperties dip{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
        VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        pp2.pNext = &dip;
        vkGetPhysicalDeviceProperties2(g_vk->physical_device(), &pp2);
        uint32_t lim = std::min(dip.maxPerStageDescriptorUpdateAfterBindStorageImages,
                                dip.maxDescriptorSetUpdateAfterBindStorageImages);
        g_max_bindless_storage = std::min(kMaxBindlessTextures, lim);
        CYP_LOGI(kTag, "Bindless storage images: %u slots (device limit %u)", g_max_bindless_storage, lim);
        // Bindings 0 (2D array), 3 (3D) and 4 (cube array) are all sampled images.
        uint32_t slim = std::min(dip.maxPerStageDescriptorUpdateAfterBindSampledImages,
                                 dip.maxDescriptorSetUpdateAfterBindSampledImages);
        // Binding 6 (depth-compare views) must cover the full slot range: shaders mask slots with
        // kBindlessTextureSlots - 1 and nothing narrower.
        g_max_bindless_depth = slim >= 2 * kMaxBindlessTextures ? kMaxBindlessTextures : 0;
        const uint32_t used = kMaxBindlessTextures + g_max_bindless_depth;
        g_max_bindless_extra = slim > used ? std::min(kMaxBindlessTextures, (slim - used) / 2) : 0;
        CYP_LOGI(kTag, "Bindless 3D/cube textures: %u slots each, depth-compare: %u (sampled-image limit %u)",
                 g_max_bindless_extra, g_max_bindless_depth, slim);
        if (g_max_bindless_depth == 0) {
            CYP_LOGE(kTag, "Sampled-image limit %u < %u: no depth-compare table, sample_compare shaders are invalid",
                     slim, 2 * kMaxBindlessTextures);
        }
    }
    const uint32_t binding_count = 8;
    VkDescriptorSetLayoutBinding bindings[8]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[0].descriptorCount = kMaxBindlessTextures;
    bindings[0].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    bindings[1].descriptorCount = kMaxBindlessSamplers;
    bindings[1].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[2].descriptorCount = g_max_bindless_storage;
    bindings[2].stageFlags = VK_SHADER_STAGE_ALL;
    for (uint32_t b = 3; b <= 4; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[b].descriptorCount = g_max_bindless_extra;
        bindings[b].stageFlags = VK_SHADER_STAGE_ALL;
    }
    // Binding 5: 3D storage images (compute-written LUTs / volumes), same slot numbering.
    bindings[5].binding = 5;
    bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[5].descriptorCount = std::min(g_max_bindless_storage, g_max_bindless_extra);
    bindings[5].stageFlags = VK_SHADER_STAGE_ALL;
    // Binding 6: depth-compare 2D-array views; binding 7: compareEnable samplers (same slot numbering).
    bindings[6].binding = 6;
    bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[6].descriptorCount = g_max_bindless_depth;
    bindings[6].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[7].binding = 7;
    bindings[7].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    bindings[7].descriptorCount = kMaxBindlessSamplers;
    bindings[7].stageFlags = VK_SHADER_STAGE_ALL;

    constexpr VkDescriptorBindingFlags kBindlessFlags =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    VkDescriptorBindingFlags bflags[8] = {kBindlessFlags, kBindlessFlags, kBindlessFlags, kBindlessFlags,
                                          kBindlessFlags, kBindlessFlags, kBindlessFlags, kBindlessFlags};
    VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    bfci.bindingCount = binding_count;
    bfci.pBindingFlags = bflags;

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.pNext = &bfci;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    dslci.bindingCount = binding_count;
    dslci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &g_bindless_set_layout) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkCreateDescriptorSetLayout (bindless) failed");
        return false;
    }

    VkDescriptorPoolSize pool_sizes[3]{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                     kMaxBindlessTextures + 2 * g_max_bindless_extra + g_max_bindless_depth};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_SAMPLER, 2 * kMaxBindlessSamplers};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                     std::max(1u, g_max_bindless_storage + std::min(g_max_bindless_storage, g_max_bindless_extra))};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(dev, &dpci, nullptr, &g_bindless_pool) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkCreateDescriptorPool (bindless) failed");
        return false;
    }

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = g_bindless_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &g_bindless_set_layout;
    if (vkAllocateDescriptorSets(dev, &dsai, &g_bindless_set) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkAllocateDescriptorSets (bindless) failed");
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_ALL;
    pcr.offset = 0;
    pcr.size = sizeof(PushConstantsData);
    {
        VkPhysicalDeviceProperties pdp{};
        vkGetPhysicalDeviceProperties(g_vk->physical_device(), &pdp);
        if (pdp.limits.maxPushConstantsSize < pcr.size) {
            // Translated shaders read buffer(0..7) addresses from push constants past this limit: nothing works.
            CYP_LOGE(kTag, "maxPushConstantsSize %u < %u bytes of PushConstantsData: shaders will read garbage "
                     "buffer addresses (lower kPcInlineBufs)", pdp.limits.maxPushConstantsSize, pcr.size);
        } else {
            CYP_LOGI(kTag, "Push constants: %u of %u bytes (%u inline buffer addresses per stage)", pcr.size,
                     pdp.limits.maxPushConstantsSize, kPcInlineBufs);
        }
    }
    {
        // What the device's subgroups can do decides how Metal's SIMD-group operations are translated. Turnip has
        // every operation the translator uses; Qualcomm's driver has no clustered ones (and its compiler crashes on
        // them), so those are emulated there. Must be known before the first shader is translated.
        VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &sgp;
        vkGetPhysicalDeviceProperties2(g_vk->physical_device(), &p2);
        const bool clustered = (sgp.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0;
        const uint32_t forced = g_force_shader_quirks.load(std::memory_order_relaxed);
        set_subgroup_clustered_supported(clustered && !(forced & 1u));
        set_subgroup_inactive_source_unsafe(!g_vk->is_mesa_turnip() || (forced & 8u) != 0);
        if (forced != 0) {
            CYP_LOGW(kTag, "SHADER QUIRKS forced (cyport_shader_quirks, mask %u): %s%s%s -- shaders are translated as "
                     "for Qualcomm's driver (own cache variant, the first start translates them again); diagnostic, "
                     "remove the file afterwards", forced, (forced & 1u) ? "no clustered subgroup ops; " : "",
                     (forced & 2u) ? "u64 split by OpUConvert; " : "",
                     (forced & 8u) ? "broadcasts never read a lane that is not running" : "");
        }
        constexpr VkSubgroupFeatureFlags kUsed =
            VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
        constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
        CYP_LOGI(kTag, "Subgroups: size %u, stages 0x%x, operations 0x%x; clustered reductions %s",
                 sgp.subgroupSize, sgp.supportedStages, sgp.supportedOperations,
                 clustered ? "native" : "emulated with two whole-wave reductions (the device has none)");
        if ((sgp.supportedOperations & kUsed) != kUsed || (sgp.supportedStages & kStages) != kStages ||
            sgp.subgroupSize != 64) {
            // The translation models a 64-lane wave as two 32-lane SIMD-groups and uses these operations in
            // fragment and compute shaders; nothing replaces them yet.
            CYP_LOGE(kTag, "Subgroups: the translator needs size 64, operations 0x%x and stages 0x%x; shaders with "
                     "SIMD-group operations may be miscompiled or rejected on this driver", kUsed, kStages);
        }
    }

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &g_bindless_set_layout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &plci, nullptr, &g_shared_pipeline_layout) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkCreatePipelineLayout (shared bindless) failed");
        return false;
    }

    if (!g_vk->create_buffer(
            kArgsRingBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            g_args_ring)) {
        CYP_LOGE(kTag, "create_buffer (args ring) failed");
        return false;
    }
    register_buffer_range(g_args_ring.device_address, g_args_ring.size, "args-ring");
    // The shader pointer guard (air_to_spirv guard_addr) adds the redirect offset (< 512 KiB) to the LOW 32 bits of
    // null_bda only, so null_bda must be kNullBufAlign-aligned: the buffer is over-allocated by one alignment unit
    // and null_bda points at the first aligned address inside it.
    constexpr VkDeviceSize kNullBufAlign = 1024 * 1024;
    if (g_vk->create_buffer(kNullBufBytes + kNullBufAlign, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, g_null_buf) &&
        g_null_buf.mapped && g_null_buf.device_address) {
        std::memset(g_null_buf.mapped, 0, kNullBufBytes + kNullBufAlign);
        g_null_bda = (g_null_buf.device_address + kNullBufAlign - 1) & ~(kNullBufAlign - 1);
        register_buffer_range(g_null_buf.device_address, kNullBufBytes + kNullBufAlign, "null-guard");
        CYP_LOGI(kTag, "Null-pointer guard buffer at 0x%llx (%llu KiB)", static_cast<unsigned long long>(g_null_bda),
                 static_cast<unsigned long long>(kNullBufBytes / 1024));
    } else {
        CYP_LOGW(kTag, "Null-pointer guard buffer unavailable: nil Metal buffer pointers will fault the GPU");
    }
    if (g_vk->create_buffer(sizeof(TexBufEntry) * kMaxBindlessTextures, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, g_tbuf_table) &&
        g_tbuf_table.mapped && g_tbuf_table.device_address) {
        std::memset(g_tbuf_table.mapped, 0, sizeof(TexBufEntry) * kMaxBindlessTextures);
        g_tbuf_table_bda = g_tbuf_table.device_address;
        register_buffer_range(g_tbuf_table_bda, sizeof(TexBufEntry) * kMaxBindlessTextures, "texture-buffer-table");
    } else {
        CYP_LOGW(kTag, "Texture-buffer table unavailable: texture_buffer shader access reads zero");
    }
    if (!g_vk->create_buffer(kBcSlots * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             g_breadcrumb_buf) || !g_breadcrumb_buf.mapped) {
        CYP_LOGW(kTag, "GPU breadcrumb buffer unavailable; DEVICE_LOST reports will lack the faulting dispatch");
        g_breadcrumb_buf = {};
    } else {
        std::memset(g_breadcrumb_buf.mapped, 0, kBcSlots * 4);
        if (g_perf_diag || g_bc_forensic) {
            init_gpu_timestamps(dev);
        } else {
            CYP_LOGI(kTag, "GPU timestamps off (launcher: performance diagnostics disabled): no GPU profile in the log");
        }
    }

    // Fallback resources: EVERY slot of every bindless binding starts out holding a valid descriptor
    // (zeroed 1x1 images, default sampler). Shaders mask their slot index into the table, so nil or
    // unregistered handles read black instead of touching an unwritten descriptor (GPU fault).
    auto make_fallback = [&](uint32_t depth, uint32_t layers, VkImageCreateFlags flags, VkImageUsageFlags usage,
                             vk::VkAllocatedImage& img) -> bool {
        if (!g_vk->create_image(1, 1, 1, layers, VK_FORMAT_R8G8B8A8_UNORM, usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, img, depth, flags)) {
            return false;
        }
        std::lock_guard cmd_lock(g_vk_cmd_mtx);
        VkCommandBuffer cmd = g_vk->begin_one_time_commands();
        cmd_transition_image(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, img.array_layers,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkClearColorValue zero{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img.array_layers};
        vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                             1, &mb, 0, nullptr, 0, nullptr);
        g_vk->end_one_time_commands(cmd);
        img.current_layout = VK_IMAGE_LAYOUT_GENERAL;
        return true;
    };
    const VkImageUsageFlags kFbUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    VkImageView fb_cube_view = VK_NULL_HANDLE;
    if (make_fallback(1, 1, 0, kFbUsage, g_fallback_img)) {
        g_fallback_view = create_2d_array_view(
            g_fallback_img.image, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
    }
    if (make_fallback(2, 1, 0, kFbUsage, g_fallback_img3d)) {
        g_fallback_view3d = g_fallback_img3d.view;  // VK_IMAGE_VIEW_TYPE_3D
    }
    if (make_fallback(1, 6, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, g_fallback_imgcube)) {
        fb_cube_view = create_2d_array_view(g_fallback_imgcube.image, VK_FORMAT_R8G8B8A8_UNORM,
                                            VK_IMAGE_ASPECT_COLOR_BIT, 1, 6, 0, 0, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
        g_fallback_view_cube = fb_cube_view;
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 16.0f;
    vkCreateSampler(dev, &sci, nullptr, &g_fallback_sampler);
    VkSamplerCreateInfo cmp_sci = sci;
    cmp_sci.compareEnable = VK_TRUE;
    cmp_sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    vkCreateSampler(dev, &cmp_sci, nullptr, &g_fallback_cmp_sampler);

    // Depth-compare fallback: 1x1 single-layer D32 cleared to 1.0 (far plane: unregistered shadow maps
    // compare as unoccluded under LESS_OR_EQUAL) in a format that supports Dref sampling.
    if (g_max_bindless_depth > 0) {
        const VkFormat fb_depth_fmt =
            format_supports_depth_compare(VK_FORMAT_D32_SFLOAT) ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_D16_UNORM;
        if (g_vk->create_image(1, 1, 1, 1, fb_depth_fmt, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT, g_fallback_img_depth)) {
            {
                std::lock_guard cmd_lock(g_vk_cmd_mtx);
                VkCommandBuffer cmd = g_vk->begin_one_time_commands();
                cmd_transition_image(cmd, g_fallback_img_depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1,
                                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                VkClearDepthStencilValue far_depth{1.0f, 0};
                VkImageSubresourceRange rng{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                vkCmdClearDepthStencilImage(cmd, g_fallback_img_depth.image, VK_IMAGE_LAYOUT_GENERAL, &far_depth, 1, &rng);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                     1, &mb, 0, nullptr, 0, nullptr);
                g_vk->end_one_time_commands(cmd);
            }
            g_fallback_img_depth.current_layout = VK_IMAGE_LAYOUT_GENERAL;
            g_fallback_view_depth = create_2d_array_view(g_fallback_img_depth.image, fb_depth_fmt,
                                                         VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1);
        } else {
            CYP_LOGE(kTag, "Depth-compare fallback image (VkFormat %u) creation failed", static_cast<unsigned>(fb_depth_fmt));
        }
    }

    {
        struct FillSpec {
            uint32_t binding;
            VkDescriptorType type;
            uint32_t count;
            VkImageView view;
            VkSampler sampler;
        };
        const FillSpec specs[] = {
            {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxBindlessTextures, g_fallback_view, VK_NULL_HANDLE},
            {1, VK_DESCRIPTOR_TYPE_SAMPLER, kMaxBindlessSamplers, VK_NULL_HANDLE, g_fallback_sampler},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, g_max_bindless_storage, g_fallback_view, VK_NULL_HANDLE},
            {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_extra, g_fallback_view3d, VK_NULL_HANDLE},
            {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_extra, fb_cube_view, VK_NULL_HANDLE},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::min(g_max_bindless_storage, g_max_bindless_extra),
             g_fallback_view3d, VK_NULL_HANDLE},
            {6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_depth, g_fallback_view_depth, VK_NULL_HANDLE},
            {7, VK_DESCRIPTOR_TYPE_SAMPLER, kMaxBindlessSamplers, VK_NULL_HANDLE, g_fallback_cmp_sampler},
        };
        uint32_t filled = 0;
        for (const auto& sp : specs) {
            if (sp.count == 0 || (sp.view == VK_NULL_HANDLE && sp.sampler == VK_NULL_HANDLE)) {
                CYP_LOGW(kTag, "Bindless binding %u: no fallback descriptor (count=%u); unwritten slots stay undefined",
                         sp.binding, sp.count);
                continue;
            }
            VkDescriptorImageInfo info{};
            info.imageView = sp.view;
            info.sampler = sp.sampler;
            info.imageLayout = sp.view ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
            std::vector<VkDescriptorImageInfo> infos(sp.count, info);
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = g_bindless_set;
            w.dstBinding = sp.binding;
            w.dstArrayElement = 0;
            w.descriptorCount = sp.count;
            w.descriptorType = sp.type;
            w.pImageInfo = infos.data();
            vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
            filled += sp.count;
        }
        if (g_max_bindless_extra < kMaxBindlessTextures || g_max_bindless_storage < kMaxBindlessTextures) {
            CYP_LOGW(kTag, "Bindless 3D/cube/storage tables smaller than %u slots: shader slot masking does not cover them",
                     kMaxBindlessTextures);
        }
        CYP_LOGI(kTag, "Bindless fallback descriptors written: %u", filled);
    }

    run_driver_selftest();  // before the first translation: it decides how shaders split 64-bit addresses
    init_dynamic_topology();
    g_bindless_ready.store(true, std::memory_order_release);
    CYP_LOGI(kTag, "Bindless infra ready: args_ring_bda=0x%llx",
             static_cast<unsigned long long>(g_args_ring.device_address));
    return true;
}

// Writes the sampled descriptor (binding 0) and, for ShaderWrite textures, the storage descriptor
// (binding 2) at the same slot. `layout` is the texture's home layout (tex_home_layout()).
void register_bindless_texture_id(uint64_t gpu_id, VkImageView array_view,
                                  VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VkImageView storage_view = VK_NULL_HANDLE,
                                  uint32_t sampled_binding = 0) {
    if (!ensure_bindless_infra() || array_view == VK_NULL_HANDLE || gpu_id < 0x10000001ULL) return;
    uint32_t slot = static_cast<uint32_t>(gpu_id - 0x10000001ULL);
    const uint32_t table = sampled_binding == 0 ? kMaxBindlessTextures : g_max_bindless_extra;
    if (slot >= table) {
        CYP_LOGW(kTag, "bindless texture slot %u exceeds binding %u table (%u); texture unbound",
                 slot, sampled_binding, table);
        return;
    }
    std::lock_guard lock(g_bindless_mtx);
    VkDescriptorImageInfo di[2]{};
    di[0].imageView = array_view;
    di[0].imageLayout = layout;
    VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstSet = g_bindless_set;
    w[0].dstBinding = sampled_binding;
    w[0].dstArrayElement = slot;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &di[0];
    uint32_t count = 1;
    // 2D/2D-array storage -> binding 2; 3D storage -> binding 5.
    const uint32_t storage_binding = sampled_binding == 3 ? 5u : 2u;
    const uint32_t storage_table = sampled_binding == 3 ? std::min(g_max_bindless_storage, g_max_bindless_extra)
                                                        : g_max_bindless_storage;
    if (storage_view != VK_NULL_HANDLE) {
        if (slot < storage_table) {
            di[1].imageView = storage_view;
            di[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            w[1].dstSet = g_bindless_set;
            w[1].dstBinding = storage_binding;
            w[1].dstArrayElement = slot;
            w[1].descriptorCount = 1;
            w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[1].pImageInfo = &di[1];
            count = 2;
        } else {
            CYP_LOGW(kTag, "storage image slot %u exceeds binding %u table (%u); shader writes dropped",
                     slot, storage_binding, storage_table);
        }
    }
    vkUpdateDescriptorSets(g_vk->device(), count, w, 0, nullptr);
}

// Element layout of a texture-buffer pixel format as understood by the translated shaders
// (air_to_spirv kTexBufKind*): returns {bytes per element, kind}; kind 0 = unsupported.
std::pair<uint32_t, uint32_t> texture_buffer_layout(uint64_t mtl_fmt) {
    switch (mtl_fmt) {
        case 53: case 54: return {4, 1};   // R32Uint / R32Sint (raw 32-bit)
        case 55: return {4, 2};            // R32Float
        case 10: return {1, 3};            // R8Unorm
        case 13: case 14: return {1, 4};   // R8Uint / R8Sint
        case 70: return {4, 5};            // RGBA8Unorm
        case 73: case 74: return {4, 6};   // RGBA8Uint / RGBA8Sint
        case 20: return {2, 7};            // R16Unorm (seen in 0.1.13 logs: had no access path)
        case 23: case 24: return {2, 8};   // R16Uint / R16Sint (raw 16-bit)
        case 25: return {2, 9};            // R16Float
        default: break;
    }
    return {0, 0};
}

void probe_log_draw(CypMTLRenderCommandEncoder* enc, const char* what);  // frame probe (defined with cenc_dispatch)

// Publishes texture buffer `tex` (backed by GPU memory at `addr`, `bytes` long) in the table.
void register_texture_buffer(CypMTLTexture* tex, uint64_t addr, uint8_t* host, uint64_t bytes) {
    auto [bpp, kind] = texture_buffer_layout(tex->mtl_pixel_format);
    tex->tbuf_addr = addr;
    tex->tbuf_host = host;
    tex->tbuf_bytes = bytes;
    tex->tbuf_bpp = bpp;
    if (kind == 0) {
        CYP_LOGW(kTag, "Texture buffer format %s(%llu) has no shader access path: reads return 0, writes dropped",
                 mtl_pixel_format_name(tex->mtl_pixel_format), static_cast<unsigned long long>(tex->mtl_pixel_format));
    }
    const uint32_t slot = static_cast<uint32_t>(tex->gpu_id - 0x10000001ULL);
    if (!ensure_bindless_infra() || !g_tbuf_table.mapped || tex->gpu_id < 0x10000001ULL || slot >= kMaxBindlessTextures) {
        CYP_LOGW(kTag, "Texture buffer slot %u not published (table full or unavailable)", slot);
        return;
    }
    const uint64_t elems = (bpp && kind) ? std::min<uint64_t>(bytes / bpp, tex->width) : 0;
    TexBufEntry e{addr, static_cast<uint32_t>(std::min<uint64_t>(elems, 0xFFFFFFFFu)), bpp | (kind << 8)};
    std::memcpy(static_cast<uint8_t*>(g_tbuf_table.mapped) + sizeof(TexBufEntry) * slot, &e, sizeof(e));
    static std::atomic<uint32_t> s_logs{0};
    if (s_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
        CYP_LOGI(kTag, "Texture buffer id=0x%llx slot=%u %s x%llu elems at 0x%llx (%llu bytes, kind %u)",
                 static_cast<unsigned long long>(tex->gpu_id), slot, mtl_pixel_format_name(tex->mtl_pixel_format),
                 static_cast<unsigned long long>(elems), static_cast<unsigned long long>(addr),
                 static_cast<unsigned long long>(bytes), kind);
    }
}

// Binding 6 (depth-compare table) at the texture's slot. Only depth-aspect 2D-array views of formats with
// SAMPLED_IMAGE_DEPTH_COMPARISON qualify; other slots keep the D32 fallback, so sample_compare on a color
// texture or a stale handle reads "unoccluded" instead of faulting the GPU.
void register_bindless_depth_texture_id(uint64_t gpu_id, VkImageView array_view, VkFormat fmt,
                                        VkImageAspectFlags aspect, VkImageLayout layout) {
    if (array_view == VK_NULL_HANDLE || aspect != VK_IMAGE_ASPECT_DEPTH_BIT || gpu_id < 0x10000001ULL) return;
    if (!ensure_bindless_infra() || !format_supports_depth_compare(fmt)) return;
    const uint32_t slot = static_cast<uint32_t>(gpu_id - 0x10000001ULL);
    if (slot >= g_max_bindless_depth) {
        CYP_LOGW(kTag, "depth-compare slot %u exceeds binding 6 table (%u); shadow sampling reads the fallback",
                 slot, g_max_bindless_depth);
        return;
    }
    std::lock_guard lock(g_bindless_mtx);
    VkDescriptorImageInfo di{};
    di.imageView = array_view;
    di.imageLayout = layout;
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = g_bindless_set;
    w.dstBinding = 6;
    w.dstArrayElement = slot;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w.pImageInfo = &di;
    vkUpdateDescriptorSets(g_vk->device(), 1, &w, 0, nullptr);
    if (SlotDiag* d = slot_diag_locked(gpu_id)) d->depth_view = 1;
}

// `smp` -> binding 1, `cmp_smp` (compareEnable variant of the same MTLSamplerState) -> binding 7.
void register_bindless_sampler_id(uint64_t gpu_id, VkSampler smp, VkSampler cmp_smp) {
    if (!ensure_bindless_infra() || smp == VK_NULL_HANDLE || gpu_id < 0x20000001ULL) return;
    uint32_t slot = static_cast<uint32_t>(gpu_id - 0x20000001ULL);
    if (slot >= kMaxBindlessSamplers) {
        CYP_LOGW(kTag, "sampler slot %u exceeds bindless sampler table (%u); sampler unbound", slot, kMaxBindlessSamplers);
        return;
    }
    std::lock_guard lock(g_bindless_mtx);
    VkDescriptorImageInfo di[2]{};
    di[0].sampler = smp;
    di[1].sampler = cmp_smp;
    VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    for (uint32_t i = 0; i < 2; ++i) {
        w[i].dstSet = g_bindless_set;
        w[i].dstBinding = i == 0 ? 1u : 7u;
        w[i].dstArrayElement = slot;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        w[i].pImageInfo = &di[i];
    }
    vkUpdateDescriptorSets(g_vk->device(), cmp_smp != VK_NULL_HANDLE ? 2u : 1u, w, 0, nullptr);
}

// The args ring (StageArgs / setBytes data read by recorded draws and dispatches) is a list of chunks.
// It used to wrap onto itself unconditionally, overwriting argument tables of work still queued on the
// GPU (frames stay in flight for 0.2-10 s here): shaders then read garbage buffer addresses. A chunk the
// cursor leaves is reused only once its RetireTicket is ready; otherwise another chunk is allocated.
constexpr size_t kArgsMaxChunks = 16;  // 16 x 16 MiB
constexpr size_t kArgsSpareChunks = 2;  // idle chunks kept for the next burst before the surplus is freed
constexpr uint64_t kArgsTrimIdleFrames = 64;  // presents a chunk must have been out of use before it may be freed
void unregister_buffer_range(uint64_t base, uint64_t released_frame);  // with the resource lifetime code below
struct ArgsChunk {
    vk::VkAllocatedBuffer buf{};
    RetireTicket ticket{};
    bool retired = false;
};
std::vector<ArgsChunk> g_args_chunks;  // guarded by g_bindless_mtx; [0] is g_args_ring
size_t g_args_cur = 0;

// Caller holds g_bindless_mtx. Moves the cursor to a chunk the GPU no longer reads.
void args_ring_next_chunk() {
    if (g_args_chunks.empty()) g_args_chunks.push_back({g_args_ring, {}, false});
    g_args_chunks[g_args_cur].ticket = make_retire_ticket();
    g_args_chunks[g_args_cur].retired = true;
    size_t pick = SIZE_MAX;
    for (size_t i = 0; i < g_args_chunks.size(); ++i) {
        if (i != g_args_cur && g_args_chunks[i].retired && retire_ticket_ready(g_args_chunks[i].ticket)) {
            pick = i;
            break;
        }
    }
    if (pick == SIZE_MAX && g_args_chunks.size() < kArgsMaxChunks) {
        ArgsChunk c;
        if (g_vk->create_buffer(kArgsRingBytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, c.buf) &&
            c.buf.mapped && c.buf.device_address) {
            register_buffer_range(c.buf.device_address, c.buf.size,
                                  "args-ring chunk " + std::to_string(g_args_chunks.size()));
            g_args_chunks.push_back(c);
            pick = g_args_chunks.size() - 1;
            CYP_LOGI(kTag, "Args ring grew to %zu chunks (%llu MiB): earlier chunks are still in flight on the GPU",
                     g_args_chunks.size(), static_cast<unsigned long long>(g_args_chunks.size() * (kArgsRingBytes >> 20)));
        } else {
            g_vk->destroy_buffer(c.buf);
        }
    }
    if (pick == SIZE_MAX) {
        // Out of chunks: reuse the one retired longest ago (its data may still be read by queued work).
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < g_args_chunks.size(); ++i) {
            if (i != g_args_cur && g_args_chunks[i].ticket.submits < oldest) {
                oldest = g_args_chunks[i].ticket.submits;
                pick = i;
            }
        }
        if (pick == SIZE_MAX) pick = g_args_cur;
        static std::atomic<uint32_t> s_warn{0};
        const uint32_t n = s_warn.fetch_add(1, std::memory_order_relaxed);
        if (n < 8 || (n & (n - 1)) == 0) {
            CYP_LOGW(kTag, "Args ring: all %zu chunks in flight (x%u): IN-FLIGHT DATA MAY BE OVERWRITTEN",
                     g_args_chunks.size(), n + 1);
        }
    }
    g_args_chunks[pick].retired = false;
    g_args_cur = pick;
    g_args_ring_cursor = 0;

    // Trim. Chunks are added while the GPU is far behind (loading, pipeline compiles: log 222855 reached 11 chunks,
    // 176 MiB, although a frame fills about a quarter of one) and then stayed for the rest of the run. A chunk whose
    // ticket is ready is read by nothing any more: beyond kArgsSpareChunks of them, one is freed per chunk change.
    // Never chunk 0 (g_args_ring, the bindless set-up refers to it) and never the one just picked.
    // A candidate must also have been idle for kArgsTrimIdleFrames presents: alloc_args_ring copies into its chunk
    // after dropping the lock, and a freed chunk (unlike a reused one) would fault a writer that was still on it.
    const uint64_t presents = g_present_count.load(std::memory_order_relaxed);
    size_t ready = 0, victim = SIZE_MAX;
    for (size_t i = 1; i < g_args_chunks.size(); ++i) {
        if (i != g_args_cur && g_args_chunks[i].retired && retire_ticket_ready(g_args_chunks[i].ticket) &&
            presents >= g_args_chunks[i].ticket.present + kArgsTrimIdleFrames) {
            ++ready;
            victim = i;
        }
    }
    if (ready > kArgsSpareChunks && victim != SIZE_MAX) {
        unregister_buffer_range(g_args_chunks[victim].buf.device_address, g_present_count.load(std::memory_order_relaxed));
        g_vk->destroy_buffer(g_args_chunks[victim].buf);
        g_args_chunks.erase(g_args_chunks.begin() + static_cast<ptrdiff_t>(victim));
        if (g_args_cur > victim) --g_args_cur;
        static std::atomic<uint32_t> s_trims{0};
        const uint32_t n = s_trims.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 4 || (n & (n - 1)) == 0) {
            CYP_LOGI(kTag, "Args ring trimmed to %zu chunks (%llu MiB): the GPU caught up (x%u)", g_args_chunks.size(),
                     static_cast<unsigned long long>(g_args_chunks.size() * (kArgsRingBytes >> 20)), n);
        }
    }
}

uint64_t alloc_args_ring(const void* data, size_t size, VkBuffer* out_buf = nullptr, VkDeviceSize* out_off = nullptr) {
    if (!data || size == 0 || !ensure_bindless_infra() || !g_args_ring.mapped) return 0;
    VkDeviceSize aligned = (static_cast<VkDeviceSize>(size) + 63ULL) & ~63ULL;
    if (aligned > kArgsRingBytes) return 0;
    void* mapped = nullptr;
    VkBuffer buffer = VK_NULL_HANDLE;
    uint64_t bda = 0;
    VkDeviceSize off = 0;
    {
        // Only the reservation needs the lock: a chunk is reused only after its retire ticket completes, long
        // after this copy, and g_args_chunks may reallocate, so the chunk's fields are copied out here.
        std::lock_guard lock(g_bindless_mtx);
        if (g_args_chunks.empty()) g_args_chunks.push_back({g_args_ring, {}, false});
        if (g_args_ring_cursor + aligned > g_args_chunks[g_args_cur].buf.size) args_ring_next_chunk();
        const vk::VkAllocatedBuffer& chunk = g_args_chunks[g_args_cur].buf;
        off = g_args_ring_cursor;
        g_args_ring_cursor += aligned;
        mapped = chunk.mapped;
        buffer = chunk.buffer;
        bda = chunk.device_address;
    }
    std::memcpy(static_cast<uint8_t*>(mapped) + off, data, size);
    if (out_buf) *out_buf = buffer;
    if (out_off) *out_off = off;
    return bda + off;
}

// StageArgs tables are read by shaders WITHOUT the null-pointer guard (air_to_spirv emit_stage_args_load),
// so the push-constant address must never be 0: fall back to the zero-filled null buffer (all bindings
// read as nil / slot 0, the same result the guard produced before).
uint64_t alloc_stage_args(const StageArgs* args) {
    g_stat_stage_args_uploads.fetch_add(1, std::memory_order_relaxed);
    uint64_t bda = alloc_args_ring(args, sizeof(StageArgs));
    if (bda) return bda;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        CYP_LOGE(kTag, "StageArgs ring allocation failed; binding the null buffer (0x%llx) instead",
                 static_cast<unsigned long long>(g_null_bda));
    }
    return g_null_bda;
}

// --- Metal heaps: placement and aliasing (docs/optimization-audit-4.md, P6) -------------------------
// Up to 0.1.176 every resource made from an MTLHeap had its own VkDeviceMemory and makeAliasable did nothing, so the
// game's aliasing plan cost its full size: in log 204159 (M4) heap resources held 977 MiB against 772 MiB of heaps,
// 220.7 MiB of them in 146 resources the game had made aliasable and kept using (it builds the plan once: all 271
// makeAliasable calls came in the first seconds). Now a resource from an automatic heap (MTLHeapTypeAutomatic) is bound
// into memory blocks that heap owns:
// - blocks of up to kChunk (a smaller heap: its declared size; a larger resource: its own size), allocated when the
//   resource fits none of the heap's blocks of its memory type (the type it would get on its own);
// - first fit in the block's free list, at the resource's alignment and bufferImageGranularity;
// - makeAliasable gives the range back at once (Metal: later allocations from the heap may alias the resource). The
//   game orders GPU work on aliased resources itself, and the runtime's barriers are global memory barriers, not per
//   resource, so nothing in the runtime depends on two resources having different memory;
// - a released resource gives its range back when it is destroyed (after its RetireTicket: the GPU is done with it). A
//   block with nothing bound is freed once its heap is gone, or at once when it lies beyond the heap's declared size.
// A new buffer whose range overlaps a resource made aliasable but still alive is not zeroed: the memset / GPU fill
// would land before GPU work still using the old resource (Metal does not clear heap memory either).
// Placement heaps (explicit offsets) and sparse heaps keep one allocation per resource (the game makes neither).
// EXPERIMENTAL, off by default: 0.1.177 / 0.1.178 had it on and a run showed garbage on world textures (log 212245,
// docs/optimization-audit-4.md P6). Marker cyport_heap_placement turns placement on, the word "alias" in it also
// makeAliasable; the "Heap makeAliasable" / "Heap alias use" lines say what the game aliases with what.
namespace heapmem {

constexpr VkDeviceSize kChunk = 32ULL << 20;
constexpr VkDeviceSize kPage = 4096;

VkDeviceSize round_up(VkDeviceSize v, VkDeviceSize a) { return a > 1 ? (v + a - 1) / a * a : v; }

// What a placed resource is (the aliasing log): 'B' buffer (usage = MTLResourceOptions) or 'T' texture
// (usage = MTLTextureUsage).
struct Desc {
    char kind = '?';
    uint64_t fmt = 0, usage = 0;
    uint32_t w = 0, h = 0, mips = 0, layers = 0;
};
std::string desc_str(const Desc& d, VkDeviceSize size) {
    char b[160];
    if (d.kind == 'T') {
        std::snprintf(b, sizeof(b), "texture %s %ux%u mips %u layers %u usage 0x%llx (%.2f MiB)",
                      mtl_pixel_format_name(d.fmt), d.w, d.h, d.mips, d.layers,
                      static_cast<unsigned long long>(d.usage), static_cast<double>(size) / (1024.0 * 1024.0));
    } else if (d.kind == 'B') {
        std::snprintf(b, sizeof(b), "buffer options 0x%llx (%.2f MiB)", static_cast<unsigned long long>(d.usage),
                      static_cast<double>(size) / (1024.0 * 1024.0));
    } else {
        std::snprintf(b, sizeof(b), "resource (%.2f MiB)", static_cast<double>(size) / (1024.0 * 1024.0));
    }
    return b;
}
// The range of a resource made aliasable while it is still alive.
struct AliasRange {
    VkDeviceSize begin = 0, end = 0;
    Desc desc;
};

struct Block {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint32_t type = 0;
    VkDeviceSize size = 0;
    void* mapped = nullptr;
    bool overflow = false;  // beyond the heap's declared size: freed as soon as nothing is bound to it
    uint32_t bound = 0;     // Vulkan objects bound to it, aliasable ones included
    std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> length, coalesced
    std::vector<AliasRange> alias_live;         // aliasable resources still alive
};
struct Heap {
    VkDeviceSize declared = 0, chunk = 0, block_bytes = 0;
    bool dead = false;  // the game released the MTLHeap; resources made from it may live on
    std::vector<std::unique_ptr<Block>> blocks;
    // Diagnostics ("Heap memory per heap"): creation order, MTLStorageMode, resources alive, bytes of ranges they hold;
    // new blocks beyond the declared size because the heap's resources already filled it (Metal would have answered
    // nil) or although they did not (free space too fragmented, or another memory type).
    uint32_t id = 0;
    uint64_t storage = 0;
    uint32_t res = 0;
    VkDeviceSize held = 0, peak_held = 0;
    uint64_t over_full = 0, over_frag = 0;
};
// A placed resource. Owned by g_placed until take(), then by the release path until give_back().
struct Placed {
    std::shared_ptr<Heap> heap;
    Block* block = nullptr;
    VkDeviceSize off = 0, size = 0;
    bool returned = false;  // makeAliasable gave the range back
    Desc desc;
};
struct Stats {
    uint64_t heaps = 0;                                         // automatic heaps alive
    uint64_t live = 0, held_bytes = 0;                          // placed resources alive / bytes of ranges they hold
    uint64_t placed = 0, placed_bytes = 0;                      // over the run
    uint64_t blocks = 0, block_bytes = 0, free_bytes = 0, overflow_bytes = 0, blocks_freed = 0;
    uint64_t alias_ranges = 0, alias_bytes = 0;                 // ranges makeAliasable gave back (run)
    uint64_t over_alias = 0, over_alias_bytes = 0;              // placements over a live aliasable resource (run)
    uint64_t fb_heap = 0, fb_dedicated = 0, fb_alloc = 0, fb_map = 0, prefers_dedicated = 0, errors = 0;
};

std::atomic<bool> g_on{false};     // MetalDebugOptions::heap_placement (marker cyport_heap_placement)
std::atomic<bool> g_alias{false};  // MetalDebugOptions::heap_aliasing (the word "alias" in that marker)
std::atomic<bool> g_any{false};  // something was placed: the release path and makeAliasable look resources up
std::mutex g_mtx;                // guards everything below; taken after g_vk_cmd_mtx, never before it
std::unordered_map<const void*, std::shared_ptr<Heap>> g_heaps;  // automatic MTLHeaps the game holds
std::unordered_map<uint64_t, Placed> g_placed;                    // VkBuffer / VkImage handle -> its range
Stats g_st;
thread_local const void* t_heap = nullptr;  // the MTLHeap a resource is being made from (heap_new_buf / heap_new_tex)
thread_local bool t_over_alias = false;     // this thread's last placement overlaps a live aliasable resource
thread_local uint64_t t_last_handle = 0;    // ... its handle, and the aliasable resources it overlaps (log)
thread_local std::string t_over_what;

// Sets t_heap for the duration of a heap's newBuffer / newTexture call.
struct Scope {
    const void* prev;
    explicit Scope(const void* heap) : prev(t_heap) { t_heap = heap; }
    ~Scope() { t_heap = prev; }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;
};

uint64_t handle_of(VkBuffer b) { return reinterpret_cast<uint64_t>(b); }
uint64_t handle_of(VkImage i) { return reinterpret_cast<uint64_t>(i); }

bool take_range(Block& b, VkDeviceSize size, VkDeviceSize align, VkDeviceSize& off) {
    for (auto it = b.free.begin(); it != b.free.end(); ++it) {
        const VkDeviceSize s = it->first, end = it->first + it->second;
        const VkDeviceSize a = round_up(s, align);
        if (a >= end || end - a < size) continue;
        b.free.erase(it);
        if (a > s) b.free[s] = a - s;
        if (a + size < end) b.free[a + size] = end - (a + size);
        off = a;
        g_st.free_bytes -= size;
        return true;
    }
    return false;
}

void give_range(Block& b, VkDeviceSize off, VkDeviceSize size) {
    VkDeviceSize begin = off, end = off + size;
    auto next = b.free.lower_bound(off);
    const bool overlaps_next = next != b.free.end() && next->first < end;
    const bool overlaps_prev = next != b.free.begin() && std::prev(next)->first + std::prev(next)->second > begin;
    if (overlaps_next || overlaps_prev || end > b.size) {
        if (g_st.errors++ < 8) {
            CYP_LOGE(kTag, "Heap memory: range +0x%llx (%llu B) of a %llu B block is already free; left as it is",
                     static_cast<unsigned long long>(off), static_cast<unsigned long long>(size),
                     static_cast<unsigned long long>(b.size));
        }
        return;
    }
    if (next != b.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == begin) {
            begin = prev->first;
            b.free.erase(prev);
        }
    }
    if (next != b.free.end() && next->first == end) {
        end = next->first + next->second;
        b.free.erase(next);
    }
    b.free[begin] = end - begin;
    g_st.free_bytes += size;
}

void free_block(Heap& h, Block* b) {
    VkDeviceSize free_sum = 0;
    for (const auto& [o, l] : b->free) free_sum += l;
    if (free_sum != b->size && g_st.errors++ < 8) {
        CYP_LOGE(kTag, "Heap memory: block of %llu B freed with %llu B in its free list (%zu ranges)",
                 static_cast<unsigned long long>(b->size), static_cast<unsigned long long>(free_sum), b->free.size());
    }
    g_st.free_bytes -= std::min<uint64_t>(g_st.free_bytes, free_sum);
    g_vk->free_block(b->mem, b->size, b->mapped != nullptr);
    if (g_st.blocks) --g_st.blocks;
    g_st.block_bytes -= std::min<uint64_t>(g_st.block_bytes, b->size);
    if (b->overflow) g_st.overflow_bytes -= std::min<uint64_t>(g_st.overflow_bytes, b->size);
    ++g_st.blocks_freed;
    h.block_bytes -= std::min<VkDeviceSize>(h.block_bytes, b->size);
    for (size_t i = 0; i < h.blocks.size(); ++i) {
        if (h.blocks[i].get() == b) {
            h.blocks.erase(h.blocks.begin() + static_cast<std::ptrdiff_t>(i));
            break;
        }
    }
}

// Frees `b` when nothing is bound to it and it no longer counts as the heap's reserved memory.
void drop_block_if_idle(Heap& h, Block* b) {
    if (b->bound == 0 && (h.dead || b->overflow)) free_block(h, b);
}

void unplace_locked(Placed& p) {
    if (!p.block) return;
    Block& b = *p.block;
    if (p.heap->res) --p.heap->res;
    if (!p.returned) {
        give_range(b, p.off, p.size);
        g_st.held_bytes -= std::min<uint64_t>(g_st.held_bytes, p.size);
        p.heap->held -= std::min<VkDeviceSize>(p.heap->held, p.size);
    } else {
        auto& al = b.alias_live;
        for (size_t i = 0; i < al.size(); ++i) {
            if (al[i].begin == p.off && al[i].end == p.off + p.size) {
                al[i] = al.back();
                al.pop_back();
                break;
            }
        }
    }
    if (g_st.live) --g_st.live;
    if (b.bound) --b.bound;
    drop_block_if_idle(*p.heap, p.block);
    p.block = nullptr;
    p.heap.reset();
}

// MemoryPlacer::place (ctx = the MTLHeap).
bool place(void* ctx, const vk::MemoryPlaceRequest& r, vk::MemoryPlacement& out) {
    std::lock_guard lk(g_mtx);
    t_over_alias = false;
    auto hit = g_heaps.find(ctx);
    if (hit == g_heaps.end()) {
        ++g_st.fb_heap;  // not an automatic heap, or placement is off
        return false;
    }
    if (r.requires_dedicated) {
        ++g_st.fb_dedicated;
        return false;
    }
    if (r.prefers_dedicated) ++g_st.prefers_dedicated;
    const std::shared_ptr<Heap> hp = hit->second;
    Heap& h = *hp;
    const VkDeviceSize gran = g_vk->buffer_image_granularity();
    const VkDeviceSize align = std::max<VkDeviceSize>(std::max<VkDeviceSize>(1, r.req.alignment), gran);
    const VkDeviceSize size = round_up(std::max<VkDeviceSize>(1, r.req.size), gran);
    Block* blk = nullptr;
    VkDeviceSize off = 0;
    for (auto& b : h.blocks) {
        if (b->type == r.mem_type && take_range(*b, size, align, off)) {
            blk = b.get();
            break;
        }
    }
    if (!blk) {
        // The rest of the declared size in chunks; a resource larger than that gets a block of its own size.
        const VkDeviceSize remain = h.declared > h.block_bytes ? h.declared - h.block_bytes : 0;
        const VkDeviceSize bsize = std::max(std::min(h.chunk, remain), round_up(size, kPage));
        auto nb = std::make_unique<Block>();
        if (!g_vk->allocate_block(bsize, r.mem_type, nb->mem)) {
            ++g_st.fb_alloc;
            return false;
        }
        nb->type = r.mem_type;
        nb->size = bsize;
        nb->overflow = h.block_bytes + bsize > h.declared;
        if (nb->overflow) ++(h.held + size > h.declared ? h.over_full : h.over_frag);
        nb->free[0] = bsize;
        h.block_bytes += bsize;
        ++g_st.blocks;
        g_st.block_bytes += bsize;
        g_st.free_bytes += bsize;
        if (nb->overflow) g_st.overflow_bytes += bsize;
        blk = nb.get();
        h.blocks.push_back(std::move(nb));
        take_range(*blk, size, align, off);  // offset 0 of an empty block: always fits
    }
    if (r.need_map && !blk->mapped) {
        blk->mapped = g_vk->map_block(blk->mem, blk->size);
        if (!blk->mapped) {
            give_range(*blk, off, size);
            ++g_st.fb_map;
            drop_block_if_idle(h, blk);
            return false;
        }
    }
    ++blk->bound;
    bool over_alias = false;
    t_over_what.clear();
    for (const AliasRange& a : blk->alias_live) {
        if (off < a.end && a.begin < off + size) {
            if (over_alias) t_over_what += "; ";
            over_alias = true;
            if (t_over_what.size() < 600) {
                t_over_what += desc_str(a.desc, a.end - a.begin);
                char o[48];
                std::snprintf(o, sizeof(o), " at +0x%llx", static_cast<unsigned long long>(a.begin));
                t_over_what += o;
            }
        }
    }
    if (over_alias) {
        ++g_st.over_alias;
        g_st.over_alias_bytes += size;
    }
    t_over_alias = over_alias;
    t_last_handle = r.handle;
    auto [it, inserted] = g_placed.try_emplace(r.handle);
    if (!inserted) {
        // A handle still in the table belongs to an object destroyed without take(): give its range back first.
        if (g_st.errors++ < 8) {
            CYP_LOGE(kTag, "Heap memory: handle 0x%llx placed again while still listed (destroyed without release)",
                     static_cast<unsigned long long>(r.handle));
        }
        unplace_locked(it->second);
    }
    it->second = Placed{hp, blk, off, size, false};
    ++h.res;
    h.held += size;
    h.peak_held = std::max(h.peak_held, h.held);
    ++g_st.live;
    g_st.held_bytes += size;
    ++g_st.placed;
    g_st.placed_bytes += size;
    g_any.store(true, std::memory_order_relaxed);
    out.memory = blk->mem;
    out.offset = off;
    out.mapped = blk->mapped ? static_cast<uint8_t*>(blk->mapped) + off : nullptr;
    return true;
}

// MemoryPlacer::cancel: the object could not be completed after place().
void cancel(void*, uint64_t handle) {
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return;
    Placed p = std::move(it->second);
    g_placed.erase(it);
    unplace_locked(p);
}

// Before a released buffer / image is destroyed: its placement leaves the table (the handle value may be reused by
// another thread as soon as the object is gone). Empty (block == nullptr) when it was not placed.
Placed take(uint64_t handle) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return {};
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return {};
    Placed p = std::move(it->second);
    g_placed.erase(it);
    return p;
}

// After it was destroyed: its range (unless makeAliasable gave it back already) and its hold on the block.
void give_back(Placed& p) {
    if (!p.block) return;
    std::lock_guard lk(g_mtx);
    unplace_locked(p);
}

// After a heap resource was created: what it is (the aliasing log). Logs a placement over live aliasable resources.
void note_desc(uint64_t handle, const Desc& d) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return;
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return;
    it->second.desc = d;
    if (handle != t_last_handle || !t_over_alias) return;
    static uint32_t s_logged = 0;
    if (s_logged >= 400) return;
    ++s_logged;
    const Placed& p = it->second;
    CYP_LOGI(kTag, "Heap alias use #%u: heap %u (%.2f MiB) +0x%llx: new %s over %s", s_logged, p.heap->id,
             static_cast<double>(p.heap->declared) / (1024.0 * 1024.0), static_cast<unsigned long long>(p.off),
             desc_str(d, p.size).c_str(), t_over_what.c_str());
}

// -[MTLResource makeAliasable]: false = the resource was not placed or aliasing is off (nothing to give back).
bool make_aliasable(uint64_t handle) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return false;
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return false;
    Placed& p = it->second;
    if (p.returned) return true;
    {
        static uint32_t s_logged = 0;
        if (s_logged < 400) {
            ++s_logged;
            CYP_LOGI(kTag, "Heap makeAliasable #%u: heap %u (%.2f MiB, %u resources, %.2f MiB held) +0x%llx: %s%s",
                     s_logged, p.heap->id, static_cast<double>(p.heap->declared) / (1024.0 * 1024.0), p.heap->res,
                     static_cast<double>(p.heap->held) / (1024.0 * 1024.0), static_cast<unsigned long long>(p.off),
                     desc_str(p.desc, p.size).c_str(),
                     g_alias.load(std::memory_order_relaxed) ? "" : " (aliasing off: memory kept)");
        }
    }
    if (!g_alias.load(std::memory_order_relaxed)) return false;
    p.returned = true;
    give_range(*p.block, p.off, p.size);
    p.block->alias_live.push_back(AliasRange{p.off, p.off + p.size, p.desc});
    g_st.held_bytes -= std::min<uint64_t>(g_st.held_bytes, p.size);
    p.heap->held -= std::min<VkDeviceSize>(p.heap->held, p.size);
    ++g_st.alias_ranges;
    g_st.alias_bytes += p.size;
    return true;
}

bool is_aliasable(uint64_t handle) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return false;
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    return it != g_placed.end() && it->second.returned;
}

void heap_gone_locked(std::unordered_map<const void*, std::shared_ptr<Heap>>::iterator it) {
    std::shared_ptr<Heap> h = std::move(it->second);
    g_heaps.erase(it);
    if (g_st.heaps) --g_st.heaps;
    h->dead = true;
    // Blocks nothing is bound to go now; the others when their last resource does (each Placed keeps the Heap).
    std::vector<Block*> idle;
    for (auto& b : h->blocks) {
        if (b->bound == 0) idle.push_back(b.get());
    }
    for (Block* b : idle) free_block(*h, b);
}

// -[MTLDevice newHeapWithDescriptor:] (type: MTLHeapType, 0 = automatic; storage: MTLStorageMode).
void heap_created(const void* heap, uint64_t type, uint64_t size, uint64_t storage) {
    static uint32_t s_next_id = 0;
    std::lock_guard lk(g_mtx);
    if (auto it = g_heaps.find(heap); it != g_heaps.end()) heap_gone_locked(it);  // address of a released heap
    ++s_next_id;
    if (!g_on.load(std::memory_order_relaxed) || type != 0 || size == 0) return;
    auto h = std::make_shared<Heap>();
    h->declared = size;
    h->chunk = std::max<VkDeviceSize>(kPage, std::min<VkDeviceSize>(kChunk, round_up(size, kPage)));
    h->id = s_next_id;
    h->storage = storage;
    g_heaps.emplace(heap, std::move(h));
    ++g_st.heaps;
}

// The heap object's destructor (the game released it).
void heap_gone(const void* heap) {
    std::lock_guard lk(g_mtx);
    if (auto it = g_heaps.find(heap); it != g_heaps.end()) heap_gone_locked(it);
}

// "Heap memory per heap", every 6th window (~1 min): the live automatic heaps grouped by declared size, so it shows
// where block memory goes beyond what the resources hold (fragmentation, memory types) and which heaps the game
// fills past their declared size (a Metal heap would answer nil there; this one never refuses).
void log_per_heap() {
    static uint32_t s_calls = 0;
    if (s_calls++ % 6 != 0) return;
    struct Cls {
        uint32_t heaps = 0, res = 0, blocks = 0, over_blocks = 0;
        uint64_t storages = 0;  // bit per MTLStorageMode
        uint32_t types = 0;     // bit per memory type of the blocks
        VkDeviceSize held = 0, peak = 0, block_bytes = 0, over_bytes = 0, free = 0, max_free = 0;
        uint64_t over_full = 0, over_frag = 0;
    };
    std::map<VkDeviceSize, Cls> by_size;  // declared size -> class
    {
        std::lock_guard lk(g_mtx);
        for (const auto& [ptr, hp] : g_heaps) {
            const Heap& h = *hp;
            Cls& c = by_size[h.declared];
            ++c.heaps;
            c.res += h.res;
            c.storages |= 1ULL << std::min<uint64_t>(h.storage, 63);
            c.held += h.held;
            c.peak += h.peak_held;
            c.over_full += h.over_full;
            c.over_frag += h.over_frag;
            for (const auto& b : h.blocks) {
                ++c.blocks;
                c.types |= 1u << std::min<uint32_t>(b->type, 31);
                c.block_bytes += b->size;
                if (b->overflow) {
                    ++c.over_blocks;
                    c.over_bytes += b->size;
                }
                for (const auto& [o, l] : b->free) {
                    c.free += l;
                    c.max_free = std::max(c.max_free, l);
                }
            }
        }
    }
    if (by_size.empty()) return;
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    std::string line;
    size_t part = 0;
    auto flush = [&](bool last) {
        if (line.empty() || (!last && line.size() < 1500)) return;
        CYP_LOGI(kTag, "Heap memory per heap (%zu)%s", ++part, line.c_str());
        line.clear();
    };
    for (auto it = by_size.rbegin(); it != by_size.rend(); ++it) {
        const Cls& c = it->second;
        char b[400];
        std::snprintf(b, sizeof(b),
                      " | %.2f MiB x%u st 0x%llx: res %u, held %.1f (peak sum %.1f), blocks %u %.1f MiB types 0x%x (beyond "
                      "declared %u %.1f MiB: %llu full / %llu fragmented), free %.1f (largest %.2f)",
                      mib(it->first), c.heaps, static_cast<unsigned long long>(c.storages), c.res, mib(c.held),
                      mib(c.peak), c.blocks, mib(c.block_bytes), c.types, c.over_blocks, mib(c.over_bytes),
                      static_cast<unsigned long long>(c.over_full), static_cast<unsigned long long>(c.over_frag),
                      mib(c.free), mib(c.max_free));
        line += b;
        flush(false);
    }
    flush(true);
}

// "Heap memory" line, every ~10 s next to "Heaps (M4)".
void log_stats(double secs) {
    Stats s;
    {
        std::lock_guard lk(g_mtx);
        s = g_st;
    }
    if (s.placed == 0 && s.fb_heap == 0 && s.blocks == 0) return;
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    const std::string errors = s.errors ? " | ERRORS " + std::to_string(s.errors) + " (see the first ones above)" : "";
    CYP_LOGI(kTag,
             "Heap memory %.1fs: placement %s, %llu automatic heaps | %llu blocks %.1f MiB (%.1f MiB beyond the heaps' "
             "declared sizes), free inside them %.1f MiB | placed resources alive %llu holding %.1f MiB | run: %llu "
             "placed (%.1f MiB), makeAliasable gave back %llu ranges (%.1f MiB), %llu placed over a still-alive "
             "aliasable resource (%.1f MiB), %llu blocks freed | own allocation instead: %llu not from an automatic "
             "heap or placement off, %llu dedicated required, %llu block allocation failed, %llu map failed (driver "
             "prefers dedicated %llu x)%s",
             secs,
             !g_on.load(std::memory_order_relaxed) ? "off"
             : g_alias.load(std::memory_order_relaxed) ? "on, aliasing on" : "on, aliasing off",
             static_cast<unsigned long long>(s.heaps),
             static_cast<unsigned long long>(s.blocks), mib(s.block_bytes), mib(s.overflow_bytes), mib(s.free_bytes),
             static_cast<unsigned long long>(s.live), mib(s.held_bytes), static_cast<unsigned long long>(s.placed),
             mib(s.placed_bytes), static_cast<unsigned long long>(s.alias_ranges), mib(s.alias_bytes),
             static_cast<unsigned long long>(s.over_alias), mib(s.over_alias_bytes),
             static_cast<unsigned long long>(s.blocks_freed), static_cast<unsigned long long>(s.fb_heap),
             static_cast<unsigned long long>(s.fb_dedicated), static_cast<unsigned long long>(s.fb_alloc),
             static_cast<unsigned long long>(s.fb_map), static_cast<unsigned long long>(s.prefers_dedicated),
             errors.c_str());
    log_per_heap();
}

}  // namespace heapmem

VkCommandBuffer init_cmd_locked();

// --- Texture memory pool (docs/optimization-audit-5.md P10) ---------------------------------------
// Log 224602 (M9 lines): while the world streams in, the game creates bursts of 1-2 MiB textures on 4-5 worker
// threads at once, and each one's own vkAllocateMemory took 4-27 ms instead of < 0.5 ms (frames of 150 ms with
// 120-181 ms of allocation inside). Now such textures share memory blocks:
// - which: not from an MTLHeap (heapmem has those), no RenderTarget / ShaderWrite / ShaderAtomic usage (render
//   targets and storage images keep their own allocation: rare, large, and where compression state matters), memory
//   requirement up to kMaxSize, the driver does not require a dedicated allocation;
// - blocks of kBlock per memory type, first fit at the image's alignment (only optimal-tiling images live in them, so
//   bufferImageGranularity does not apply);
// - each block has a VkBuffer over all of it, used only to zero ranges. New device memory is zero, and textures the
//   game reads before writing all of them (mip levels not streamed in yet) showed black, not stale data. A range
//   given back by a destroyed texture (after its RetireTicket: GPU done) is filled with zeros in the init batch at
//   once, which runs before any later work that could use a new texture placed there (its transition out of
//   UNDEFINED is recorded behind that batch's barrier), so a placed texture also starts on zeros (P6's garbage came
//   from reused memory that was not zeroed);
// - an empty block is freed after it stayed empty for kIdlePresents presents (its zeroing work is done by then), one
//   spare empty block per memory type is kept for the next burst.
// "Texture memory (P10)" line every ~10 s; the marker cyport_no_texture_pool turns the pool off.
namespace texmem {

constexpr VkDeviceSize kBlock = 32ULL << 20;
constexpr VkDeviceSize kMaxSize = 4ULL << 20;
constexpr uint64_t kIdlePresents = 300;

VkDeviceSize round_up(VkDeviceSize v, VkDeviceSize a) { return a > 1 ? (v + a - 1) / a * a : v; }

struct Block {
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkBuffer zero_buf = VK_NULL_HANDLE;  // whole block, TRANSFER_DST: vkCmdFillBuffer of freed ranges
    uint32_t type = 0;
    uint32_t bound = 0;           // textures placed in it
    uint64_t empty_since = 0;     // g_present_count when `bound` last fell to 0
    std::map<VkDeviceSize, VkDeviceSize> free;  // offset -> length, coalesced
};
struct Placed {
    Block* block = nullptr;
    VkDeviceSize off = 0, size = 0;
};
struct Stats {
    uint64_t blocks = 0, block_bytes = 0, held_bytes = 0, live = 0;
    uint64_t placed = 0, placed_bytes = 0, zeroed = 0, zeroed_bytes = 0, blocks_made = 0, blocks_freed = 0;
    uint64_t fb_size = 0, fb_dedicated = 0, fb_alloc = 0, fb_zero_buf = 0, prefers_dedicated = 0, errors = 0;
};

std::atomic<bool> g_on{true};    // MetalDebugOptions::texture_pool (off: marker cyport_no_texture_pool)
std::atomic<bool> g_any{false};  // something was placed: the release path looks textures up
std::atomic<uint32_t> g_no_zero_types{0};  // memory types a zeroing buffer cannot be bound to (not pooled)
std::mutex g_mtx;  // guards everything below; taken after g_vk_cmd_mtx, never before it
std::vector<std::unique_ptr<Block>> g_blocks;
std::unordered_map<uint64_t, Placed> g_placed;  // VkImage handle -> its range
Stats g_st;

bool take_range(Block& b, VkDeviceSize size, VkDeviceSize align, VkDeviceSize& off) {
    for (auto it = b.free.begin(); it != b.free.end(); ++it) {
        const VkDeviceSize s = it->first, end = it->first + it->second;
        const VkDeviceSize a = round_up(s, align);
        if (a >= end || end - a < size) continue;
        b.free.erase(it);
        if (a > s) b.free[s] = a - s;
        if (a + size < end) b.free[a + size] = end - (a + size);
        off = a;
        return true;
    }
    return false;
}

void give_range(Block& b, VkDeviceSize off, VkDeviceSize size) {
    VkDeviceSize begin = off, end = off + size;
    auto next = b.free.lower_bound(off);
    const bool overlaps_next = next != b.free.end() && next->first < end;
    const bool overlaps_prev = next != b.free.begin() && std::prev(next)->first + std::prev(next)->second > begin;
    if (overlaps_next || overlaps_prev || end > kBlock) {
        if (g_st.errors++ < 8) {
            CYP_LOGE(kTag, "Texture memory: range +0x%llx (%llu B) is already free; left as it is",
                     static_cast<unsigned long long>(off), static_cast<unsigned long long>(size));
        }
        return;
    }
    if (next != b.free.begin()) {
        auto prev = std::prev(next);
        if (prev->first + prev->second == begin) {
            begin = prev->first;
            b.free.erase(prev);
        }
    }
    if (next != b.free.end() && next->first == end) {
        end = next->first + next->second;
        b.free.erase(next);
    }
    b.free[begin] = end - begin;
}

// Caller holds g_mtx.
bool place_locked(const vk::MemoryPlaceRequest& r, VkDeviceSize size, VkDeviceSize align, vk::MemoryPlacement& out) {
    for (auto& b : g_blocks) {
        VkDeviceSize off = 0;
        if (b->type != r.mem_type || !take_range(*b, size, align, off)) continue;
        ++b->bound;
        g_placed[r.handle] = Placed{b.get(), off, size};
        ++g_st.live;
        g_st.held_bytes += size;
        ++g_st.placed;
        g_st.placed_bytes += size;
        g_any.store(true, std::memory_order_relaxed);
        out.memory = b->mem;
        out.offset = off;
        out.mapped = nullptr;
        return true;
    }
    return false;
}

// A new block of memory type `type` with its zeroing buffer (outside g_mtx: the allocation can take tens of ms).
std::unique_ptr<Block> make_block(uint32_t type) {
    auto b = std::make_unique<Block>();
    b->type = type;
    if (!g_vk->allocate_block(kBlock, type, b->mem)) return nullptr;
    VkDevice dev = g_vk->device();
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = kBlock;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkMemoryRequirements req{};
    bool ok = vkCreateBuffer(dev, &bci, nullptr, &b->zero_buf) == VK_SUCCESS;
    if (ok) {
        vkGetBufferMemoryRequirements(dev, b->zero_buf, &req);
        ok = (req.memoryTypeBits & (1u << type)) && req.size <= kBlock &&
             vkBindBufferMemory(dev, b->zero_buf, b->mem, 0) == VK_SUCCESS;
    }
    if (!ok) {
        CYP_LOGW(kTag, "Texture memory: no zeroing buffer on memory type %u (bits 0x%x, size %llu): textures of that "
                 "type keep their own allocation", type, req.memoryTypeBits, static_cast<unsigned long long>(req.size));
        g_no_zero_types.fetch_or(1u << std::min<uint32_t>(type, 31), std::memory_order_relaxed);
        if (b->zero_buf != VK_NULL_HANDLE) vkDestroyBuffer(dev, b->zero_buf, nullptr);
        g_vk->free_block(b->mem, kBlock, false);
        return nullptr;
    }
    b->free[0] = kBlock;
    return b;
}

// MemoryPlacer::place for a texture create_image makes (ctx unused).
bool place(void*, const vk::MemoryPlaceRequest& r, vk::MemoryPlacement& out) {
    if (r.is_buffer || r.mem_type >= 32) return false;
    const VkDeviceSize size = round_up(std::max<VkDeviceSize>(4, r.req.size), 4);
    const VkDeviceSize align = std::max<VkDeviceSize>(4, r.req.alignment);
    if (r.requires_dedicated || size > kMaxSize || (g_no_zero_types.load(std::memory_order_relaxed) >> r.mem_type) & 1u) {
        std::lock_guard lk(g_mtx);
        ++(r.requires_dedicated ? g_st.fb_dedicated : size > kMaxSize ? g_st.fb_size : g_st.fb_zero_buf);
        return false;
    }
    {
        std::lock_guard lk(g_mtx);
        if (r.prefers_dedicated) ++g_st.prefers_dedicated;
        if (place_locked(r, size, align, out)) return true;
    }
    std::unique_ptr<Block> nb = make_block(r.mem_type);
    std::lock_guard lk(g_mtx);
    if (!nb) {
        ++g_st.fb_alloc;
        return false;
    }
    ++g_st.blocks;
    ++g_st.blocks_made;
    g_st.block_bytes += kBlock;
    g_blocks.push_back(std::move(nb));
    // Another thread's texture may have taken part of it meanwhile; a fresh block always fits one texture.
    if (place_locked(r, size, align, out)) return true;
    ++g_st.fb_alloc;
    return false;
}

void unplace_locked(const Placed& p) {
    Block& b = *p.block;
    give_range(b, p.off, p.size);
    g_st.held_bytes -= std::min<uint64_t>(g_st.held_bytes, p.size);
    if (g_st.live) --g_st.live;
    if (b.bound && --b.bound == 0) b.empty_since = g_present_count.load(std::memory_order_relaxed);
}

// MemoryPlacer::cancel: the image could not be completed after place() (the GPU never saw its range).
void cancel(void*, uint64_t handle) {
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return;
    const Placed p = it->second;
    g_placed.erase(it);
    unplace_locked(p);
}

// Before a released image is destroyed: its placement leaves the table (the handle may be reused right after).
Placed take(uint64_t handle) {
    if (!handle || !g_any.load(std::memory_order_relaxed)) return {};
    std::lock_guard lk(g_mtx);
    auto it = g_placed.find(handle);
    if (it == g_placed.end()) return {};
    const Placed p = it->second;
    g_placed.erase(it);
    return p;
}

// After it was destroyed (its GPU work is done): zero the range in the init batch, then hand it out again. Caller
// holds g_vk_cmd_mtx (reap_released_resources).
void give_back_locked(const Placed& p) {
    if (!p.block) return;
    std::lock_guard lk(g_mtx);
    vkCmdFillBuffer(init_cmd_locked(), p.block->zero_buf, p.off, p.size, 0);
    ++g_st.zeroed;
    g_st.zeroed_bytes += p.size;
    unplace_locked(p);
}

// Frees blocks that stayed empty for kIdlePresents presents, keeping one spare empty block per memory type. Called
// with the "Texture memory" line (presenting thread).
void free_idle_blocks() {
    const uint64_t now = g_present_count.load(std::memory_order_relaxed);
    std::vector<std::unique_ptr<Block>> gone;
    {
        std::lock_guard lk(g_mtx);
        uint32_t spare_kept = 0;  // bit per memory type
        for (auto& b : g_blocks) {
            if (b->bound != 0) continue;
            const uint32_t bit = 1u << std::min<uint32_t>(b->type, 31);
            if (!(spare_kept & bit) || now < b->empty_since + kIdlePresents) {
                spare_kept |= bit;  // the first empty block of a type stays; so do recently emptied ones
                continue;
            }
            gone.push_back(std::move(b));
        }
        std::erase(g_blocks, nullptr);
        g_st.blocks -= std::min<uint64_t>(g_st.blocks, gone.size());
        g_st.block_bytes -= std::min<uint64_t>(g_st.block_bytes, gone.size() * kBlock);
        g_st.blocks_freed += gone.size();
    }
    for (auto& b : gone) {
        vkDestroyBuffer(g_vk->device(), b->zero_buf, nullptr);
        g_vk->free_block(b->mem, kBlock, false);
    }
}

// "Texture memory (P10)" line, every ~10 s next to "Frame pacing".
void log_stats(double secs) {
    if (!g_vk) return;
    free_idle_blocks();
    Stats s;
    VkDeviceSize free_bytes = 0, largest = 0;
    size_t empty = 0;
    {
        std::lock_guard lk(g_mtx);
        s = g_st;
        for (const auto& b : g_blocks) {
            if (b->bound == 0) ++empty;
            for (const auto& [o, l] : b->free) {
                free_bytes += l;
                largest = std::max(largest, l);
            }
        }
    }
    if (s.placed == 0 && s.fb_size == 0 && s.fb_dedicated == 0 && s.fb_alloc == 0) return;
    static Stats prev;
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    const std::string errors = s.errors ? " | ERRORS " + std::to_string(s.errors) + " (see the first ones above)" : "";
    CYP_LOGI(kTag,
             "Texture memory (P10) %.1fs: pool %s | %llu blocks %.0f MiB (%zu empty), free inside %.1f MiB (largest "
             "%.2f MiB) | placed textures alive %llu holding %.1f MiB | window: placed %llu (%.1f MiB), ranges zeroed "
             "%llu (%.1f MiB), blocks made %llu, freed %llu | own allocation instead (run): %llu over %llu MiB, %llu "
             "dedicated required, %llu block allocation failed, %llu no zeroing buffer (driver prefers dedicated "
             "%llu x)%s",
             secs, g_on.load(std::memory_order_relaxed) ? "on" : "off", static_cast<unsigned long long>(s.blocks),
             mib(s.block_bytes), empty, mib(free_bytes), mib(largest), static_cast<unsigned long long>(s.live),
             mib(s.held_bytes), static_cast<unsigned long long>(s.placed - prev.placed),
             mib(s.placed_bytes - prev.placed_bytes), static_cast<unsigned long long>(s.zeroed - prev.zeroed),
             mib(s.zeroed_bytes - prev.zeroed_bytes), static_cast<unsigned long long>(s.blocks_made - prev.blocks_made),
             static_cast<unsigned long long>(s.blocks_freed - prev.blocks_freed),
             static_cast<unsigned long long>(s.fb_size), static_cast<unsigned long long>(kMaxSize >> 20),
             static_cast<unsigned long long>(s.fb_dedicated), static_cast<unsigned long long>(s.fb_alloc),
             static_cast<unsigned long long>(s.fb_zero_buf), static_cast<unsigned long long>(s.prefers_dedicated),
             errors.c_str());
    prev = s;
}

}  // namespace texmem

// --- Resource lifetime ----------------------------------------------------------------------------
// MTLBuffer / MTLTexture wrappers used to free only their host struct when the game released them:
// every VkBuffer / VkImage / VkDeviceMemory leaked, and texture gpuResourceIDs (= bindless slots) grew
// without bound, so after 8192 textures+views new ones aliased old slots (shaders mask the slot index).
// Now the wrappers' dtors queue their Vulkan objects here; reap_released_resources() destroys them once
// their RetireTicket is ready and returns texture slots (re-pointed at the fallback descriptors) to a
// free list. Views copy each other's VkImage/VkImageView handles, so an image and EVERY view created on
// it are destroyed together, when the last texture referencing the image is released.
struct ImageOwner {
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize alloc_bytes = 0;  // size of `memory`, returned to VkContext's statistics with it
    uint32_t refs = 0;
    std::vector<VkImageView> views;
};
struct DeferredRelease {
    RetireTicket ticket{};
    vk::VkAllocatedBuffer buf{};
    VkAccelerationStructureKHR accel = VK_NULL_HANDLE;  // lives in `buf` (metal_runtime_raytracing.inl)
    VkImage image = VK_NULL_HANDLE;
    ImageOwner owner{};
    uint32_t slot = UINT32_MAX;
    std::vector<VkPipeline> pipelines;  // of a released render / compute PSO (its variants included)
};
std::mutex g_release_mtx;  // guards everything below
std::unordered_map<VkImage, ImageOwner> g_image_owners;
std::vector<DeferredRelease> g_releases;
std::vector<uint64_t> g_free_tex_ids;
std::atomic<uint64_t> g_next_tex_id{0x10000002ULL};
std::atomic<uint64_t> g_stat_freed_buffers{0}, g_stat_freed_buffer_bytes{0}, g_stat_freed_images{0},
    g_stat_recycled_slots{0}, g_stat_pipelines_retired{0};

// The VkPipelines of a PSO the game released: destroyed once command buffers that may use them are done (until
// 0.1.187 they were leaked; docs/optimization-audit-5.md, Ch5).
void retire_pipelines(std::vector<VkPipeline> pipes) {
    std::erase(pipes, VK_NULL_HANDLE);
    std::sort(pipes.begin(), pipes.end());
    pipes.erase(std::unique(pipes.begin(), pipes.end()), pipes.end());
    if (pipes.empty()) return;
    DeferredRelease d;
    d.ticket = make_retire_ticket();
    d.pipelines = std::move(pipes);
    std::lock_guard lock(g_release_mtx);
    g_releases.push_back(std::move(d));
}

uint64_t alloc_texture_id() {
    {
        std::lock_guard lock(g_release_mtx);
        if (!g_free_tex_ids.empty()) {
            const uint64_t id = g_free_tex_ids.back();
            g_free_tex_ids.pop_back();
            return id;
        }
    }
    return g_next_tex_id.fetch_add(1, std::memory_order_relaxed);
}

// A new image (refs = 1, owned by `tex`) and the views created with it.
void image_owner_create(CypMTLTexture* tex, std::initializer_list<VkImageView> views) {
    if (!tex || tex->vk_img.image == VK_NULL_HANDLE) return;
    std::lock_guard lock(g_release_mtx);
    ImageOwner& o = g_image_owners[tex->vk_img.image];
    o.memory = tex->vk_img.memory;
    o.alloc_bytes = tex->vk_img.alloc_bytes;
    o.refs = 1;
    for (VkImageView v : views) {
        if (v != VK_NULL_HANDLE) o.views.push_back(v);
    }
    tex->own_mask |= kTexOwnImageRef;
}

// A view texture `v` sharing an existing image: one more reference, plus the views created for it.
void image_owner_add_view(CypMTLTexture* v, std::initializer_list<VkImageView> views) {
    if (!v || v->vk_img.image == VK_NULL_HANDLE) return;
    std::lock_guard lock(g_release_mtx);
    auto it = g_image_owners.find(v->vk_img.image);
    if (it == g_image_owners.end()) return;  // image not tracked (e.g. swapchain): never released
    ++it->second.refs;
    for (VkImageView view : views) {
        if (view != VK_NULL_HANDLE) it->second.views.push_back(view);
    }
    v->own_mask |= kTexOwnImageRef;
}

void mtl_buffer_dtor(objc::ObjcObject* obj) {
    auto* b = static_cast<CypMTLBuffer*>(obj);
    stage0::resource_gone(b);
    if (b->vk_buf.buffer == VK_NULL_HANDLE) return;
    DeferredRelease d;
    d.ticket = make_retire_ticket();
    d.buf = b->vk_buf;
    std::lock_guard lock(g_release_mtx);
    g_releases.push_back(std::move(d));
}

void mtl_texture_dtor(objc::ObjcObject* obj) {
    auto* t = static_cast<CypMTLTexture*>(obj);
    stage0::resource_gone(t);
    if (t->storage) frame_probe::watch_remove(t);
    if (t->own_mask == 0) return;
    DeferredRelease d;
    d.ticket = make_retire_ticket();
    if ((t->own_mask & kTexOwnSlot) && t->gpu_id >= 0x10000001ULL &&
        t->gpu_id - 0x10000001ULL < kMaxBindlessTextures) {
        d.slot = static_cast<uint32_t>(t->gpu_id - 0x10000001ULL);
        std::lock_guard dlock(g_bindless_mtx);
        if (SlotDiag* sd = slot_diag_locked(t->gpu_id)) {
            sd->state = 2;
            sd->released_frame = g_present_count.load(std::memory_order_relaxed);
        }
    }
    std::lock_guard lock(g_release_mtx);
    if (t->own_mask & kTexOwnImageRef) {
        auto it = g_image_owners.find(t->vk_img.image);
        if (it != g_image_owners.end() && --it->second.refs == 0) {
            d.image = it->first;
            d.owner = std::move(it->second);
            g_image_owners.erase(it);
        }
    }
    if (d.slot != UINT32_MAX || d.image != VK_NULL_HANDLE) g_releases.push_back(std::move(d));
}

// Points every binding of `slot` back at the fallback descriptors (before its views are destroyed).
void reset_bindless_slot(uint32_t slot) {
    if (!g_bindless_ready.load(std::memory_order_acquire)) return;
    struct Spec {
        uint32_t binding;
        VkDescriptorType type;
        uint32_t count;
        VkImageView view;
    };
    const Spec specs[] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxBindlessTextures, g_fallback_view},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, g_max_bindless_storage, g_fallback_view},
        {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_extra, g_fallback_view3d},
        {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_extra, g_fallback_view_cube},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::min(g_max_bindless_storage, g_max_bindless_extra), g_fallback_view3d},
        {6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_depth, g_fallback_view_depth},
    };
    VkDescriptorImageInfo infos[6]{};
    VkWriteDescriptorSet w[6]{};
    uint32_t n = 0;
    for (const Spec& s : specs) {
        if (slot >= s.count || s.view == VK_NULL_HANDLE) continue;
        infos[n].imageView = s.view;
        infos[n].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        w[n].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[n].dstSet = g_bindless_set;
        w[n].dstBinding = s.binding;
        w[n].dstArrayElement = slot;
        w[n].descriptorCount = 1;
        w[n].descriptorType = s.type;
        w[n].pImageInfo = &infos[n];
        ++n;
    }
    std::lock_guard lock(g_bindless_mtx);
    if (n) vkUpdateDescriptorSets(g_vk->device(), n, w, 0, nullptr);
    if (SlotDiag* d = slot_diag_locked(0x10000001ULL + slot)) {
        d->state = 3;
        d->depth_view = 0;
    }
    if (g_tbuf_table.mapped && slot < kMaxBindlessTextures) {
        std::memset(static_cast<uint8_t*>(g_tbuf_table.mapped) + sizeof(TexBufEntry) * slot, 0, sizeof(TexBufEntry));
    }
}

// Render pass / framebuffer caches for non-swapchain render targets (guarded by g_rp_fb_mtx, taken inside
// g_vk_cmd_mtx in either mode: render pass begin holds it shared since 2026-11-28). Each
// Metal render pass used to create and later destroy its own VkRenderPass + VkFramebuffer. Render
// passes depend only on attachment formats, load/store ops and layouts and live for the whole run;
// framebuffers are dropped when one of their views' images is released (reap_released_resources).
// Keys: render pass = color slot map + per-attachment {format, load/store ops, layouts}; framebuffer =
// {render pass, width, height, view...}.
struct VecKeyHash {
    template <typename T>
    size_t operator()(const std::vector<T>& v) const noexcept {
        uint64_t h = 0xcbf29ce484222325ULL ^ v.size();
        for (T x : v) h = (h ^ static_cast<uint64_t>(x)) * 0x100000001b3ULL;
        return static_cast<size_t>(h ^ (h >> 29));
    }
};
// Hashed (one lookup per Metal render pass, ~100 per frame; the ordered maps compared whole vectors log n times).
std::unordered_map<std::vector<uint32_t>, VkRenderPass, VecKeyHash> g_rp_cache;
std::unordered_map<std::vector<uint64_t>, VkFramebuffer, VecKeyHash> g_fb_cache;
std::mutex g_rp_fb_mtx;
constexpr size_t kFbKeyFirstView = 3;

// Caller holds g_vk_cmd_mtx. Destroys cached framebuffers that reference any of `views` (sorted).
void purge_fb_cache_views(const std::vector<VkImageView>& views) {
    if (views.empty()) return;
    std::lock_guard fb_lock(g_rp_fb_mtx);
    if (g_fb_cache.empty()) return;
    auto uses_view = [&](const std::vector<uint64_t>& key) {
        for (size_t i = kFbKeyFirstView; i < key.size(); ++i) {
            if (std::binary_search(views.begin(), views.end(), reinterpret_cast<VkImageView>(key[i]))) return true;
        }
        return false;
    };
    for (auto it = g_fb_cache.begin(); it != g_fb_cache.end();) {
        if (uses_view(it->first)) {
            vkDestroyFramebuffer(g_vk->device(), it->second, nullptr);
            it = g_fb_cache.erase(it);
        } else {
            ++it;
        }
    }
}

void purge_swapchain_fb_cache_locked() {
    if (!g_vk) return;
    std::vector<VkImageView> views = g_vk->swapchain_views();
    if (views.empty()) return;
    std::sort(views.begin(), views.end());
    purge_fb_cache_views(views);
}

void unregister_buffer_range(uint64_t base, uint64_t released_frame) {
    std::lock_guard lock(g_buf_range_mtx);
    auto it = g_buf_ranges.find(base);
    if (it == g_buf_ranges.end()) return;
    FreedRange f{base, it->second.size, std::move(it->second.label), released_frame,
                 g_present_count.load(std::memory_order_relaxed)};
    g_buf_ranges.erase(it);
    if (g_freed_ranges.size() < kFreedRangeHistory) {
        g_freed_ranges.push_back(std::move(f));
    } else {
        g_freed_ranges[g_freed_ranges_next] = std::move(f);
        g_freed_ranges_next = (g_freed_ranges_next + 1) % kFreedRangeHistory;
    }
}

// Destroys released resources whose GPU work has completed. Called from cb_commit (g_vk_cmd_mtx held).
void reap_released_resources() {
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return;
    std::vector<DeferredRelease> ready;
    {
        std::lock_guard lock(g_release_mtx);
        size_t write = 0;
        for (size_t i = 0; i < g_releases.size(); ++i) {
            if (retire_ticket_ready(g_releases[i].ticket)) {
                ready.push_back(std::move(g_releases[i]));
            } else {
                if (write != i) g_releases[write] = std::move(g_releases[i]);
                ++write;
            }
        }
        g_releases.resize(write);
    }
    if (ready.empty()) return;
    VkDevice dev = g_vk->device();
    std::vector<uint64_t> freed_ids;
    for (DeferredRelease& d : ready) {
        for (VkPipeline p : d.pipelines) vkDestroyPipeline(dev, p, nullptr);
        if (!d.pipelines.empty()) g_stat_pipelines_retired.fetch_add(d.pipelines.size(), std::memory_order_relaxed);
        if (d.slot != UINT32_MAX) {
            reset_bindless_slot(d.slot);
            freed_ids.push_back(0x10000001ULL + d.slot);
        }
        if (d.image != VK_NULL_HANDLE) {
            {
                // Render-target views are cached per VkImage; the handle value may be reused.
                std::lock_guard lock(g_rt_view_mtx);
                auto it = g_rt_views.lower_bound(std::make_tuple(d.image, 0u, 0u, static_cast<VkFormat>(0)));
                while (it != g_rt_views.end() && std::get<0>(it->first) == d.image) {
                    d.owner.views.push_back(it->second);
                    it = g_rt_views.erase(it);
                }
            }
            std::sort(d.owner.views.begin(), d.owner.views.end());
            d.owner.views.erase(std::unique(d.owner.views.begin(), d.owner.views.end()), d.owner.views.end());
            purge_fb_cache_views(d.owner.views);  // framebuffers first: they reference the views
            for (VkImageView v : d.owner.views) vkDestroyImageView(dev, v, nullptr);
            // Through VkContext, so the bytes leave its memory statistics too. Up to 0.1.130 the image and its
            // memory were freed here directly and "GPU memory: images" (also -[MTLDevice currentAllocatedSize])
            // only ever grew: 7.3 GiB reported with 2.3 GiB really held (log 092729).
            vk::VkAllocatedImage gone{};
            gone.image = d.image;
            gone.memory = d.owner.memory;
            gone.alloc_bytes = d.owner.alloc_bytes;
            heapmem::Placed placed = heapmem::take(heapmem::handle_of(d.image));  // before the handle can be reused
            const texmem::Placed pooled = texmem::take(heapmem::handle_of(d.image));
            g_vk->destroy_image(gone);
            heapmem::give_back(placed);
            texmem::give_back_locked(pooled);  // zeroed in the init batch before anything can reuse it
            g_stat_freed_images.fetch_add(1, std::memory_order_relaxed);
        }
        if (d.accel != VK_NULL_HANDLE) vkDestroyAccelerationStructureKHR(dev, d.accel, nullptr);  // before its buffer
        if (d.buf.buffer != VK_NULL_HANDLE) {
            unregister_buffer_range(d.buf.device_address, d.ticket.present);
            g_stat_freed_buffer_bytes.fetch_add(d.buf.size, std::memory_order_relaxed);
            heapmem::Placed placed = heapmem::take(heapmem::handle_of(d.buf.buffer));
            g_vk->destroy_buffer(d.buf);
            heapmem::give_back(placed);
            g_stat_freed_buffers.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (!freed_ids.empty()) {
        g_stat_recycled_slots.fetch_add(freed_ids.size(), std::memory_order_relaxed);
        std::lock_guard lock(g_release_mtx);
        g_free_tex_ids.insert(g_free_tex_ids.end(), freed_ids.begin(), freed_ids.end());
    }
}

void vk_format_block_info(VkFormat fmt, uint32_t& out_block_bytes, uint32_t& out_block_dim) {
    out_block_dim = 1;
    // Covers every VkFormat the MTLPixelFormat table maps to (16-bit and integer formats used to fall into the
    // 4-byte default, giving wrong row pitches for their blits). Depth/stencil sizes are per copied aspect.
    switch (fmt) {
        case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        case VK_FORMAT_R8_SRGB: case VK_FORMAT_S8_UINT:
            out_block_bytes = 1; return;
        case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
        case VK_FORMAT_R8G8_SRGB:
        case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
        case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_D16_UNORM:
            out_block_bytes = 2; return;
        case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_UINT:
        case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
        case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SFLOAT:
        case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT:
        case VK_FORMAT_D32_SFLOAT: case VK_FORMAT_D24_UNORM_S8_UINT: case VK_FORMAT_D32_SFLOAT_S8_UINT:
            out_block_bytes = 4; return;
        case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
            out_block_bytes = 8; return;
        case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT:
            out_block_bytes = 16; return;
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
        case VK_FORMAT_BC4_UNORM_BLOCK: case VK_FORMAT_BC4_SNORM_BLOCK:
            out_block_dim = 4; out_block_bytes = 8; return;
        case VK_FORMAT_BC2_UNORM_BLOCK: case VK_FORMAT_BC2_SRGB_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK: case VK_FORMAT_BC3_SRGB_BLOCK:
        case VK_FORMAT_BC5_UNORM_BLOCK: case VK_FORMAT_BC5_SNORM_BLOCK:
        case VK_FORMAT_BC6H_UFLOAT_BLOCK: case VK_FORMAT_BC6H_SFLOAT_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK: case VK_FORMAT_BC7_SRGB_BLOCK:
            out_block_dim = 4; out_block_bytes = 16; return;
        default: {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 8) {
                CYP_LOGW(kTag, "vk_format_block_info: VkFormat %d not in the table, assuming 4 bytes/texel",
                         static_cast<int>(fmt));
            }
            out_block_bytes = 4; return;
        }
    }
}

// --- ObjC Method IMPs ---

void* mtl_create_system_default_device() {
    if (!g_default_device && g_cls_device) {
        g_default_device = static_cast<CypMTLDevice*>(objc::alloc_object(g_cls_device, sizeof(CypMTLDevice)));
    }
    return g_default_device;
}

void* dev_new_command_queue(CypMTLDevice*, objc::SEL) {
    return objc::alloc_object(g_cls_queue, sizeof(CypMTLCommandQueue));
}

bool dev_supports_family(CypMTLDevice*, objc::SEL, int64_t family) {
    // Support Mac2 (2002), Common1..3 (3001..3003), Apple1..7 (1001..1007); reject Metal3 (5001) / Apple8+
    bool ok = (family >= 1001 && family <= 1007) || (family >= 2001 && family <= 2002) ||
              (family >= 3001 && family <= 3003);
    CYP_LOGI(kTag, "MTLDevice supportsFamily:%lld -> %d", static_cast<long long>(family), ok ? 1 : 0);
    return ok;
}

extern "C" uint64_t darwin_reported_memory_override();  // darwin_sysctl_env.cpp: launcher's "memory the game sees"
extern "C" void darwin_large_malloc_stats(uint64_t* count, uint64_t* bytes);  // darwin_crt.cpp: zero-filled mallocs
extern "C" void darwin_log_memory_owners();  // darwin_memory.cpp: "Memory by owner" line from /proc/self/smaps

uint64_t dev_max_working_set(CypMTLDevice*, objc::SEL) {
    constexpr uint64_t kCap = 3ULL * 1024 * 1024 * 1024;  // 3 GiB cap so heaps stay <= 850 MiB (< Adreno 1 GiB maxAlloc)
    // With a reduced machine size the GPU share shrinks with it (3/8 of it, as 3 GiB is of an 8 GiB machine).
    if (const uint64_t forced = darwin_reported_memory_override()) return std::min(kCap, forced / 8 * 3);
    return kCap;
}

bool dev_has_unified_memory(CypMTLDevice*, objc::SEL) {
    return true;
}

// -[MTLDevice supportsRaytracing]: only on a Vulkan device created with ray queries (docs/raytracing.md).
bool dev_supports_raytracing(CypMTLDevice*, objc::SEL) {
    return g_vk && g_vk->supports_ray_query();
}

void* dev_name(CypMTLDevice*, objc::SEL) {
    auto* cls = objc::lookup_class("NSString");
    // The game allows ray tracing only when the device name has neither "M1" nor "M2" in it (the chips without
    // ray tracing hardware; disassembly in docs/raytracing.md, section 3). With ray queries on the name says M3;
    // otherwise it stays what it has always been.
    return objc::cyp_objc_msgSend(cls, objc::register_selector("stringWithUTF8String:"),
                                  dev_supports_raytracing(nullptr, nullptr) ? "Apple M3 (CyPort-Android Adreno 825)"
                                                                            : "Apple M2 (CyPort-Android Adreno 825)");
}
uint64_t dev_registry_id(CypMTLDevice*, objc::SEL) { return 0x1000825ULL; }
// -[MTLDevice currentAllocatedSize]: what the device holds for this process. Until 0.1.104 this said 0, so an engine
// that compares it with recommendedMaxWorkingSetSize always saw an empty GPU and had no reason to trim.
uint64_t dev_cur_alloc(CypMTLDevice*, objc::SEL) {
    if (!g_vk) return 0;
    const vk::VkContext::MemoryStats ms = g_vk->memory_stats();
    return ms.buffers + ms.images + ms.heaps;
}
uint64_t dev_max_buf_len(CypMTLDevice*, objc::SEL) { return 1024ULL * 1024 * 1024; }
uint64_t dev_max_tg_mem(CypMTLDevice*, objc::SEL) { return 32768; }
MTLSize dev_max_threads_tg(CypMTLDevice*, objc::SEL) { return {1024, 1024, 64}; }
bool dev_ret_false(CypMTLDevice*, objc::SEL) { return false; }
bool dev_ret_true(CypMTLDevice*, objc::SEL) { return true; }
uint64_t dev_arg_buf_tier(CypMTLDevice*, objc::SEL) { return 1; }  // Tier 2 = 1
uint64_t dev_max_arg_samplers(CypMTLDevice*, objc::SEL) { return 64; }
uint64_t dev_rw_tex_tier(CypMTLDevice*, objc::SEL) { return 1; }
bool dev_supports_sample_count(CypMTLDevice*, objc::SEL, uint64_t sc) {
    return sc == 1 || sc == 2 || sc == 4;
}
bool dev_supports_feature_set(CypMTLDevice*, objc::SEL, uint64_t) { return true; }
uint64_t dev_min_align(CypMTLDevice*, objc::SEL, uint64_t) { return 256; }
void* dev_new_command_queue_max(CypMTLDevice* self, objc::SEL sel, uint64_t) {
    return dev_new_command_queue(self, sel);
}

void* mtl_copy_all_devices() {
    CYP_LOGI(kTag, "MTLCopyAllDevices() called");
    void* dev = mtl_create_system_default_device();
    auto* arr_cls = objc::lookup_class("NSMutableArray");
    void* arr = objc::cyp_objc_msgSend(arr_cls, objc::register_selector("array"));
    if (arr && dev) {
        objc::cyp_objc_msgSend(arr, objc::register_selector("addObject:"), dev);
    }
    return arr;
}

void* mtl_copy_all_devices_obs(void** observer, void*) {
    if (observer) *observer = reinterpret_cast<void*>(1);
    return mtl_copy_all_devices();
}

// Private buffers at least this large are zeroed by the GPU (init batch) instead of a CPU memset through the
// uncached mapping: the game never touches Private contents from the CPU, and the creating thread (often a
// streaming thread) no longer writes megabytes of zeros.
constexpr uint64_t kGpuZeroMinBytes = 1ULL << 20;

// `zero_from`: bytes below it are written by the caller right after creation (newBufferWithBytes:), so only the
// rest needs zeroing.
CypMTLBuffer* new_mtl_buffer(CypMTLDevice* dev, uint64_t len, uint64_t opts, uint64_t zero_from) {
    auto* buf = static_cast<CypMTLBuffer*>(objc::alloc_object(g_cls_buffer, sizeof(CypMTLBuffer)));
    buf->device = dev;
    buf->options = opts;
    const uint32_t storage = static_cast<uint32_t>((opts >> 4) & 0xF);  // MTLResourceStorageModeShift = 4
    const uint32_t wc = (opts & 0xF) == 1 ? 1u : 0u;                     // MTLResourceCPUCacheModeWriteCombined
    if (storage < 4) {
        g_stat_buf_opt_n[storage][wc].fetch_add(1, std::memory_order_relaxed);
        g_stat_buf_opt_bytes[storage][wc].fetch_add(len, std::memory_order_relaxed);
    }
    if (g_vk && g_vk->device() != VK_NULL_HANDLE) {
        // Shared / Managed with the default cache mode is the game's request for memory its CPU code reads at full
        // speed (ordinary cached memory on a Mac); where it only writes it asks for WriteCombined itself (5 buffers
        // against 431 default ones in log 225127). Up to 0.1.127 every buffer took the first host-visible type,
        // which on Turnip is write-combined, so each CPU read of such a buffer went to RAM past the caches. The
        // cached type asked for here is also coherent (no flush / invalidate calls); a driver without one gets the
        // old type back (create_buffer's fallback). "Memory types" in the log says which types exist. An A/B run of
        // 0.1.128 showed no measurable difference in frame time either way (docs/optimization-audit-3.md); the cached
        // type stays because it is what the game asked for.
        VkMemoryPropertyFlags mem = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (storage <= 1 && wc == 0) mem |= VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        // From -[MTLHeap newBuffer...]: placed in the heap's memory (heapmem).
        const vk::MemoryPlacer placer{&heapmem::place, &heapmem::cancel, const_cast<void*>(heapmem::t_heap)};
        heapmem::t_over_alias = false;
        g_vk->create_buffer(
            len,
            VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            mem,
            buf->vk_buf,
            heapmem::t_heap ? &placer : nullptr);
        // Metal: "newBufferWithLength:options: ... contents initialized to zero". Games rely on it for
        // counters / light lists; a reused Vulkan allocation may hold stale data. Not over a heap resource made
        // aliasable but still alive: the clear would land before GPU work that still uses it (heapmem).
        if (buf->vk_buf.mapped && len > zero_from && !heapmem::t_over_alias) {
            if (storage == 2 && zero_from == 0 && len >= kGpuZeroMinBytes && buf->vk_buf.buffer != VK_NULL_HANDLE) {
                // Ordered before every later submission by the init batch (see flush_init_locked).
                std::lock_guard lock(g_vk_cmd_mtx);
                vkCmdFillBuffer(init_cmd_locked(), buf->vk_buf.buffer, 0, VK_WHOLE_SIZE, 0);
                g_stat_buf_gpu_zeroed.fetch_add(1, std::memory_order_relaxed);
            } else {
                std::memset(static_cast<uint8_t*>(buf->vk_buf.mapped) + zero_from, 0,
                            static_cast<size_t>(len - zero_from));
            }
        }
        register_buffer_range(buf->vk_buf.device_address, buf->vk_buf.size,
                              "MTLBuffer(len=" + std::to_string(len) + ")", buf->vk_buf.mapped);
        objc::set_object_dtor(buf, &mtl_buffer_dtor);  // freed (deferred) when the game releases it
        if (buf->vk_buf.buffer != VK_NULL_HANDLE) {
            g_stat_new_buffers.fetch_add(1, std::memory_order_relaxed);
            g_stat_new_buffer_bytes.fetch_add(buf->vk_buf.size, std::memory_order_relaxed);
        }
    }
    return buf;
}

void* dev_new_buffer_len(CypMTLDevice* dev, objc::SEL, uint64_t len, uint64_t opts) {
    return new_mtl_buffer(dev, len, opts, 0);
}

void* dev_new_buffer_bytes(CypMTLDevice* self, objc::SEL, const void* bytes, uint64_t len, uint64_t opts) {
    auto* buf = new_mtl_buffer(self, len, opts, bytes ? len : 0);  // the copy below covers [0, len)
    if (buf && buf->vk_buf.mapped && bytes && len > 0) {
        std::memcpy(buf->vk_buf.mapped, bytes, static_cast<size_t>(len));
    }
    return buf;
}

void* buf_contents(CypMTLBuffer* self, objc::SEL) {
    return self ? self->vk_buf.mapped : nullptr;
}
uint64_t buf_length(CypMTLBuffer* self, objc::SEL) {
    return self ? self->vk_buf.size : 0;
}
uint64_t buf_gpu_address(CypMTLBuffer* self, objc::SEL) {
    return self ? self->vk_buf.device_address : 0;
}
void buf_did_modify(CypMTLBuffer*, objc::SEL, NSRange) {}

// objc::alloc_object() returns calloc()'d memory, so C++ default member initializers of the wrapper
// structs never run (e.g. MTLRenderPipelineColorAttachmentDescriptor.writeMask stayed 0 and
// MTLRenderPipelineDescriptor.rasterizationEnabled stayed false -> nothing was ever rasterized).
// Default-construct T in place while preserving the ObjC header (isa).
template <typename T>
T* construct_defaults(T* self) {
    static_assert(std::is_base_of_v<objc::ObjcObject, T>);
    if (!self) return nullptr;
    const objc::ObjcObject hdr = *static_cast<objc::ObjcObject*>(self);
    new (self) T();
    *static_cast<objc::ObjcObject*>(self) = hdr;
    return self;
}

template <typename T>
T* alloc_with_defaults(objc::ObjcClass* cls) {
    return construct_defaults(static_cast<T*>(objc::alloc_object(cls, sizeof(T))));
}

// `init` for host-implemented descriptor classes: Metal defaults == our struct defaults.
template <typename T>
objc::IMP default_init_imp() {
    return reinterpret_cast<objc::IMP>(+[](T* self, objc::SEL) -> void* { return construct_defaults(self); });
}

// MTLColorWriteMask (R=8, G=4, B=2, A=1) -> VkColorComponentFlags (R=1, G=2, B=4, A=8).
VkColorComponentFlags mtl_write_mask_to_vk(uint64_t m) {
    VkColorComponentFlags out = 0;
    if (m & 0x8) out |= VK_COLOR_COMPONENT_R_BIT;
    if (m & 0x4) out |= VK_COLOR_COMPONENT_G_BIT;
    if (m & 0x2) out |= VK_COLOR_COMPONENT_B_BIT;
    if (m & 0x1) out |= VK_COLOR_COMPONENT_A_BIT;
    return out;
}

// --- Texture & TextureDescriptor ---
void* texdesc_2d(objc::ObjcClass*, objc::SEL, uint64_t fmt, uint64_t w, uint64_t h, bool mipmapped) {
    auto* d = alloc_with_defaults<CypMTLTextureDescriptor>(g_cls_tex_desc);
    d->texture_type = 2;
    d->pixel_format = fmt;
    d->width = w;
    d->height = h;
    d->depth = 1;
    d->mipmap_level_count = mipmapped ? 4 : 1;
    d->array_length = 1;
    d->sample_count = 1;
    d->usage = 1;
    d->allow_gpu_opt = true;
    return d;
}
void* texdesc_cube(objc::ObjcClass*, objc::SEL, uint64_t fmt, uint64_t size, bool mipmapped) {
    auto* d = static_cast<CypMTLTextureDescriptor*>(texdesc_2d(nullptr, nullptr, fmt, size, size, mipmapped));
    d->texture_type = 5;  // Cube
    return d;
}
void* texdesc_buf(objc::ObjcClass*, objc::SEL, uint64_t fmt, uint64_t width, uint64_t opts, uint64_t usage) {
    auto* d = static_cast<CypMTLTextureDescriptor*>(texdesc_2d(nullptr, nullptr, fmt, width, 1, false));
    d->texture_type = 9;  // TextureBuffer
    d->resource_options = opts;
    d->usage = usage;
    return d;
}
void texdesc_set_usage(CypMTLTextureDescriptor* d, objc::SEL, uint64_t u) { if (d) d->usage = u; }

// [MTLBuffer newTextureWithDescriptor:offset:bytesPerRow:] sets this around dev_new_texture() so a
// texture buffer aliases the given buffer memory instead of owning its own.
thread_local CypMTLBuffer* t_tbuf_backing = nullptr;
thread_local uint64_t t_tbuf_backing_off = 0;

void* dev_new_texture(CypMTLDevice* dev, objc::SEL, CypMTLTextureDescriptor* desc) {
    auto* tex = static_cast<CypMTLTexture*>(objc::alloc_object(g_cls_texture, sizeof(CypMTLTexture)));
    tex->device = dev;
    tex->gpu_id = alloc_texture_id();
    objc::set_object_dtor(tex, &mtl_texture_dtor);  // acts only on what own_mask marks as owned
    if (!desc) return tex;
    tex->mtl_pixel_format = desc->pixel_format;
    tex->texture_type = desc->texture_type;
    tex->width = desc->width ? desc->width : 1;
    tex->height = desc->height ? desc->height : 1;
    tex->depth = desc->depth ? desc->depth : 1;
    tex->mipmap_level_count = desc->mipmap_level_count ? desc->mipmap_level_count : 1;
    tex->array_length = desc->array_length ? desc->array_length : 1;
    tex->sample_count = desc->sample_count ? desc->sample_count : 1;
    tex->resource_options = desc->resource_options;
    tex->usage = desc->usage;
    if (((desc->resource_options >> 4) & 0xF) == 3) {
        // MTLStorageModeMemoryless: on Apple's tile GPUs the texture lives only in tile memory. The Vulkan twin is a
        // TRANSIENT_ATTACHMENT image in LAZILY_ALLOCATED memory (Turnip lists such a type), which saves its memory
        // but forbids copies and clears outside a render pass. Store actions are already DONT_CARE for these, so
        // only memory is at stake. Counted first: whether the game creates them at all (docs/performance.md).
        static std::atomic<uint32_t> s_memoryless{0};
        static std::atomic<uint64_t> s_memoryless_bytes{0};
        const uint32_t n = s_memoryless.fetch_add(1, std::memory_order_relaxed) + 1;
        const uint64_t sz = static_cast<uint64_t>(tex->width) * tex->height * tex->array_length *
                            std::max<uint64_t>(1, tex->sample_count) * 4;
        const uint64_t bytes = s_memoryless_bytes.fetch_add(sz, std::memory_order_relaxed) + sz;
        if (n <= 8 || (n & (n - 1)) == 0) {
            CYP_LOGI(kTag, "Memoryless texture #%u: %s %llux%llu x%llu samples %llu usage=0x%llx (all so far ~%.1f MiB "
                     "at 4 B/px); created as an ordinary image", n, mtl_pixel_format_name(desc->pixel_format),
                     static_cast<unsigned long long>(tex->width), static_cast<unsigned long long>(tex->height),
                     static_cast<unsigned long long>(tex->array_length),
                     static_cast<unsigned long long>(tex->sample_count), static_cast<unsigned long long>(desc->usage),
                     static_cast<double>(bytes) / (1024.0 * 1024.0));
        }
    }
    // MTLTextureUsage: 0x1 ShaderRead, 0x2 ShaderWrite, 0x4 RenderTarget (0 = unknown -> treat as read).
    audit_format_use(desc->pixel_format,
                     ((desc->usage & 0x1) || desc->usage == 0 ? 1u : 0u) | ((desc->usage & 0x2) ? 2u : 0u) |
                         ((desc->usage & 0x4) ? 4u : 0u),
                     desc->texture_type == 9 ? "newTexture(buffer)" : "newTexture");
    if (desc->texture_type == 9 /* TextureBuffer */) {
        // 1D element array: shaders access the memory directly (texture-buffer table), no VkImage
        // (widths routinely exceed maxImageDimension2D).
        if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return tex;
        const uint32_t bpp = std::max<uint32_t>(1, texture_buffer_layout(desc->pixel_format).first);
        CypMTLBuffer* backing = t_tbuf_backing;
        uint64_t off = t_tbuf_backing_off;
        if (!backing) {
            backing = static_cast<CypMTLBuffer*>(dev_new_buffer_len(dev, nullptr, std::max<uint64_t>(16, tex->width * bpp),
                                                                    desc->resource_options));
            off = 0;
        }
        if (backing && backing->vk_buf.device_address && off < backing->vk_buf.size) {
            // The texture aliases the buffer's memory: keep the buffer alive (Metal's texture.buffer is
            // a strong reference; texture buffers themselves are never released yet).
            if (t_tbuf_backing) objc::retain_object(backing);
            tex->tbuf_vk = backing->vk_buf.buffer;
            tex->tbuf_vk_off = off;
            register_texture_buffer(tex, backing->vk_buf.device_address + off,
                                    backing->vk_buf.mapped ? static_cast<uint8_t*>(backing->vk_buf.mapped) + off : nullptr,
                                    backing->vk_buf.size - off);
        } else {
            CYP_LOGW(kTag, "Texture buffer (%s x%llu) has no backing memory", mtl_pixel_format_name(desc->pixel_format),
                     static_cast<unsigned long long>(tex->width));
        }
        return tex;
    }
    if (tex->sample_count > 1) {
        static std::atomic<uint32_t> s_msaa{0};
        if (s_msaa.fetch_add(1, std::memory_order_relaxed) < 5) {
            CYP_LOGW(kTag, "MSAA texture (%s, %llu samples) created single-sampled: multisampling not implemented",
                     mtl_pixel_format_name(desc->pixel_format), static_cast<unsigned long long>(tex->sample_count));
        }
    }
    if (g_vk && g_vk->device() != VK_NULL_HANDLE) {
        VkFormat vk_fmt = mtl_pixel_format_to_vk(desc->pixel_format);
        bool is_depth = vk_format_is_depth(vk_fmt);
        VkImageUsageFlags u = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        u |= is_depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        VkImageAspectFlags view_aspect = !is_depth ? VK_IMAGE_ASPECT_COLOR_BIT
                                         : (vk_fmt == VK_FORMAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT);
        VkImageAspectFlags bar_aspect = view_aspect;
        if (vk_fmt == VK_FORMAT_D24_UNORM_S8_UINT || vk_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            bar_aspect |= VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        uint32_t layers = static_cast<uint32_t>(tex->array_length);
        // MTLTextureType: 5 = Cube (arrayLength 1), 6 = CubeArray (arrayLength = cube count), 7 = 3D.
        const bool cube_type = tex->texture_type == 5 || tex->texture_type == 6;
        const bool is_cube = cube_type && tex->width == tex->height;
        const bool is_3d = tex->texture_type == 7 && tex->depth > 1;
        if (cube_type) layers = std::max(layers, 1u) * 6u;
        if (tex->texture_type == 7 && !is_3d) {
            CYP_LOGW(kTag, "3D texture with depth 1 (%llux%llu fmt=%llu) created as 2D; 3D sampling will miss it",
                     static_cast<unsigned long long>(tex->width), static_cast<unsigned long long>(tex->height),
                     static_cast<unsigned long long>(tex->mtl_pixel_format));
        }
        // MTLTextureUsageShaderWrite (0x2): also usable as a storage image from shaders
        // (2D/2D-array -> binding 2, 3D -> binding 5).
        // sRGB color images: MUTABLE_FORMAT so UNORM views (newTextureViewWithPixelFormat:) work, and
        // shader writes go through a UNORM storage view (sRGB formats have no STORAGE_IMAGE support), which
        // needs EXTENDED_USAGE on the image and STORAGE-less usage on every sRGB view.
        const VkFormat unorm_fmt = srgb_to_unorm(vk_fmt);
        const bool srgb = unorm_fmt != vk_fmt && !is_depth;
        const VkFormat storage_fmt = srgb ? unorm_fmt : vk_fmt;
        // 0x2 ShaderWrite, 0x20 ShaderAtomic (image atomics also go through the storage descriptor).
        bool want_storage = (desc->usage & 0x22) && !is_depth && tex->sample_count <= 1 &&
                            format_supports_storage(storage_fmt);
        VkImageCreateFlags img_flags = is_cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0u;
        if (srgb) {
            img_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            tex->mutable_srgb = true;
        }
        // 0x10 PixelFormatView: views may reinterpret the texels in another format of the same size class.
        const bool reinterpret = (desc->usage & 0x10) && !is_depth && !vk::reinterpret_view_formats(vk_fmt).empty();
        if (reinterpret) {
            img_flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
            tex->mutable_any = true;
            static std::atomic<uint32_t> s_reint{0};
            const uint32_t n = s_reint.fetch_add(1, std::memory_order_relaxed);
            if (n < 8 || (n & (n - 1)) == 0) {  // first 8, then powers of two: how many such images exist
                CYP_LOGI(kTag, "PixelFormatView texture #%u: %s %llux%llu usage=0x%llx -> MUTABLE_FORMAT (size-class list)",
                         n + 1, mtl_pixel_format_name(desc->pixel_format), static_cast<unsigned long long>(tex->width),
                         static_cast<unsigned long long>(tex->height), static_cast<unsigned long long>(desc->usage));
            }
        }
        if (want_storage) {
            u |= VK_IMAGE_USAGE_STORAGE_BIT;
            if (storage_fmt != vk_fmt) img_flags |= VK_IMAGE_CREATE_EXTENDED_USAGE_BIT;
        }
        tex->vk_usage = u;
        const VkImageUsageFlags own_view_usage = view_usage_for(tex, vk_fmt);
        // From -[MTLHeap newTexture...]: placed in the heap's memory (heapmem).
        const vk::MemoryPlacer placer{&heapmem::place, &heapmem::cancel, const_cast<void*>(heapmem::t_heap)};
        // Otherwise a streamed-in texture (read-only usage, not depth, not memoryless) goes into the texture memory
        // pool (texmem, P10); create_image keeps its own allocation for what the pool does not take.
        const vk::MemoryPlacer pool{&texmem::place, &texmem::cancel, nullptr};
        const bool pooled = !heapmem::t_heap && texmem::g_on.load(std::memory_order_relaxed) && desc->usage != 0 &&
                            (desc->usage & 0x26) == 0 && !is_depth && ((desc->resource_options >> 4) & 0xF) != 3;
        if (g_vk->create_image(
                static_cast<uint32_t>(tex->width),
                static_cast<uint32_t>(tex->height),
                static_cast<uint32_t>(tex->mipmap_level_count),
                layers,
                vk_fmt,
                u,
                view_aspect,
                tex->vk_img,
                is_3d ? static_cast<uint32_t>(tex->depth) : 1u,
                img_flags,
                own_view_usage,
                reinterpret,
                heapmem::t_heap ? &placer : pooled ? &pool : nullptr)) {
            tex->array_view = is_3d ? VK_NULL_HANDLE
                                    : create_2d_array_view(tex->vk_img.image, vk_fmt, view_aspect,
                                                           tex->vk_img.mip_levels, tex->vk_img.array_layers, 0, 0,
                                                           VK_IMAGE_VIEW_TYPE_2D_ARRAY, own_view_usage,
                                                           desc->pixel_format == 1 /* A8Unorm */);
            if (is_cube) {
                tex->cube_view = create_2d_array_view(tex->vk_img.image, vk_fmt, view_aspect, tex->vk_img.mip_levels,
                                                      tex->vk_img.array_layers, 0, 0, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY,
                                                      own_view_usage);
                if (tex->cube_view == VK_NULL_HANDLE) {
                    CYP_LOGW(kTag, "Cube-array view creation failed (fmt=%d %ux%u layers=%u); cube sampling unbound",
                             static_cast<int>(vk_fmt), tex->vk_img.width, tex->vk_img.height, tex->vk_img.array_layers);
                }
            }
            if (want_storage) {
                tex->storage_view = is_3d
                    ? create_2d_array_view(tex->vk_img.image, storage_fmt, view_aspect, 1, 1, 0, 0, VK_IMAGE_VIEW_TYPE_3D)
                    : create_2d_array_view(tex->vk_img.image, storage_fmt, view_aspect, 1, tex->vk_img.array_layers);
                tex->storage = tex->storage_view != VK_NULL_HANDLE;
            }
            const VkImageLayout home = tex_home_layout(tex);
            {
                // Recorded into the init batch: submitted (without waiting) before the next commit.
                std::lock_guard cmd_lock(g_vk_cmd_mtx);
                init_image_create_locked(tex->vk_img.image, bar_aspect, tex->vk_img.mip_levels,
                                         tex->vk_img.array_layers, home);
            }
            tex->vk_img.current_layout = home;
            image_owner_create(tex, {tex->vk_img.view, tex->array_view, tex->cube_view, tex->storage_view});
            tex->own_mask |= kTexOwnSlot;
            note_slot_live(tex);
            if (tex->storage && !is_3d) frame_probe::watch_add(tex);
            if (is_3d) {
                register_bindless_texture_id(tex->gpu_id, tex->vk_img.view, home, tex->storage_view, 3);
            } else {
                register_bindless_texture_id(tex->gpu_id, tex->array_view ? tex->array_view : tex->vk_img.view,
                                             home, tex->storage_view);
                if (tex->array_view) {
                    register_bindless_depth_texture_id(tex->gpu_id, tex->array_view, vk_fmt, view_aspect, home);
                }
                if (tex->cube_view) register_bindless_texture_id(tex->gpu_id, tex->cube_view, home, VK_NULL_HANDLE, 4);
            }
            static std::atomic<uint32_t> s_special_logs{0};
            if ((is_3d || cube_type) && s_special_logs.fetch_add(1, std::memory_order_relaxed) < 12) {
                CYP_LOGI(kTag, "Texture id=0x%llx type=%llu %ux%ux%u layers=%u mips=%u fmt=%d -> binding %u%s",
                         static_cast<unsigned long long>(tex->gpu_id), static_cast<unsigned long long>(tex->texture_type),
                         tex->vk_img.width, tex->vk_img.height, tex->vk_img.depth, tex->vk_img.array_layers,
                         tex->vk_img.mip_levels, static_cast<int>(vk_fmt), is_3d ? 3u : 0u,
                         tex->cube_view ? " + 4 (cube)" : "");
            }
        }
    }
    return tex;
}

// A view's size is that of its first mip (Metal), not of the parent image.
uint64_t tex_width(CypMTLTexture* t, objc::SEL) {
    return t ? std::max<uint64_t>(1, (t->vk_img.width ? t->vk_img.width : t->width) >> t->view_base_mip) : 0;
}
uint64_t tex_height(CypMTLTexture* t, objc::SEL) {
    return t ? std::max<uint64_t>(1, (t->vk_img.height ? t->vk_img.height : t->height) >> t->view_base_mip) : 0;
}
uint64_t tex_depth(CypMTLTexture* t, objc::SEL) {
    if (!t) return 1;
    return t->vk_img.depth > 1 ? std::max<uint64_t>(1, t->vk_img.depth >> t->view_base_mip) : t->depth;
}
// Mip levels / image layers a texture spans: a view's own range, else the whole image.
uint32_t tex_level_span(const CypMTLTexture* t) {
    if (t->view_levels) return t->view_levels;
    const uint32_t n = t->vk_img.image != VK_NULL_HANDLE ? t->vk_img.mip_levels : static_cast<uint32_t>(t->mipmap_level_count);
    return std::max(1u, n);
}
uint32_t tex_layer_span(const CypMTLTexture* t) {
    if (t->vk_img.depth > 1) return 1;
    if (t->view_layers) return t->view_layers;
    return std::max(1u, t->vk_img.image != VK_NULL_HANDLE ? t->vk_img.array_layers : static_cast<uint32_t>(t->array_length));
}
uint64_t tex_mipmap_level_count(CypMTLTexture* t, objc::SEL) {
    return t ? (t->view_levels ? t->view_levels : t->mipmap_level_count) : 1;
}
uint64_t tex_array_length(CypMTLTexture* t, objc::SEL) {
    if (!t) return 1;
    if (!t->view_layers) return t->array_length;
    switch (t->texture_type) {
        case 1: case 3: case 8: return t->view_layers;                     // 1D / 2D / 2D multisample arrays
        case 6: return std::max(1u, t->view_layers / 6);                   // cube array: cubes
        default: return 1;                                                 // 1D, 2D, cube, 3D
    }
}
uint64_t tex_pixel_format(CypMTLTexture* t, objc::SEL) { return t ? t->mtl_pixel_format : 0; }
void* tex_new_view(CypMTLTexture* t, objc::SEL, uint64_t fmt, uint64_t type, NSRange levels, NSRange slices) {
    auto* v = static_cast<CypMTLTexture*>(objc::alloc_object(g_cls_texture, sizeof(CypMTLTexture)));
    if (fmt) audit_format_use(fmt, 8u | 1u, "newTextureView");
    if (t) {
        *v = *t;
        v->mtl_pixel_format = fmt ? fmt : t->mtl_pixel_format;
        v->texture_type = type ? type : t->texture_type;
        v->pending_acquire_sem = VK_NULL_HANDLE;  // owned by the parent swapchain texture
        v->own_mask = 0;  // copied from the parent: ownership is recomputed below
    }
    v->gpu_id = alloc_texture_id();
    objc::set_object_dtor(v, &mtl_texture_dtor);
    if (t && t->vk_img.image != VK_NULL_HANDLE && g_vk && g_vk->device() != VK_NULL_HANDLE) {
        VkFormat vk_fmt = mtl_pixel_format_to_vk(v->mtl_pixel_format);
        bool is_depth = vk_format_is_depth(vk_fmt);
        auto in_class = [&](VkFormat a, VkFormat b) {
            const std::vector<VkFormat> cls = vk::reinterpret_view_formats(a);
            return std::find(cls.begin(), cls.end(), b) != cls.end();
        };
        if (vk_fmt != t->vk_img.format && !(t->mutable_srgb && formats_view_compatible(vk_fmt, t->vk_img.format)) &&
            !(t->mutable_any && in_class(t->vk_img.format, vk_fmt))) {
            static std::atomic<uint32_t> s_fmt_warn{0};
            if (s_fmt_warn.fetch_add(1, std::memory_order_relaxed) < 10) {
                CYP_LOGW(kTag, "Texture view format %d differs from image format %d (MTL %llu -> %llu, texture usage "
                         "0x%llx, %llux%llu); the image cannot be viewed in it, using the image format for the view",
                         static_cast<int>(vk_fmt), static_cast<int>(t->vk_img.format),
                         static_cast<unsigned long long>(t->mtl_pixel_format),
                         static_cast<unsigned long long>(v->mtl_pixel_format),
                         static_cast<unsigned long long>(t->usage), static_cast<unsigned long long>(t->width),
                         static_cast<unsigned long long>(t->height));
            }
            vk_fmt = t->vk_img.format;
            is_depth = vk_format_is_depth(vk_fmt);
        }
        VkImageAspectFlags aspect = is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        // X32_Stencil8 / X24_Stencil8 / Stencil8 views read the stencil plane.
        if (v->mtl_pixel_format == 261 || v->mtl_pixel_format == 262 || vk_fmt == VK_FORMAT_S8_UINT) {
            aspect = VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        // Ranges are relative to `t`, which may itself be a view starting at view_base_mip/layer.
        uint32_t base_mip = t->view_base_mip + (levels.length ? static_cast<uint32_t>(levels.location) : 0);
        uint32_t base_layer = t->view_base_layer + (slices.length ? static_cast<uint32_t>(slices.location) : 0);
        uint32_t mips = levels.length ? static_cast<uint32_t>(levels.length) : t->vk_img.mip_levels;
        uint32_t layers = slices.length ? static_cast<uint32_t>(slices.length) : t->vk_img.array_layers;
        if (base_mip >= t->vk_img.mip_levels || base_layer >= t->vk_img.array_layers) {
            CYP_LOGW(kTag, "newTextureViewWithPixelFormat: levels %u+%u / slices %u+%u outside texture (%u mips, %u layers)",
                     base_mip, mips, base_layer, layers, t->vk_img.mip_levels, t->vk_img.array_layers);
            base_mip = 0;
            base_layer = 0;
        }
        mips = std::min(mips, t->vk_img.mip_levels - base_mip);
        layers = std::min(layers, t->vk_img.array_layers - base_layer);
        v->view_base_mip = base_mip;
        v->view_base_layer = t->vk_img.depth > 1 ? 0 : base_layer;
        v->view_levels = std::max(1u, mips);
        v->view_layers = t->vk_img.depth > 1 ? 1u : std::max(1u, layers);
        const VkImageLayout home = v->storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        v->storage_view = VK_NULL_HANDLE;
        v->cube_view = VK_NULL_HANDLE;
        // Sampled views of an EXTENDED_USAGE sRGB image must not carry STORAGE; storage goes through UNORM.
        const VkImageUsageFlags vusage = view_usage_for(t, vk_fmt);
        // sRGB <-> UNORM view of a MUTABLE image: render passes / pipelines see the view's own format.
        v->vk_img.format = vk_fmt;
        const VkFormat storage_fmt = t->mutable_srgb ? srgb_to_unorm(vk_fmt) : vk_fmt;
        note_slot_live(v);
        if (t->vk_img.depth > 1) {
            // View of a 3D texture: only a 3D view of the same image is valid (no 2D-array aliasing).
            VkImageView v3d = create_2d_array_view(t->vk_img.image, vk_fmt, aspect, mips, 1, base_mip, 0,
                                                   VK_IMAGE_VIEW_TYPE_3D, vusage);
            v->array_view = VK_NULL_HANDLE;
            v->vk_img.view = v3d ? v3d : t->vk_img.view;
            if (t->storage && format_supports_storage(storage_fmt)) {
                v->storage_view = create_2d_array_view(t->vk_img.image, storage_fmt, aspect, 1, 1, base_mip, 0,
                                                       VK_IMAGE_VIEW_TYPE_3D);
            }
            register_bindless_texture_id(v->gpu_id, v->vk_img.view, home, v->storage_view, 3);
        } else {
            VkImageView new_arr = create_2d_array_view(t->vk_img.image, vk_fmt, aspect, mips, layers, base_mip, base_layer,
                                                       VK_IMAGE_VIEW_TYPE_2D_ARRAY, vusage,
                                                       v->mtl_pixel_format == 1 /* A8Unorm */);
            v->array_view = new_arr ? new_arr : t->array_view;
            if (t->storage && !is_depth && format_supports_storage(storage_fmt)) {
                v->storage_view = create_2d_array_view(t->vk_img.image, storage_fmt, aspect, 1, layers, base_mip, base_layer);
            }
            register_bindless_texture_id(v->gpu_id, v->array_view ? v->array_view : v->vk_img.view, home, v->storage_view);
            if (new_arr) register_bindless_depth_texture_id(v->gpu_id, new_arr, vk_fmt, aspect, home);
            if (t->cube_view && (v->texture_type == 5 || v->texture_type == 6) && layers >= 6 && (layers % 6) == 0) {
                v->cube_view = create_2d_array_view(t->vk_img.image, vk_fmt, aspect, mips, layers, base_mip, base_layer,
                                                    VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, vusage);
                if (v->cube_view) register_bindless_texture_id(v->gpu_id, v->cube_view, home, VK_NULL_HANDLE, 4);
            }
        }
        // Views created here belong to the shared image; duplicates of the parent's handles (fallbacks
        // above) are deduplicated when the image is destroyed.
        image_owner_add_view(v, {v->vk_img.view, v->array_view, v->storage_view, v->cube_view});
        v->own_mask |= kTexOwnSlot;
    }
    return v;
}
void* tex_new_view_fmt(CypMTLTexture* t, objc::SEL, uint64_t fmt) {
    return tex_new_view(t, nullptr, fmt, t ? t->texture_type : 2, {}, {});
}

// --- Library & Functions ---
// make_object: `parsed` (a copy of every function's bitcode) is destroyed when the game releases the library.
// Until 0.1.95 the object was freed without running its destructor.
CypMTLLibrary* alloc_mtl_library() {
    return objc::make_object<CypMTLLibrary>(g_cls_library);
}

void* dev_new_library_with_data(CypMTLDevice*, objc::SEL, void* dispatch_data, void** /*error*/) {
    if (!dispatch_data) return nullptr;
    const uint8_t* bytes = nullptr;
    size_t size = 0;
    if (!darwin_dispatch_data_get(dispatch_data, &bytes, &size)) {
        CYP_LOGE(kTag, "newLibraryWithData: %p is not a dispatch_data object of this runtime", dispatch_data);
        return nullptr;
    }
    auto* lib = alloc_mtl_library();
    std::string err;
    if (!parse_metallib(bytes, size, lib->parsed, err)) {
        // Also support raw SPIR-V or raw LLVM bitcode directly in test payloads
        if (size >= 20) {
            MetallibFunction fn;
            fn.name = "main";
            fn.stage = ShaderStage::Vertex;
            fn.bitcode.assign(bytes, bytes + size);
            lib->parsed.functions.push_back(std::move(fn));
        } else {
            CYP_LOGE(kTag, "newLibraryWithData failed: %s", err.c_str());
            objc::release_object(lib);
            return nullptr;
        }
    }
    return lib;
}

void* dev_new_library_with_file(CypMTLDevice*, objc::SEL, void* ns_path, void** /*error*/) {
    auto* path_str = objc::cyp_objc_msgSend(ns_path, objc::register_selector("UTF8String"));
    const char* path = reinterpret_cast<const char*>(path_str);
    CYP_LOGI(kTag, "newLibraryWithFile: %s", path ? path : "<null>");
    auto* lib = alloc_mtl_library();
    if (path) {
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (ifs) {
            auto sz = ifs.tellg();
            if (sz > 0) {
                std::vector<uint8_t> bytes(static_cast<size_t>(sz));
                ifs.seekg(0);
                if (ifs.read(reinterpret_cast<char*>(bytes.data()), sz)) {
                    std::string err;
                    if (!parse_metallib(bytes.data(), bytes.size(), lib->parsed, err)) {
                        CYP_LOGW(kTag, "newLibraryWithFile parse warning: %s", err.c_str());
                    }
                }
            }
        }
    }
    return lib;
}

void* dev_new_library_with_url(CypMTLDevice* self, objc::SEL sel, void* ns_url, void** error) {
    if (!ns_url) return nullptr;
    void* ns_path = objc::cyp_objc_msgSend(ns_url, objc::register_selector("path"));
    return dev_new_library_with_file(self, sel, ns_path, error);
}

void* dev_new_default_library(CypMTLDevice*, objc::SEL) {
    CYP_LOGI(kTag, "newDefaultLibrary called");
    return alloc_mtl_library();
}

void* dev_new_default_library_bundle(CypMTLDevice* self, objc::SEL sel, void*, void**) {
    return dev_new_default_library(self, sel);
}

std::vector<uint8_t> make_stub_spirv_bytes(ShaderStage stage) {
    SpirvBuilder spv;
    spv.add_capability(1 /* Shader */);
    spv.import_ext_inst("GLSL.std.450");
    spv.set_memory_model(0 /* Logical */, 1 /* GLSL450 */);
    uint32_t t_void = spv.type_void();
    uint32_t t_f32 = spv.type_float(32);
    uint32_t t_v4f32 = spv.type_vector(t_f32, 4);
    uint32_t t_fn = spv.type_function(t_void, {});
    uint32_t main_id = spv.alloc_id();
    if (stage == ShaderStage::Vertex) {
        uint32_t t_ptr = spv.type_pointer(3, t_v4f32);
        uint32_t out_pos = spv.add_variable(t_ptr, 3);
        spv.add_decorate(out_pos, 11, {0});
        spv.add_entry_point(0, main_id, "main", {out_pos});
        spv.begin_function(t_void, main_id, t_fn);
        spv.add_label();
        uint32_t c0 = spv.const_f32(0.0f);
        uint32_t c1 = spv.const_f32(1.0f);
        spv.emit_op(62, {out_pos, spv.const_composite(t_v4f32, {c0, c0, c0, c1})});
        spv.emit_op(253, {});
        spv.end_function();
    } else if (stage == ShaderStage::Fragment) {
        uint32_t t_ptr = spv.type_pointer(3, t_v4f32);
        uint32_t out_col = spv.add_variable(t_ptr, 3);
        spv.add_decorate(out_col, 30, {0});
        spv.add_entry_point(4, main_id, "main", {out_col});
        spv.add_execution_mode(main_id, 7);
        spv.begin_function(t_void, main_id, t_fn);
        spv.add_label();
        uint32_t c0 = spv.const_f32(0.0f);
        spv.emit_op(62, {out_col, spv.const_composite(t_v4f32, {c0, c0, c0, c0})});
        spv.emit_op(253, {});
        spv.end_function();
    } else {
        spv.add_entry_point(5, main_id, "main", {});
        spv.add_execution_mode(main_id, 17, {1, 1, 1});
        spv.begin_function(t_void, main_id, t_fn);
        spv.add_label();
        spv.emit_op(253, {});
        spv.end_function();
    }
    auto words = spv.finalize();
    std::vector<uint8_t> bytes(words.size() * sizeof(uint32_t));
    std::memcpy(bytes.data(), words.data(), bytes.size());
    return bytes;
}

// 0 = float / normalized, 1 = unsigned integer, 2 = signed integer color format.
uint32_t vk_color_format_numeric_kind(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8_UINT: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_B8G8R8A8_UINT:
        case VK_FORMAT_A8B8G8R8_UINT_PACK32: case VK_FORMAT_A2R10G10B10_UINT_PACK32:
        case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16G16_UINT:
        case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32G32_UINT:
        case VK_FORMAT_R32G32B32_UINT: case VK_FORMAT_R32G32B32A32_UINT:
            return 1;
        case VK_FORMAT_R8_SINT: case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_B8G8R8A8_SINT:
        case VK_FORMAT_A8B8G8R8_SINT_PACK32: case VK_FORMAT_A2R10G10B10_SINT_PACK32:
        case VK_FORMAT_A2B10G10R10_SINT_PACK32: case VK_FORMAT_R16_SINT: case VK_FORMAT_R16G16_SINT:
        case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32G32_SINT:
        case VK_FORMAT_R32G32B32_SINT: case VK_FORMAT_R32G32B32A32_SINT:
            return 2;
        default:
            return 0;
    }
}

// G-buffer null-FS experiment (marker cyport_gbuffer_null_fs): a fragment shader that stands in for `fs` with
// the same varying inputs and interpolation, sums them (so the driver keeps every vertex output the game's shader
// receives: the vertex side costs the same) and writes the sum to every color slot of `sig`, typed for the slot's
// format. No texture reads, no memory loads, no discard, no depth export. What it measures: the time the game's
// fragment shaders add to a G-buffer pass ("GPU rt" us/draw with and without the marker).
// fs == nullptr: no inputs (paired with build_null_vs_spirv, which has no outputs).
std::vector<uint32_t> build_null_fs_spirv(const CypMTLFunction* fs, const RtSignature& sig) {
    const uint32_t in_mask = fs ? fs->frag_input_mask : 0;
    const uint32_t int_mask = fs ? fs->frag_input_int_mask : 0;
    const uint32_t flat_mask = fs ? fs->frag_input_flat_mask : 0;
    const uint32_t noperspective_mask = fs ? fs->frag_input_noperspective_mask : 0;
    const uint32_t centroid_mask = fs ? fs->frag_input_centroid_mask : 0;
    const uint32_t sample_mask = fs ? fs->frag_input_sample_mask : 0;
    SpirvBuilder spv;
    spv.add_capability(1 /* Shader */);
    if (sample_mask) spv.add_capability(35 /* SampleRateShading */);
    spv.set_memory_model(0 /* Logical */, 1 /* GLSL450 */);
    const uint32_t t_void = spv.type_void();
    const uint32_t t_f32 = spv.type_float(32);
    const uint32_t t_u32 = spv.type_int(32, 0);
    const uint32_t t_i32 = spv.type_int(32, 1);
    const uint32_t t_v4f = spv.type_vector(t_f32, 4);
    const uint32_t t_v4u = spv.type_vector(t_u32, 4);
    const uint32_t t_v4i = spv.type_vector(t_i32, 4);
    const uint32_t t_fn = spv.type_function(t_void, {});
    const uint32_t main_id = spv.alloc_id();
    std::vector<uint32_t> iface;
    std::vector<std::pair<uint32_t, bool>> ins;  // (variable, is_int)
    for (uint32_t loc = 0; loc < 32; ++loc) {
        const uint32_t bit = 1u << loc;
        if (!(in_mask & bit)) continue;
        const bool is_int = (int_mask & bit) != 0;
        const uint32_t v = spv.add_variable(spv.type_pointer(1 /* Input */, is_int ? t_v4u : t_v4f), 1);
        spv.add_decorate(v, 30 /* Location */, {loc});
        if (is_int || (flat_mask & bit)) spv.add_decorate(v, 14 /* Flat */);
        if (noperspective_mask & bit) spv.add_decorate(v, 13 /* NoPerspective */);
        if (centroid_mask & bit) spv.add_decorate(v, 16 /* Centroid */);
        if (sample_mask & bit) spv.add_decorate(v, 17 /* Sample */);
        iface.push_back(v);
        ins.emplace_back(v, is_int);
    }
    std::vector<std::pair<uint32_t, uint32_t>> outs;  // (variable, numeric kind)
    for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
        if (sig.color[i] == VK_FORMAT_UNDEFINED) continue;
        const uint32_t kind = vk_color_format_numeric_kind(sig.color[i]);
        const uint32_t t = kind == 1 ? t_v4u : (kind == 2 ? t_v4i : t_v4f);
        const uint32_t v = spv.add_variable(spv.type_pointer(3 /* Output */, t), 3);
        spv.add_decorate(v, 30 /* Location */, {i});
        iface.push_back(v);
        outs.emplace_back(v, kind);
    }
    spv.add_entry_point(4 /* Fragment */, main_id, "main", iface);
    spv.add_execution_mode(main_id, 7 /* OriginUpperLeft */);
    spv.begin_function(t_void, main_id, t_fn);
    spv.add_label();
    const uint32_t c0 = spv.const_f32(0.0f);
    uint32_t acc = spv.const_composite(t_v4f, {c0, c0, c0, c0});
    for (const auto& [var, is_int] : ins) {
        uint32_t val = spv.alloc_id();
        spv.emit_op(61 /* OpLoad */, {is_int ? t_v4u : t_v4f, val, var});
        if (is_int) {
            const uint32_t f = spv.alloc_id();
            spv.emit_op(124 /* OpBitcast */, {t_v4f, f, val});
            val = f;
        }
        const uint32_t sum = spv.alloc_id();
        spv.emit_op(129 /* OpFAdd */, {t_v4f, sum, acc, val});
        acc = sum;
    }
    for (const auto& [var, kind] : outs) {
        uint32_t val = acc;
        if (kind != 0) {
            val = spv.alloc_id();
            spv.emit_op(124 /* OpBitcast */, {kind == 1 ? t_v4u : t_v4i, val, acc});
        }
        spv.emit_op(62 /* OpStore */, {var, val});
    }
    spv.emit_op(253 /* OpReturn */, {});
    spv.end_function();
    return spv.finalize();
}

// G-buffer null-VS experiment (marker cyport_gbuffer_null_vs): every vertex at (2, 2, 2, 1), outside the clip
// volume, so each primitive is rejected before rasterization. Reads no attributes, no descriptors, no push
// constants. What a draw still costs with it: command processing, state and descriptor binding, vertex launch and
// primitive setup, the binning pass: the fixed part of the draw.
std::vector<uint32_t> build_null_vs_spirv() {
    SpirvBuilder spv;
    spv.add_capability(1 /* Shader */);
    spv.set_memory_model(0 /* Logical */, 1 /* GLSL450 */);
    const uint32_t t_void = spv.type_void();
    const uint32_t t_f32 = spv.type_float(32);
    const uint32_t t_v4f = spv.type_vector(t_f32, 4);
    const uint32_t t_fn = spv.type_function(t_void, {});
    const uint32_t main_id = spv.alloc_id();
    const uint32_t out_pos = spv.add_variable(spv.type_pointer(3 /* Output */, t_v4f), 3);
    spv.add_decorate(out_pos, 11 /* BuiltIn */, {0 /* Position */});
    const uint32_t out_psize = spv.add_variable(spv.type_pointer(3 /* Output */, t_f32), 3);
    spv.add_decorate(out_psize, 11 /* BuiltIn */, {1 /* PointSize */});  // in case the topology is a point list
    spv.add_entry_point(0 /* Vertex */, main_id, "main", {out_pos, out_psize});
    spv.begin_function(t_void, main_id, t_fn);
    spv.add_label();
    const uint32_t c1 = spv.const_f32(1.0f);
    const uint32_t c2 = spv.const_f32(2.0f);
    spv.emit_op(62 /* OpStore */, {out_pos, spv.const_composite(t_v4f, {c2, c2, c2, c1})});
    spv.emit_op(62 /* OpStore */, {out_psize, c1});
    spv.emit_op(253 /* OpReturn */, {});
    spv.end_function();
    return spv.finalize();
}

// --- Shader diagnostics: fallback tagging and SPIR-V / AIR dumps ---
bool psolib_load_fn(const std::string& dir, uint64_t key, MetallibFunction& out);  // PSO library, below
void drop_fn_sources(CypMTLFunction* fn);

// Ray tracing hooks, defined in metal_runtime_raytracing.inl.
namespace rt {
VkPipelineLayout pipeline_layout();
bool bind_top_level_locked(VkCommandBuffer cmd);
bool bitcode_traces_rays(const std::vector<uint8_t>& bc);
void pso_release(CypMTLComputePipelineState* pso);
void* new_pipeline_state(CypMTLDevice* dev, CypMTLFunction* kernel, objc::ObjcObject* linked, void** err);
}  // namespace rt

CypMTLFunction* valid_fn(CypMTLFunction* f) {
    return (f && f->isa == g_cls_function) ? f : nullptr;
}

const char* fn_name_or(CypMTLFunction* f, const char* dflt) {
    f = valid_fn(f);
    return (f && !f->meta.name.empty()) ? f->meta.name.c_str() : dflt;
}

size_t fn_words(CypMTLFunction* f) {
    f = valid_fn(f);
    return f ? f->spirv_words : 0;
}

const char* fn_tag(CypMTLFunction* f) {
    f = valid_fn(f);
    if (!f) return "";
    if (f->is_fallback) return "[FALLBACK]";
    if (f->is_passthrough) return "[passthrough]";
    return "";
}

bool ensure_dump_dir_locked() {
    if (g_dump_dir_ready) return true;
    if (g_dump_dir_failed || g_debug_opts.dump_dir.empty()) return false;
    const std::string& dir = g_debug_opts.dump_dir;
    for (size_t pos = 0; pos != std::string::npos;) {
        pos = dir.find('/', pos + 1);
        std::string part = dir.substr(0, pos);
        if (!part.empty()) ::mkdir(part.c_str(), 0775);
    }
    struct stat st {};
    if (::stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        g_dump_dir_ready = true;
        CYP_LOGI(kTag, "Shader dump dir ready: %s", dir.c_str());
        return true;
    }
    g_dump_dir_failed = true;
    CYP_LOGW(kTag, "Shader dump dir unavailable: %s (errno=%d) - dumps disabled", dir.c_str(), errno);
    return false;
}

bool write_binary_file(const std::string& path, const void* data, size_t size) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    return static_cast<bool>(f);
}

std::string sanitize_file_part(const std::string& s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                  c == '_' || c == '-' || c == '.';
        out.push_back(ok ? c : '_');
    }
    if (out.empty()) out = "unnamed";
    if (out.size() > 64) out.resize(64);
    return out;
}

// Writes <seq>_<name>_<stage>_<hash>[_FALLBACK].spv (+ .air.bc for AIR functions) once per function.
void dump_function_locked(CypMTLFunction* fn, const char* why) {
    fn = valid_fn(fn);
    if (!fn || fn->dumped || !ensure_dump_dir_locked()) return;
    fn->dumped = true;
    char prefix[160];
    std::snprintf(prefix, sizeof(prefix), "%04u_%s_%s_%s%s", ++g_dump_seq,
                  sanitize_file_part(fn->meta.name).c_str(), shader_stage_tag(fn->meta.stage),
                  shader_hash_hex(fn->meta).c_str(), fn->is_fallback ? "_FALLBACK" : "");
    const std::string base = g_debug_opts.dump_dir + "/" + prefix;
    // The function may no longer hold its SPIR-V / AIR (drop_fn_sources): read them back from the SPIR-V disk cache
    // and the PSO library.
    std::vector<uint32_t> spv_tmp;
    const std::vector<uint32_t>* spv = &fn->spirv;
    if (fn->spirv.empty() && !fn->spv_cache_path.empty() && read_cached_spirv(fn->spv_cache_path, spv_tmp)) {
        spv = &spv_tmp;
    }
    MetallibFunction air_tmp;
    const std::vector<uint8_t>* air = &fn->meta.bitcode;
    if (fn->meta.bitcode.empty() && fn->lib_key &&
        psolib_load_fn(g_debug_opts.pso_library_dir, fn->lib_key, air_tmp)) {
        air = &air_tmp.bitcode;
    }
    bool spv_ok = spv->empty() || write_binary_file(base + ".spv", spv->data(), spv->size() * sizeof(uint32_t));
    bool air_ok = true;
    if (!fn->is_passthrough && !air->empty()) {
        air_ok = write_binary_file(base + ".air.bc", air->data(), air->size());
    }
    if (spv_ok && air_ok) {
        CYP_LOGI(kTag, "Shader dump (%s): %s.{spv%s} spirv_words=%zu air_bytes=%zu%s",
                 why, base.c_str(), fn->is_passthrough ? "" : ",air.bc", spv->size(),
                 air->size(), fn->is_fallback ? " [FALLBACK stub]" : "");
    } else {
        CYP_LOGW(kTag, "Shader dump (%s) write failed: %s (spv=%d air=%d errno=%d)",
                 why, base.c_str(), spv_ok ? 1 : 0, air_ok ? 1 : 0, errno);
    }
}

// Logs every distinct PSO the first time it is bound inside a swapchain pass and dumps its shaders.
void note_swapchain_pso(CypMTLRenderPipelineState* pso) {
    static std::unordered_set<const void*> s_seen;
    std::lock_guard lock(g_dump_mtx);
    if (!s_seen.insert(pso).second) return;
    CYP_LOGI(kTag, "SWAP PSO first use #%zu: pso=%p vs=%s(%zu)%s fs=%s(%zu)%s",
             s_seen.size(), static_cast<void*>(pso),
             fn_name_or(pso->vertex_fn, "stub"), fn_words(pso->vertex_fn), fn_tag(pso->vertex_fn),
             fn_name_or(pso->fragment_fn, "stub"), fn_words(pso->fragment_fn), fn_tag(pso->fragment_fn));
    dump_function_locked(pso->vertex_fn, "swapchain-pass");
    dump_function_locked(pso->fragment_fn, "swapchain-pass");
}

void log_shader_translation_stats() {
    ShaderTranslationStats s;
    get_shader_translation_stats(s, 10);
    CYP_LOGI(kTag,
             "Shader stats: vs ok/fb=%llu/%llu fs ok/fb=%llu/%llu cs ok/fb=%llu/%llu other ok/fb=%llu/%llu "
             "passthrough=%llu swap_debug_vs_overrides=%llu",
             static_cast<unsigned long long>(s.translated[0]), static_cast<unsigned long long>(s.fallback[0]),
             static_cast<unsigned long long>(s.translated[1]), static_cast<unsigned long long>(s.fallback[1]),
             static_cast<unsigned long long>(s.translated[2]), static_cast<unsigned long long>(s.fallback[2]),
             static_cast<unsigned long long>(s.translated[3]), static_cast<unsigned long long>(s.fallback[3]),
             static_cast<unsigned long long>(s.passthrough),
             static_cast<unsigned long long>(g_swap_debug_vs_overrides.load(std::memory_order_relaxed)));
    uint64_t cache_hits = 0, cache_stores = 0;
    get_shader_disk_cache_stats(cache_hits, cache_stores);
    CYP_LOGI(kTag, "Shader disk cache v%u: hits=%llu stores=%llu", kShaderCacheVersion,
             static_cast<unsigned long long>(cache_hits), static_cast<unsigned long long>(cache_stores));
    for (size_t i = 0; i < s.top_reasons.size(); ++i) {
        CYP_LOGI(kTag, "  fallback reason #%zu x%llu: %s", i + 1,
                 static_cast<unsigned long long>(s.top_reasons[i].second), s.top_reasons[i].first.c_str());
    }
}

void* dev_new_library_with_source(CypMTLDevice*, objc::SEL, void* src_nsstr, void*, void**) {
    const char* src = src_nsstr ? reinterpret_cast<const char* (*)(void*, objc::SEL)>(objc::cyp_objc_msgSend)(
                                      src_nsstr, objc::register_selector("UTF8String"))
                                : nullptr;
    auto* lib = alloc_mtl_library();
    if (src) {
        struct KnownFn { const char* name; ShaderStage stage; };
        const KnownFn known[] = {
            {"CopyBufferCompute", ShaderStage::Compute},
            {"CopyBufferRender", ShaderStage::Vertex},
            {"ClearBufferCompute", ShaderStage::Compute},
            {"ClearBufferRender", ShaderStage::Vertex},  // `vertex void ClearBufferRender` in the source
        };
        size_t real = 0;
        for (const auto& kf : known) {
            if (std::strstr(src, kf.name)) {
                MetallibFunction fn;
                fn.name = kf.name;
                fn.stage = kf.stage;
                const auto words = build_buffer_util_spirv(kf.name);
                if (!words.empty()) {
                    fn.bitcode.resize(words.size() * sizeof(uint32_t));
                    std::memcpy(fn.bitcode.data(), words.data(), fn.bitcode.size());
                    ++real;
                } else {
                    CYP_LOGW(kTag, "newLibraryWithSource: no implementation for %s, using a no-op stub", kf.name);
                    fn.bitcode = make_stub_spirv_bytes(kf.stage);
                }
                lib->parsed.functions.push_back(std::move(fn));
            }
        }
        CYP_LOGI(kTag, "newLibraryWithSource(len=%zu) synthesized %zu buffer utility functions (%zu real implementations)",
                 std::strlen(src), lib->parsed.functions.size(), real);
        if (lib->parsed.functions.empty()) {
            CYP_LOGW(kTag, "newLibraryWithSource: unknown source, no functions synthesized: %.200s", src);
        }
    }
    return lib;
}

struct MTLSizeAndAlign {
    uint64_t size;
    uint64_t align;
};

MTLSizeAndAlign dev_heap_size_and_align(CypMTLDevice*, objc::SEL, uint64_t len) {
    uint64_t aligned = (len + 255ULL) & ~255ULL;
    return {aligned > 0 ? aligned : 256ULL, 256ULL};
}

// heapTextureSizeAndAlignWithDescriptor: the game also sizes texture READBACK buffers with it. A fixed 64 KiB
// answer made copyFromTexture:toBuffer: of a 456x256 RGBA8 texture (466944 bytes) overflow its 65536-byte buffer
// (0.1.13 logs: "destination too small", copy skipped). Report the real footprint of all mips/slices.
MTLSizeAndAlign dev_heap_tex_size_and_align(CypMTLDevice*, objc::SEL, CypMTLTextureDescriptor* d) {
    constexpr uint64_t kAlign = 4096;
    if (!d) return {65536ULL, kAlign};
    uint32_t blk_bytes = 4, blk_dim = 1;
    vk_format_block_info(mtl_pixel_format_to_vk(d->pixel_format), blk_bytes, blk_dim);
    const uint64_t type = d->texture_type;
    const bool is_3d = type == 7;
    uint64_t slices = std::max<uint64_t>(1, d->array_length);
    if (type == 5 || type == 6) slices *= 6;  // Cube / CubeArray
    const uint64_t samples = std::max<uint64_t>(1, d->sample_count);
    const uint32_t mips = static_cast<uint32_t>(std::clamp<uint64_t>(d->mipmap_level_count, 1, 16));
    uint64_t total = 0;
    for (uint32_t m = 0; m < mips; ++m) {
        const uint64_t w = std::max<uint64_t>(1, d->width >> m);
        const uint64_t h = std::max<uint64_t>(1, d->height >> m);
        const uint64_t dz = is_3d ? std::max<uint64_t>(1, d->depth >> m) : 1;
        const uint64_t row = ((w + blk_dim - 1) / blk_dim) * blk_bytes;
        total += row * ((h + blk_dim - 1) / blk_dim) * dz;
    }
    total *= slices * samples;
    total = (std::max<uint64_t>(total, 1) + kAlign - 1) & ~(kAlign - 1);
    return {total, kAlign};
}

void* dev_new_opaque_obj(CypMTLDevice*, objc::SEL) {
    return objc::alloc_object(objc::lookup_class("NSObject"), sizeof(objc::ObjcObject));
}

// --- Vertex input: MTLVertexDescriptor -> VkPipelineVertexInputStateCreateInfo ---------------------------
// Input Locations a translated vertex shader reads (non-BuiltIn Input variables) and their numeric class; for a
// fragment shader, its varying inputs and their interpolation (frag_input_*).
void scan_spirv_vertex_inputs(const std::vector<uint32_t>& spv, CypMTLFunction* fn) {
    fn->vertex_input_mask = fn->vertex_input_int_mask = fn->vertex_input_sint_mask = 0;
    fn->frag_input_mask = fn->frag_input_int_mask = fn->frag_input_flat_mask = 0;
    fn->frag_input_noperspective_mask = fn->frag_input_centroid_mask = fn->frag_input_sample_mask = 0;
    const bool fragment = fn->meta.stage == ShaderStage::Fragment;
    if (spv.size() < 5 || (fn->meta.stage != ShaderStage::Vertex && !fragment)) return;
    std::unordered_map<uint32_t, uint32_t> loc, ptr_pointee, vec_comp, int_sign;
    std::unordered_map<uint32_t, uint32_t> interp;  // bit 0 Flat, 1 NoPerspective, 2 Centroid, 3 Sample
    std::unordered_set<uint32_t> builtin;
    std::vector<std::pair<uint32_t, uint32_t>> vars;  // (variable id, pointer type id)
    for (size_t i = 5; i < spv.size();) {
        const uint32_t op = spv[i] & 0xFFFF, wc = spv[i] >> 16;
        if (wc == 0 || i + wc > spv.size() || op == 54 /*OpFunction: globals end*/) break;
        const uint32_t* a = &spv[i + 1];
        switch (op) {
            case 71:  // OpDecorate
                if (wc >= 4 && a[1] == 30) loc[a[0]] = a[2];
                else if (wc >= 3 && a[1] == 11) builtin.insert(a[0]);
                else if (wc >= 3 && a[1] == 14) interp[a[0]] |= 1u;
                else if (wc >= 3 && a[1] == 13) interp[a[0]] |= 2u;
                else if (wc >= 3 && a[1] == 16) interp[a[0]] |= 4u;
                else if (wc >= 3 && a[1] == 17) interp[a[0]] |= 8u;
                break;
            case 21: if (wc >= 4) int_sign[a[0]] = a[2]; break;                    // OpTypeInt
            case 23: if (wc >= 4) vec_comp[a[0]] = a[1]; break;                    // OpTypeVector
            case 32: if (wc >= 4 && a[1] == 1) ptr_pointee[a[0]] = a[2]; break;    // OpTypePointer Input
            case 59: if (wc >= 4 && a[2] == 1) vars.emplace_back(a[1], a[0]); break;  // OpVariable Input
            default: break;
        }
        i += wc;
    }
    for (const auto& [var, ptr] : vars) {
        auto li = loc.find(var);
        if (builtin.count(var) || li == loc.end() || li->second >= 32) continue;
        const uint32_t bit = 1u << li->second;
        auto pi = ptr_pointee.find(ptr);
        uint32_t comp = pi != ptr_pointee.end() ? pi->second : 0u;
        if (auto vi = vec_comp.find(comp); vi != vec_comp.end()) comp = vi->second;
        auto ii = int_sign.find(comp);
        if (fragment) {
            fn->frag_input_mask |= bit;
            if (ii != int_sign.end()) fn->frag_input_int_mask |= bit;
            const auto it = interp.find(var);
            const uint32_t f = it != interp.end() ? it->second : 0u;
            if (f & 1u) fn->frag_input_flat_mask |= bit;
            if (f & 2u) fn->frag_input_noperspective_mask |= bit;
            if (f & 4u) fn->frag_input_centroid_mask |= bit;
            if (f & 8u) fn->frag_input_sample_mask |= bit;
            continue;
        }
        fn->vertex_input_mask |= bit;
        if (pi == ptr_pointee.end()) continue;
        if (ii != int_sign.end()) {
            fn->vertex_input_int_mask |= bit;
            if (ii->second) fn->vertex_input_sint_mask |= bit;
        }
    }
}

// The game's skinned vertex shaders (vs_462a017f7dc9 in AIR: four bone indices from a uint4 attribute, three float4 rows
// of each bone matrix read from a device buffer, weights divided by dot(weights, 1)). Signature in our SPIR-V: an Input
// uvec4 variable that is loaded, and an OpDot with the constant vec4(1). Over the shader cache (14672 vertex functions,
// 4272 distinct) it marks 2212 as skinned, among them every vertex shader named as skinning in earlier analyses.
bool spirv_vs_skinned(const std::vector<uint32_t>& spv) {
    if (spv.size() < 5) return false;
    std::unordered_set<uint32_t> u32, f32, v4u, v4f, ptr_in_v4u, bone_vars, ones;
    std::unordered_map<uint32_t, uint32_t> fconst;  // id -> bits
    bool load_bone = false, dot_ones = false;
    for (size_t i = 5; i < spv.size();) {
        const uint32_t op = spv[i] & 0xFFFF, wc = spv[i] >> 16;
        if (wc == 0 || i + wc > spv.size()) break;
        const uint32_t* a = &spv[i + 1];
        switch (op) {
            case 21: if (wc >= 4 && a[1] == 32 && a[2] == 0) u32.insert(a[0]); break;  // OpTypeInt
            case 22: if (wc >= 3 && a[1] == 32) f32.insert(a[0]); break;               // OpTypeFloat
            case 23:                                                                    // OpTypeVector
                if (wc >= 4 && a[2] == 4) {
                    if (u32.count(a[1])) v4u.insert(a[0]);
                    else if (f32.count(a[1])) v4f.insert(a[0]);
                }
                break;
            case 32: if (wc >= 4 && a[1] == 1 && v4u.count(a[2])) ptr_in_v4u.insert(a[0]); break;  // OpTypePointer Input
            case 43: if (wc >= 4 && f32.count(a[0])) fconst[a[1]] = a[2]; break;                  // OpConstant
            case 44:                                                                               // OpConstantComposite
                if (wc == 7 && v4f.count(a[0])) {
                    bool all_one = true;
                    for (int k = 2; k < 6; ++k) {
                        auto it = fconst.find(a[k]);
                        all_one = all_one && it != fconst.end() && it->second == 0x3F800000u;
                    }
                    if (all_one) ones.insert(a[1]);
                }
                break;
            case 59: if (wc >= 4 && a[2] == 1 && ptr_in_v4u.count(a[0])) bone_vars.insert(a[1]); break;  // OpVariable
            case 61: if (wc >= 4 && bone_vars.count(a[2])) load_bone = true; break;                     // OpLoad
            case 148: if (wc >= 5 && (ones.count(a[2]) || ones.count(a[3]))) dot_ones = true; break;    // OpDot
            default: break;
        }
        if (load_bone && dot_ones) return true;
        i += wc;
    }
    return false;
}

struct MtlVertexFormatInfo {
    VkFormat vk = VK_FORMAT_UNDEFINED;
    uint8_t num = 0;  // 0 float / normalized, 1 uint, 2 sint
    VkFormat wide = VK_FORMAT_UNDEFINED;  // 4-component substitute for 3-component 8/16-bit formats
};
MtlVertexFormatInfo mtl_vertex_format_info(uint64_t f) {
    switch (f) {
        case 1: return {VK_FORMAT_R8G8_UINT, 1};
        case 2: return {VK_FORMAT_R8G8B8_UINT, 1, VK_FORMAT_R8G8B8A8_UINT};
        case 3: return {VK_FORMAT_R8G8B8A8_UINT, 1};
        case 4: return {VK_FORMAT_R8G8_SINT, 2};
        case 5: return {VK_FORMAT_R8G8B8_SINT, 2, VK_FORMAT_R8G8B8A8_SINT};
        case 6: return {VK_FORMAT_R8G8B8A8_SINT, 2};
        case 7: return {VK_FORMAT_R8G8_UNORM, 0};
        case 8: return {VK_FORMAT_R8G8B8_UNORM, 0, VK_FORMAT_R8G8B8A8_UNORM};
        case 9: return {VK_FORMAT_R8G8B8A8_UNORM, 0};
        case 10: return {VK_FORMAT_R8G8_SNORM, 0};
        case 11: return {VK_FORMAT_R8G8B8_SNORM, 0, VK_FORMAT_R8G8B8A8_SNORM};
        case 12: return {VK_FORMAT_R8G8B8A8_SNORM, 0};
        case 13: return {VK_FORMAT_R16G16_UINT, 1};
        case 14: return {VK_FORMAT_R16G16B16_UINT, 1, VK_FORMAT_R16G16B16A16_UINT};
        case 15: return {VK_FORMAT_R16G16B16A16_UINT, 1};
        case 16: return {VK_FORMAT_R16G16_SINT, 2};
        case 17: return {VK_FORMAT_R16G16B16_SINT, 2, VK_FORMAT_R16G16B16A16_SINT};
        case 18: return {VK_FORMAT_R16G16B16A16_SINT, 2};
        case 19: return {VK_FORMAT_R16G16_UNORM, 0};
        case 20: return {VK_FORMAT_R16G16B16_UNORM, 0, VK_FORMAT_R16G16B16A16_UNORM};
        case 21: return {VK_FORMAT_R16G16B16A16_UNORM, 0};
        case 22: return {VK_FORMAT_R16G16_SNORM, 0};
        case 23: return {VK_FORMAT_R16G16B16_SNORM, 0, VK_FORMAT_R16G16B16A16_SNORM};
        case 24: return {VK_FORMAT_R16G16B16A16_SNORM, 0};
        case 25: return {VK_FORMAT_R16G16_SFLOAT, 0};
        case 26: return {VK_FORMAT_R16G16B16_SFLOAT, 0, VK_FORMAT_R16G16B16A16_SFLOAT};
        case 27: return {VK_FORMAT_R16G16B16A16_SFLOAT, 0};
        case 28: return {VK_FORMAT_R32_SFLOAT, 0};
        case 29: return {VK_FORMAT_R32G32_SFLOAT, 0};
        case 30: return {VK_FORMAT_R32G32B32_SFLOAT, 0, VK_FORMAT_R32G32B32A32_SFLOAT};
        case 31: return {VK_FORMAT_R32G32B32A32_SFLOAT, 0};
        case 32: return {VK_FORMAT_R32_SINT, 2};
        case 33: return {VK_FORMAT_R32G32_SINT, 2};
        case 34: return {VK_FORMAT_R32G32B32_SINT, 2, VK_FORMAT_R32G32B32A32_SINT};
        case 35: return {VK_FORMAT_R32G32B32A32_SINT, 2};
        case 36: return {VK_FORMAT_R32_UINT, 1};
        case 37: return {VK_FORMAT_R32G32_UINT, 1};
        case 38: return {VK_FORMAT_R32G32B32_UINT, 1, VK_FORMAT_R32G32B32A32_UINT};
        case 39: return {VK_FORMAT_R32G32B32A32_UINT, 1};
        case 40: return {VK_FORMAT_A2B10G10R10_SNORM_PACK32, 0};
        case 41: return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 0};
        case 42: return {VK_FORMAT_B8G8R8A8_UNORM, 0};  // UChar4Normalized_BGRA
        case 45: return {VK_FORMAT_R8_UINT, 1};
        case 46: return {VK_FORMAT_R8_SINT, 2};
        case 47: return {VK_FORMAT_R8_UNORM, 0};
        case 48: return {VK_FORMAT_R8_SNORM, 0};
        case 49: return {VK_FORMAT_R16_UINT, 1};
        case 50: return {VK_FORMAT_R16_SINT, 2};
        case 51: return {VK_FORMAT_R16_UNORM, 0};
        case 52: return {VK_FORMAT_R16_SNORM, 0};
        case 53: return {VK_FORMAT_R16_SFLOAT, 0};
        case 54: return {VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0};  // FloatRG11B10
        case 55: return {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 0};   // FloatRGB9E5
        default: return {};
    }
}

bool vk_vertex_format_supported(VkFormat f) {
    static std::mutex mtx;
    static std::unordered_map<int, bool> cache;
    std::lock_guard lock(mtx);
    auto it = cache.find(static_cast<int>(f));
    if (it != cache.end()) return it->second;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(g_vk->physical_device(), f, &fp);
    const bool ok = (fp.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT) != 0;
    cache.emplace(static_cast<int>(f), ok);
    return ok;
}

// Logs `what` once per distinct text (vertex input problems repeat for every PSO of a material).
void log_vertex_input_once(const std::string& what) {
    static std::mutex mtx;
    static std::unordered_set<std::string> seen;
    {
        std::lock_guard lock(mtx);
        if (seen.size() > 256 || !seen.insert(what).second) return;
    }
    CYP_LOGW(kTag, "Vertex input: %s", what.c_str());
}

std::string encode_vertex_input(const VertexInputState& vi) {
    // "V2:" since 0.1.16 (dynamic strides). 0.1.15 wrote "V" without them: those lines count as legacy.
    std::string s = "V2:";
    char buf[64];
    if (vi.dyn_stride_mask) {
        std::snprintf(buf, sizeof(buf), "d%x,", vi.dyn_stride_mask);
        s += buf;
    }
    for (const auto& b : vi.bindings) {
        std::snprintf(buf, sizeof(buf), "b%u.%u.%u,", b.binding, b.stride, static_cast<unsigned>(b.inputRate));
        s += buf;
    }
    for (const auto& a : vi.attrs) {
        std::snprintf(buf, sizeof(buf), "a%u.%u.%d.%u,", a.location, a.binding, static_cast<int>(a.format), a.offset);
        s += buf;
    }
    return s;
}

bool decode_vertex_input(const std::string& tok, VertexInputState& vi) {
    if (tok.rfind("V2:", 0) != 0) return false;
    size_t p = 3;
    while (p < tok.size()) {
        size_t e = tok.find(',', p);
        if (e == std::string::npos) e = tok.size();
        const std::string item = tok.substr(p, e - p);
        unsigned u0 = 0, u1 = 0, u3 = 0;
        int i2 = 0;
        if (item.empty()) return false;
        if (item[0] == 'd' && std::sscanf(item.c_str(), "d%x", &u0) == 1) {
            vi.dyn_stride_mask = g_pfn_bind_vb2 ? u0 : 0;
        } else if (item[0] == 'b' && std::sscanf(item.c_str(), "b%u.%u.%d", &u0, &u1, &i2) == 3) {
            vi.bindings.push_back({u0, u1, static_cast<VkVertexInputRate>(i2)});
        } else if (item[0] == 'a' && std::sscanf(item.c_str(), "a%u.%u.%d.%u", &u0, &u1, &i2, &u3) == 4) {
            vi.attrs.push_back({u0, u1, static_cast<VkFormat>(i2), u3});
        } else {
            return false;
        }
        p = e + 1;
    }
    return true;
}

// PSOs share VertexInputState objects (the same layout is used by many materials); they live forever.
const VertexInputState* intern_vertex_input(VertexInputState&& vi) {
    static std::mutex mtx;
    static std::unordered_map<std::string, std::unique_ptr<VertexInputState>> table;
    vi.key = encode_vertex_input(vi);
    std::lock_guard lock(mtx);
    auto& slot = table[vi.key];
    if (!slot) slot = std::make_unique<VertexInputState>(std::move(vi));
    return slot.get();
}

// Vertex input state for `vs` reading [[attribute(n)]] through descriptor `vd`. nullptr when the shader reads
// no stage-in attributes. Locations the descriptor leaves out read zeros from kZeroVertexBinding (logged).
const VertexInputState* build_vertex_input(const CypMTLVertexDescriptor* vd, const CypMTLFunction* vs) {
    if (!vs || !vs->vertex_input_mask) return nullptr;
    if (vd && (vd->isa != g_cls_vtx_desc || !vd->attrs || !vd->layouts)) vd = nullptr;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_vk->physical_device(), &props);
    const VkPhysicalDeviceLimits& lim = props.limits;
    const char* vs_name = vs->meta.name.c_str();
    char msg[256];
    VertexInputState vi;
    uint32_t used_bufs = 0;
    bool need_zero = false;
    for (uint32_t loc = 0; loc < 32; ++loc) {
        const uint32_t bit = 1u << loc;
        if (!(vs->vertex_input_mask & bit)) continue;
        const bool is_int = (vs->vertex_input_int_mask & bit) != 0;
        const bool is_sint = (vs->vertex_input_sint_mask & bit) != 0;
        const CypMTLVertexAttributeDesc* a = (vd && loc < kMtlMaxVertexSlots) ? vd->attrs->items[loc] : nullptr;
        VkFormat vf = VK_FORMAT_UNDEFINED;
        uint32_t binding = kZeroVertexBinding;
        uint32_t off = 0;
        if (!a || a->format == 0) {
            std::snprintf(msg, sizeof(msg), "%s reads attribute(%u) but the MTLVertexDescriptor %s; it reads zeros",
                          vs_name, loc, vd ? "does not describe it" : "is missing");
            log_vertex_input_once(msg);
        } else {
            const MtlVertexFormatInfo fi = mtl_vertex_format_info(a->format);
            if (fi.vk == VK_FORMAT_UNDEFINED) {
                std::snprintf(msg, sizeof(msg), "unknown MTLVertexFormat %llu (attribute %u of %s); it reads zeros",
                              static_cast<unsigned long long>(a->format), loc, vs_name);
                log_vertex_input_once(msg);
            } else if (vk_vertex_format_supported(fi.vk)) {
                vf = fi.vk;
            } else if (fi.wide != VK_FORMAT_UNDEFINED && vk_vertex_format_supported(fi.wide)) {
                // 3-component 8/16-bit vertex formats are optional in Vulkan: fetch 4 components, the shader
                // ignores the 4th (it extracts only the AIR component count).
                vf = fi.wide;
                std::snprintf(msg, sizeof(msg), "MTLVertexFormat %llu (VkFormat %d) has no vertex-buffer support, "
                              "fetched as VkFormat %d", static_cast<unsigned long long>(a->format),
                              static_cast<int>(fi.vk), static_cast<int>(fi.wide));
                log_vertex_input_once(msg);
            } else {
                std::snprintf(msg, sizeof(msg), "MTLVertexFormat %llu (VkFormat %d) is not a supported vertex format "
                              "(attribute %u of %s); it reads zeros", static_cast<unsigned long long>(a->format),
                              static_cast<int>(fi.vk), loc, vs_name);
                log_vertex_input_once(msg);
            }
            if (vf != VK_FORMAT_UNDEFINED && ((fi.num != 0) != is_int || (is_int && (fi.num == 2) != is_sint))) {
                std::snprintf(msg, sizeof(msg), "attribute %u of %s: MTLVertexFormat %llu numeric type differs from "
                              "the shader input (%s)", loc, vs_name, static_cast<unsigned long long>(a->format),
                              is_int ? (is_sint ? "int" : "uint") : "float");
                log_vertex_input_once(msg);
            }
            if (vf != VK_FORMAT_UNDEFINED && a->buffer_index >= kMtlMaxVertexSlots) {
                std::snprintf(msg, sizeof(msg), "attribute %u of %s: bufferIndex %llu out of range; it reads zeros",
                              loc, vs_name, static_cast<unsigned long long>(a->buffer_index));
                log_vertex_input_once(msg);
                vf = VK_FORMAT_UNDEFINED;
            }
            if (vf != VK_FORMAT_UNDEFINED && a->offset > lim.maxVertexInputAttributeOffset) {
                std::snprintf(msg, sizeof(msg), "attribute %u of %s: offset %llu > device limit %u; it reads zeros",
                              loc, vs_name, static_cast<unsigned long long>(a->offset),
                              lim.maxVertexInputAttributeOffset);
                log_vertex_input_once(msg);
                vf = VK_FORMAT_UNDEFINED;
            }
            if (vf != VK_FORMAT_UNDEFINED) {
                binding = static_cast<uint32_t>(a->buffer_index);
                off = static_cast<uint32_t>(a->offset);
            }
        }
        if (binding == kZeroVertexBinding) {
            vf = is_int ? (is_sint ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT)
                        : VK_FORMAT_R32G32B32A32_SFLOAT;
            off = 0;
            need_zero = true;
        } else {
            used_bufs |= 1u << binding;
        }
        vi.attrs.push_back({loc, binding, vf, off});
    }
    for (uint32_t b = 0; b < kMtlMaxVertexSlots; ++b) {
        if (!(used_bufs & (1u << b))) continue;
        const CypMTLVertexBufferLayoutDesc* l = vd->layouts->items[b];
        uint64_t stride = l ? l->stride : 0;
        const uint64_t step = l ? l->step_function : 1;
        const uint64_t rate = l ? l->step_rate : 1;
        if (stride == UINT64_MAX) {
            // MTLBufferLayoutStrideDynamic: the stride comes with every setVertexBuffer:...attributeStride:.
            stride = 0;
            if (step != 0 && g_pfn_bind_vb2) {
                vi.dyn_stride_mask |= 1u << b;
            } else if (step != 0) {
                std::snprintf(msg, sizeof(msg), "buffer %u of %s uses MTLBufferLayoutStrideDynamic without "
                              "vkCmdBindVertexBuffers2: stride 0", b, vs_name);
                log_vertex_input_once(msg);
            }
        } else if (stride > lim.maxVertexInputBindingStride) {
            std::snprintf(msg, sizeof(msg), "buffer %u of %s: stride %llu > device limit %u", b, vs_name,
                          static_cast<unsigned long long>(stride), lim.maxVertexInputBindingStride);
            log_vertex_input_once(msg);
            stride = lim.maxVertexInputBindingStride;
        }
        VkVertexInputRate vrate = VK_VERTEX_INPUT_RATE_VERTEX;
        if (step == 0) {
            stride = 0;  // MTLVertexStepFunctionConstant: every vertex reads the first element
        } else if (step == 2) {
            vrate = VK_VERTEX_INPUT_RATE_INSTANCE;
            if (rate != 1) {
                std::snprintf(msg, sizeof(msg), "buffer %u of %s: per-instance stepRate %llu unsupported (used 1)", b,
                              vs_name, static_cast<unsigned long long>(rate));
                log_vertex_input_once(msg);
            }
        } else if (step != 1) {
            std::snprintf(msg, sizeof(msg), "buffer %u of %s: MTLVertexStepFunction %llu unsupported (per-vertex used)",
                          b, vs_name, static_cast<unsigned long long>(step));
            log_vertex_input_once(msg);
        }
        vi.bindings.push_back({b, static_cast<uint32_t>(stride), vrate});
    }
    if (need_zero) vi.bindings.push_back({kZeroVertexBinding, 0, VK_VERTEX_INPUT_RATE_VERTEX});
    return intern_vertex_input(std::move(vi));
}

// MTLFunction object for `f`: AIR -> SPIR-V (disk cache first) + VkShaderModule. nullptr when translation fails.
CypMTLFunction* make_function_object(const MetallibFunction& f) {
    auto* fn_obj = objc::make_object<CypMTLFunction>(g_cls_function);
    fn_obj->meta = f;
    if (f.stage != ShaderStage::Vertex && f.stage != ShaderStage::Fragment && f.stage != ShaderStage::Compute) {
        // A visible or intersection function of a ray tracing pipeline: there is nothing to translate on its own.
        fn_obj->rt_callable = true;
        fn_obj->air_bytes = static_cast<uint32_t>(fn_obj->meta.bitcode.size());
        set_fn_trace_tag(fn_obj);
        return fn_obj;
    }
    fn_obj->rt_kernel = f.stage == ShaderStage::Compute && rt::bitcode_traces_rays(f.bitcode);
    std::string err;
    ShaderTranslateInfo tinfo;
    const auto t_tr = std::chrono::steady_clock::now();
    const bool tr_ok = translate_air_to_spirv(fn_obj->meta, fn_obj->spirv, err, &tinfo);
    g_shader_translate_ns.fetch_add(static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                        std::chrono::steady_clock::now() - t_tr).count()),
                                    std::memory_order_relaxed);
    if (!tr_ok) {
        CYP_LOGE(kTag, "AIR->SPIR-V failed for '%s': %s", f.name.c_str(), err.c_str());
        objc::release_object(fn_obj);
        return nullptr;
    }
    fn_obj->is_fallback = tinfo.fallback;
    fn_obj->is_passthrough = tinfo.passthrough;
    fn_obj->spv_cache_path = tinfo.cache_path;
    fn_obj->spirv_words = static_cast<uint32_t>(fn_obj->spirv.size());
    fn_obj->air_bytes = static_cast<uint32_t>(fn_obj->meta.bitcode.size());
    set_fn_trace_tag(fn_obj);
    scan_spirv_vertex_inputs(fn_obj->spirv, fn_obj);
    fn_obj->skinned = f.stage == ShaderStage::Vertex && spirv_vs_skinned(fn_obj->spirv);
    if (g_vk && g_vk->device() != VK_NULL_HANDLE) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = fn_obj->spirv.size() * sizeof(uint32_t);
        smci.pCode = fn_obj->spirv.data();
        if (vkCreateShaderModule(g_vk->device(), &smci, nullptr, &fn_obj->module) != VK_SUCCESS) {
            CYP_LOGE(kTag, "vkCreateShaderModule failed for '%s'", f.name.c_str());
        }
    }
    if (!fn_obj->rt_kernel) drop_fn_sources(fn_obj);
    return fn_obj;
}

void* lib_new_function_with_name(CypMTLLibrary* lib, objc::SEL, void* nsstr_name) {
    if (!lib || !nsstr_name) return nullptr;
    // Extract UTF8String via objc_msgSend
    const char* name_c = reinterpret_cast<const char* (*)(void*, objc::SEL)>(objc::cyp_objc_msgSend)(
        nsstr_name, objc::register_selector("UTF8String"));
    if (!name_c) return nullptr;
    std::string target(name_c);

    for (const auto& f : lib->parsed.functions) {
        if (f.name == target || lib->parsed.functions.size() == 1) {
            auto* fn_obj = make_function_object(f);
            if (!fn_obj) return nullptr;
            if (fn_obj->is_fallback && g_debug_opts.dump_all_fallback_air) {
                std::lock_guard lock(g_dump_mtx);
                dump_function_locked(fn_obj, "fallback");
            }
            return fn_obj;
        }
    }
    CYP_LOGW(kTag, "Function '%s' not found in MTLLibrary", target.c_str());
    return nullptr;
}

// --- RenderPipelineDescriptor & RenderPipelineState ---
// The descriptor owns its attachment array and the ten attachment objects created in -init. Until 0.1.95 they were
// never released: a game that builds a descriptor per pass left eleven objects behind each time.
void rpdesc_dtor(objc::ObjcObject* o) {
    auto* d = static_cast<CypMTLRenderPassDescriptor*>(o);
    if (d->color_attachments) {
        for (auto* a : d->color_attachments->atts) objc::release_object(a);
        objc::release_object(d->color_attachments);
    }
    objc::release_object(d->depth_attachment);
    objc::release_object(d->stencil_attachment);
}

void* rpdesc_init(CypMTLRenderPassDescriptor* self, objc::SEL) {
    if (!construct_defaults(self)) return nullptr;
    objc::set_object_dtor(self, &rpdesc_dtor);
    self->color_attachments = alloc_with_defaults<CypMTLRenderPassColorAttachmentArray>(g_cls_rp_color_arr);
    for (auto*& slot : self->color_attachments->atts) {
        slot = alloc_with_defaults<CypMTLRenderPassColorAttachment>(g_cls_rp_color);
        slot->load_action = 2;
        slot->store_action = 1;
        slot->clear_color = {0.0, 0.0, 0.0, 1.0};
    }
    for (auto** ds : {&self->depth_attachment, &self->stencil_attachment}) {
        *ds = alloc_with_defaults<CypMTLRenderPassColorAttachment>(g_cls_rp_color);
        (*ds)->load_action = 2;  // same convention as the color slots (unset = Clear)
        (*ds)->store_action = 1;
        (*ds)->clear_depth = 1.0;
        (*ds)->clear_stencil = 0;
    }
    return self;
}
void* rpdesc_color_atts(CypMTLRenderPassDescriptor* self, objc::SEL) { return self ? self->color_attachments : nullptr; }
void* rpcolor_arr_at(CypMTLRenderPassColorAttachmentArray* self, objc::SEL, uint64_t idx) {
    return (self && idx < 8) ? self->atts[idx] : nullptr;
}
void rpcolor_set_tex(CypMTLRenderPassColorAttachment* self, objc::SEL, CypMTLTexture* t) { if (self) self->texture = t; }
void rpcolor_set_load(CypMTLRenderPassColorAttachment* self, objc::SEL, uint64_t la) { if (self) self->load_action = la; }
void rpcolor_set_store(CypMTLRenderPassColorAttachment* self, objc::SEL, uint64_t sa) { if (self) self->store_action = sa; }
void rpcolor_set_clear(CypMTLRenderPassColorAttachment* self, objc::SEL, MTLClearColor cc) { if (self) self->clear_color = cc; }
void rpatt_copy_values(CypMTLRenderPassColorAttachment* dst, const CypMTLRenderPassColorAttachment* src) {
    dst->texture = src->texture;
    dst->resolve_texture = src->resolve_texture;
    dst->load_action = src->load_action;
    dst->store_action = src->store_action;
    dst->level = src->level;
    dst->slice = src->slice;
    dst->depth_plane = src->depth_plane;
    dst->clear_color = src->clear_color;
    dst->clear_depth = src->clear_depth;
    dst->clear_stencil = src->clear_stencil;
}

void psodesc_dtor(objc::ObjcObject* o);
void* psodesc_init(CypMTLRenderPipelineDescriptor* self, objc::SEL) {
    // Metal defaults: rasterizationEnabled=YES, sampleCount=1, writeMask=All, blend One/Zero.
    if (!construct_defaults(self)) return nullptr;
    self->color_attachments = alloc_with_defaults<CypMTLRenderPipelineColorAttachmentArray>(g_cls_pso_color_arr);
    for (auto*& slot : self->color_attachments->atts) {
        // Metal default: MTLPixelFormatInvalid (slot unused). Until 0.1.23 every slot defaulted to BGRA8Unorm,
        // which turned depth-only PSOs into BGRA8 color PSOs.
        slot = alloc_with_defaults<CypMTLRenderPipelineColorAttachment>(g_cls_pso_color);
        slot->pixel_format = 0;
    }
    objc::set_object_dtor(self, &psodesc_dtor);
    return self;
}
// MTLFunction lifetime: descriptors and pipeline states hold strong references, as in Metal. The engine releases
// its MTLFunctions right after building pipeline states; until 0.1.36 a compute PSO kept a raw pointer and built
// its per-threadgroup-size pipelines later from freed memory (module VK_NULL_HANDLE): every dispatch of the
// engine's ClearBufferCompute / CopyBufferCompute was dropped, so the light-list counters were never reset.
void hold_function(CypMTLFunction*& slot, CypMTLFunction* fn) {
    if (fn) objc::retain_object(fn);
    if (slot) objc::release_object(slot);
    slot = fn;
}
void render_pso_dtor(objc::ObjcObject* o);  // defined with the pass-format variant cache
// The descriptor owns its eight colour attachment descriptors, their array and its vertex descriptor. Until 0.1.101
// only the functions were released: every pipeline descriptor the game dropped left 9 objects plus a vertex
// descriptor's 65 behind (log 221611: 215698 MTLVertexAttributeDescriptor and as many layouts alive after two minutes,
// "ObjC objects" line).
void psodesc_dtor(objc::ObjcObject* o) {
    auto* d = static_cast<CypMTLRenderPipelineDescriptor*>(o);
    hold_function(d->vertex_fn, nullptr);
    hold_function(d->fragment_fn, nullptr);
    if (d->color_attachments) {
        for (auto* a : d->color_attachments->atts) {
            if (a) objc::release_object(a);
        }
        objc::release_object(d->color_attachments);
        d->color_attachments = nullptr;
    }
    if (d->vertex_desc) {
        objc::release_object(d->vertex_desc);  // vtxdesc_dtor frees its attributes and layouts
        d->vertex_desc = nullptr;
    }
}
void psodesc_set_vs(CypMTLRenderPipelineDescriptor* d, objc::SEL, CypMTLFunction* fn) {
    if (!d) return;
    hold_function(d->vertex_fn, (fn && fn->isa == g_cls_function) ? fn : nullptr);
    objc::set_object_dtor(d, &psodesc_dtor);
}
void psodesc_set_fs(CypMTLRenderPipelineDescriptor* d, objc::SEL, CypMTLFunction* fn) {
    if (!d) return;
    hold_function(d->fragment_fn, (fn && fn->isa == g_cls_function) ? fn : nullptr);
    objc::set_object_dtor(d, &psodesc_dtor);
}
void* psodesc_color_atts(CypMTLRenderPipelineDescriptor* d, objc::SEL) { return d ? d->color_attachments : nullptr; }
void* psocolor_arr_at(CypMTLRenderPipelineColorAttachmentArray* a, objc::SEL, uint64_t idx) {
    return (a && idx < 8) ? a->atts[idx] : nullptr;
}
void psocolor_set_fmt(CypMTLRenderPipelineColorAttachment* c, objc::SEL, uint64_t fmt) { if (c) c->pixel_format = fmt; }

// --- MTLVertexDescriptor ---

// Fills a (calloc'd or reused) MTLVertexDescriptor with Metal defaults: every attribute Invalid/0/0, every
// layout stride 0 / PerVertex / rate 1. Sub-objects are kept when present so pointers handed out stay valid.
// A vertex descriptor owns its two arrays and their 31 + 31 items (they are handed out by -attributes / -layouts
// and live as long as the descriptor, as in Metal).
void vtxdesc_dtor(objc::ObjcObject* o) {
    auto* d = static_cast<CypMTLVertexDescriptor*>(o);
    if (d->attrs) {
        for (auto* a : d->attrs->items) {
            if (a) objc::release_object(a);
        }
        objc::release_object(d->attrs);
        d->attrs = nullptr;
    }
    if (d->layouts) {
        for (auto* l : d->layouts->items) {
            if (l) objc::release_object(l);
        }
        objc::release_object(d->layouts);
        d->layouts = nullptr;
    }
}
CypMTLVertexDescriptor* vtxdesc_reset(CypMTLVertexDescriptor* d) {
    if (!d) return nullptr;
    objc::set_object_dtor(d, &vtxdesc_dtor);
    if (!d->attrs) d->attrs = alloc_with_defaults<CypMTLVertexAttributeArray>(g_cls_vtx_attr_arr);
    if (!d->layouts) d->layouts = alloc_with_defaults<CypMTLVertexLayoutArray>(g_cls_vtx_layout_arr);
    for (auto*& a : d->attrs->items) {
        if (!a) a = alloc_with_defaults<CypMTLVertexAttributeDesc>(g_cls_vtx_attr);
        else construct_defaults(a);
    }
    for (auto*& l : d->layouts->items) {
        if (!l) l = alloc_with_defaults<CypMTLVertexBufferLayoutDesc>(g_cls_vtx_layout);
        else construct_defaults(l);
    }
    return d;
}
// Objects made by a plain +alloc without -init (calloc'd) get their sub-objects on first access.
CypMTLVertexDescriptor* vtxdesc_reset_if_empty(CypMTLVertexDescriptor* d) {
    return (d && (!d->attrs || !d->layouts)) ? vtxdesc_reset(d) : d;
}
void* vtxdesc_init(CypMTLVertexDescriptor* self, objc::SEL) {
    if (!self) return nullptr;
    self->attrs = nullptr;
    self->layouts = nullptr;
    return vtxdesc_reset(self);
}
void vtxdesc_copy_values(CypMTLVertexDescriptor* dst, const CypMTLVertexDescriptor* src) {
    vtxdesc_reset(dst);
    if (!src || src->isa != g_cls_vtx_desc) return;
    for (uint32_t i = 0; i < kMtlMaxVertexSlots; ++i) {
        if (src->attrs && src->attrs->items[i]) {
            dst->attrs->items[i]->format = src->attrs->items[i]->format;
            dst->attrs->items[i]->offset = src->attrs->items[i]->offset;
            dst->attrs->items[i]->buffer_index = src->attrs->items[i]->buffer_index;
        }
        if (src->layouts && src->layouts->items[i]) {
            dst->layouts->items[i]->stride = src->layouts->items[i]->stride;
            dst->layouts->items[i]->step_function = src->layouts->items[i]->step_function;
            dst->layouts->items[i]->step_rate = src->layouts->items[i]->step_rate;
        }
    }
}
CypMTLVertexDescriptor* vtxdesc_new() {
    return vtxdesc_reset(static_cast<CypMTLVertexDescriptor*>(objc::alloc_object(g_cls_vtx_desc, sizeof(CypMTLVertexDescriptor))));
}
// MTLRenderPipelineDescriptor.vertexDescriptor: Metal returns a descriptor owned by the PSO descriptor (never nil),
// and setVertexDescriptor: copies the values (nil resets it).
void* psodesc_vertex_desc(CypMTLRenderPipelineDescriptor* d, objc::SEL) {
    if (!d) return nullptr;
    if (!d->vertex_desc) d->vertex_desc = vtxdesc_new();
    return d->vertex_desc;
}
void psodesc_set_vertex_desc(CypMTLRenderPipelineDescriptor* d, objc::SEL, CypMTLVertexDescriptor* v) {
    if (!d) return;
    if (v && v->isa != g_cls_vtx_desc) {
        CYP_LOGW(kTag, "setVertexDescriptor: with a non-MTLVertexDescriptor object %p ignored", static_cast<void*>(v));
        return;
    }
    if (!d->vertex_desc) d->vertex_desc = vtxdesc_new();
    if (d->vertex_desc == v) return;
    vtxdesc_copy_values(d->vertex_desc, v);  // nil -> defaults (no attributes)
}

VkBlendFactor mtl_blend_factor_to_vk(uint64_t f) {
    switch (f) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 2: return VK_BLEND_FACTOR_SRC_COLOR;
        case 3: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 4: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 5: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 6: return VK_BLEND_FACTOR_DST_COLOR;
        case 7: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 8: return VK_BLEND_FACTOR_DST_ALPHA;
        case 9: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 10: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 11: return VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 12: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case 13: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
        case 14: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        // Dual-source blending: the fragment function's [[color(0), index(1)]] output (SPIR-V Location 0 Index 1).
        case 15:
        case 16:
        case 17:
        case 18:
            if (g_vk && g_vk->dual_src_blend_enabled()) {
                return f == 15   ? VK_BLEND_FACTOR_SRC1_COLOR
                       : f == 16 ? VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR
                       : f == 17 ? VK_BLEND_FACTOR_SRC1_ALPHA
                                 : VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
            }
            [[fallthrough]];
        default: {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 8) {
                CYP_LOGW(kTag, "MTLBlendFactor %llu has no Vulkan equivalent here (dualSrcBlend=%d): blending with ONE",
                         static_cast<unsigned long long>(f), g_vk && g_vk->dual_src_blend_enabled() ? 1 : 0);
            }
            return VK_BLEND_FACTOR_ONE;
        }
    }
}

VkBlendOp mtl_blend_op_to_vk(uint64_t op) {
    switch (op) {
        case 0: return VK_BLEND_OP_ADD;
        case 1: return VK_BLEND_OP_SUBTRACT;
        case 2: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 3: return VK_BLEND_OP_MIN;
        case 4: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}

// PSO library: recording of pipeline states and the warm-up that rebuilds them: metal_runtime_pso_library.inl
#include "metal_runtime_pso_library.inl"

// --- CAMetalLayer & Drawable ---
void layer_set_device(CypCAMetalLayer* l, objc::SEL, CypMTLDevice* d) { if (l) l->device = d; }
void layer_set_fmt(CypCAMetalLayer* l, objc::SEL, uint64_t fmt) { if (l) l->pixel_format = fmt; }
void layer_set_size(CypCAMetalLayer* l, objc::SEL, double w, double h) {
    if (l) {
        l->width = static_cast<uint32_t>(w);
        l->height = static_cast<uint32_t>(h);
    }
}
// Android surface lifecycle: set from the JNI thread, applied on the thread asking for drawables.
std::atomic<bool> g_surface_lost{false};
// Bumped (under g_vk_cmd_mtx + the queue mutex) whenever the swapchain is recreated, replaced or released. Presents
// run outside g_vk_cmd_mtx, so cb_commit compares the drawable's generation under the queue mutex: an image index
// acquired from an earlier swapchain is not presented.
std::atomic<uint64_t> g_swapchain_gen{0};
std::mutex g_surface_mtx;
ANativeWindow* g_pending_window = nullptr;  // acquired reference, waiting to be swapped in
ANativeWindow* g_current_window = nullptr;  // reference owned by the Metal layer (replacement windows only)
// The Android surface kept its window but changed its buffer size (surface_resized: the in-game panel switched the
// upscaler on or off). Android reports that as VK_SUBOPTIMAL_KHR at most, and the old swapchain keeps working at the
// old size with the compositor scaling it, so the rebuild has to be asked for.
std::atomic<uint64_t> g_surface_resized{0};  // (width << 32) | height of the pending resize, 0 = none

void apply_surface_changes() {
    ANativeWindow* nw = nullptr;
    {
        std::lock_guard lock(g_surface_mtx);
        nw = g_pending_window;
        g_pending_window = nullptr;
    }
    if (nw) {
        bool ok = false;
        {
            std::lock_guard lock(g_vk_cmd_mtx);
            std::lock_guard qlock(g_vk->queue_mutex());  // vkDeviceWaitIdle; no present while the swapchain changes
            vkDeviceWaitIdle(g_vk->device());
            purge_swapchain_fb_cache_locked();
            ok = g_vk->replace_surface(nw);
            g_swapchain_gen.fetch_add(1, std::memory_order_relaxed);
        }
#ifdef __ANDROID__
        if (g_current_window) ANativeWindow_release(g_current_window);
#endif
        g_current_window = nw;
        g_surface_lost.store(false, std::memory_order_release);
        CYP_LOGI(kTag, "Surface restored: new swapchain %s (%ux%u)", ok ? "created" : "FAILED",
                 g_vk->swapchain_extent().width, g_vk->swapchain_extent().height);
        return;
    }
    if (g_vk->take_rotation_stale() && !g_surface_lost.load(std::memory_order_acquire) &&
        g_vk->swapchain() != VK_NULL_HANDLE) {
        // The phone was turned over: a swapchain pre-rotated for the new orientation (VkContext::acquire_next_image).
        bool ok = false;
        {
            std::lock_guard lock(g_vk_cmd_mtx);
            std::lock_guard qlock(g_vk->queue_mutex());
            vkDeviceWaitIdle(g_vk->device());
            purge_swapchain_fb_cache_locked();
            ok = g_vk->recreate_swapchain(g_vk->swapchain_extent().width, g_vk->swapchain_extent().height);
            g_swapchain_gen.fetch_add(1, std::memory_order_relaxed);
        }
        CYP_LOGI(kTag, "Display orientation changed: swapchain %s, pre-rotation %u deg", ok ? "recreated" : "FAILED",
                 g_vk->swapchain_rotation() * 90);
        return;
    }
    if (const uint64_t resized = g_surface_resized.exchange(0, std::memory_order_acq_rel);
        resized != 0 && !g_surface_lost.load(std::memory_order_acquire) && g_vk->swapchain() != VK_NULL_HANDLE) {
        const VkExtent2D old_ext = g_vk->swapchain_extent();
        bool ok = false;
        {
            std::lock_guard lock(g_vk_cmd_mtx);
            std::lock_guard qlock(g_vk->queue_mutex());
            vkDeviceWaitIdle(g_vk->device());
            purge_swapchain_fb_cache_locked();
            // The size the surface was told to take: its own report still names the old one for a few frames.
            ok = g_vk->recreate_swapchain(static_cast<uint32_t>(resized >> 32), static_cast<uint32_t>(resized));
            g_swapchain_gen.fetch_add(1, std::memory_order_relaxed);
        }
        CYP_LOGI(kTag, "Surface resized: swapchain %ux%u -> %ux%u %s", old_ext.width, old_ext.height,
                 g_vk->swapchain_extent().width, g_vk->swapchain_extent().height, ok ? "recreated" : "FAILED");
        return;
    }
    if (g_surface_lost.load(std::memory_order_acquire) && g_vk->swapchain() != VK_NULL_HANDLE) {
        // Let go of the dead window's buffers; drawables are nil until the surface comes back.
        std::lock_guard lock(g_vk_cmd_mtx);
        std::lock_guard qlock(g_vk->queue_mutex());
        vkDeviceWaitIdle(g_vk->device());
        purge_swapchain_fb_cache_locked();
        g_vk->release_swapchain();
        g_swapchain_gen.fetch_add(1, std::memory_order_relaxed);
        CYP_LOGI(kTag, "Surface lost (app in background): swapchain released, rendering continues without presenting");
    }
}

// Offscreen texture behind composited drawables (see CypCAMetalDrawable::composite). One per layer size and
// format: frames are ordered on the single queue and every composite ends with a barrier against all later
// work, so the next frame's writes never overtake the previous frame's copy out of it.
CypMTLTexture* composite_backing_texture(CypCAMetalLayer* l, uint32_t w, uint32_t h, VkExtent2D sc_ext) {
    static std::mutex s_mtx;
    static CypMTLTexture* s_tex = nullptr;
    const uint64_t fmt = l ? l->pixel_format : 80;
    std::lock_guard lock(s_mtx);
    if (s_tex && s_tex->width == w && s_tex->height == h && s_tex->mtl_pixel_format == fmt) return s_tex;
    auto* d = alloc_with_defaults<CypMTLTextureDescriptor>(g_cls_tex_desc);
    d->texture_type = 2;
    d->pixel_format = fmt;
    d->width = w;
    d->height = h;
    d->resource_options = 2ULL << 4;  // MTLStorageModePrivate
    // ShaderRead | RenderTarget, plus ShaderWrite when the layer is not framebufferOnly.
    d->usage = 0x1 | 0x4 | ((l && !l->framebuffer_only) ? 0x2 : 0);
    auto* t = static_cast<CypMTLTexture*>(dev_new_texture(l ? l->device : nullptr, nullptr, d));
    objc::release_object(d);
    if (!t || t->vk_img.image == VK_NULL_HANDLE) {
        CYP_LOGW(kTag, "Drawable %ux%u (MTLPixelFormat %llu): offscreen texture creation failed; drawing straight "
                 "into the %ux%u swapchain image (not centered)", w, h, static_cast<unsigned long long>(fmt),
                 sc_ext.width, sc_ext.height);
        return nullptr;
    }
    // The previous texture (drawableSize changed) stays alive: drawables still in flight may reference it.
    s_tex = t;
    const VkFormat sc_fmt = g_vk->swapchain_format();
    CYP_LOGI(kTag, "Drawable %ux%u (MTLPixelFormat %llu, VkFormat %d) is composited into the %ux%u swapchain "
             "(VkFormat %d): scaled to fit, centered, black bars%s", w, h, static_cast<unsigned long long>(fmt),
             static_cast<int>(t->vk_img.format), sc_ext.width, sc_ext.height, static_cast<int>(sc_fmt),
             srgb_to_unorm(t->vk_img.format) != t->vk_img.format && srgb_to_unorm(sc_fmt) == sc_fmt
                 ? " (WARNING: sRGB drawable into a UNORM swapchain: the blit decodes sRGB, image will look dark)"
                 : "");
    return t;
}

// The game's own frame generation (MetalFX Frame Interpolation, docs/metalfx_frame_interpolation.md). Its present
// thread shows two drawables per rendered frame, the generated one first, with plain presentDrawable: and no minimum
// duration: on its own both reach the display back to back and then nothing for a whole game frame. While it runs the
// runtime spaces every present half a game frame period from the previous one (present_after_commit + fg_pacer).
// "Running" = an interpolator encode within the last 250 ms; the game frame period is the smoothed interval between
// encodes (one per rendered frame, on the game's present thread).
namespace game_fg {

constexpr int64_t kActiveWindowNs = 250'000'000;
std::atomic<int64_t> g_last_encode_ns{0};
std::atomic<int64_t> g_period_ns{0};
// The game's own time step of the frame last interpolated (setDeltaTime:), 0 = none. Only a fallback for the step
// between presents since 0.1.163 (present_step_ns), and averaged for the pacing log line.
std::atomic<int64_t> g_dt_ns{0};
std::atomic<int64_t> g_dt_sum_ns{0}, g_dt_count{0};
// The mode of the frame last generated: the generated frame is the real one warped half a game frame ahead and is
// shown after it (fg_pacer reorders the game's pair), instead of the frame halfway back shown before it. Since 0.1.201
// set per frame by the interpolator (metal_runtime_mtlfx.inl): the player's choice (g_user_extrapolate), except for
// frames LSFG makes, which are always interpolated.
// 0.1.202: off by default. MetalFX Frame Interpolation makes "a frame in between those two rendered frames" and the
// game presents it before the current one (Apple, WWDC25 session 211; the game's present thread takes the generated
// drawable first). Extrapolation was this runtime's own deviation (0.1.162, for latency): it guesses the camera ahead,
// and when the player stops turning, the next real frame is behind the guess - the picture jumps back for a frame
// (reported for 0.1.162-0.1.201, not cured by look_follow in 0.1.201).
std::atomic<bool> g_extrapolate{false};
// 0.1.201: the generator the player chose (set_game_fg: launcher / in-game panel) and extrapolation on / off.
enum Engine : uint32_t { kEngineAuto = 0, kEngineCamera = 1, kEngineVectors = 2, kEngineLsfg = 3, kEngines = 4 };
std::atomic<uint32_t> g_engine{kEngineAuto};
std::atomic<bool> g_user_extrapolate{false};
// Generated frames by what made them: 0 a copy of the real frame, 1 camera, 2 motion vectors, 3 LSFG; the last one's.
std::atomic<uint64_t> g_made[kEngines]{};
std::atomic<uint32_t> g_last_made{0};
std::atomic<bool> g_last_extrapolated{false};
// Depth / motion copies taken when the game writes its HUD-free colour (metal_runtime_mtlfx.inl, fg_snap): taken (with
// motion vectors), found by the interpolator, not found (the live textures were read), failed (no images / pipeline).
std::atomic<uint64_t> g_snap_taken{0}, g_snap_taken_mv{0}, g_snap_hit{0}, g_snap_miss{0}, g_snap_failed{0};
// Extrapolated frames whose turn was cut because the player let go of (or eased off) the look stick, and LSFG frames
// that fell back to another generator.
std::atomic<uint64_t> g_look_cuts{0}, g_lsfg_fallbacks{0};
// Extrapolated frames and the camera they were seen from (metal_runtime_mtlfx.inl, fg_late; 0.1.203): the next frame's
// (exact), the predicted one because the GPU got to the frame first (and how long it waited), because the next frame
// did not come in time (deadline) or was not a continuation (lost: another interpolator, no camera, reset), and frames
// with no free slot. And the scatter's check of the game's motion vectors against the camera's motion.
std::atomic<uint64_t> g_late_exact{0}, g_late_gpu{0}, g_late_deadline{0}, g_late_lost{0}, g_late_noslot{0};
std::atomic<uint64_t> g_late_stall_ns{0}, g_late_stalls{0}, g_mv_agree{0}, g_mv_flipped{0};
// 0.1.205: which depth / motion snapshot belongs to an interpolator encode. The game creates its upscaler and its
// interpolator together and calls each once per frame (every start in log 213434: scaler encodes #0 and #1, then
// interpolator #0, scaler #2, interpolator #1 ...), so interpolator encode n goes with its scaler's encode
// n + g_pair_offset. The scatter checks it on sampled still pixels: the game's motion vectors of the paired snapshot
// against the camera's motion between the interpolator's two frames (g_mv_agree of g_mv_samples), and the same for the
// snapshot of the other pairing (g_pair_alt_*). A steady turn fits both (the camera moves the same in both frames), so
// the decision counts only the samples where exactly one of the two agrees (g_pair_only_*): the offset switches when the
// other pairing wins clearly more of them.
std::atomic<int> g_pair_offset{0};
std::atomic<uint64_t> g_mv_samples{0}, g_pair_alt_agree{0}, g_pair_alt_samples{0}, g_pair_switches{0};
std::atomic<uint64_t> g_pair_only_cur{0}, g_pair_only_alt{0};
// The previous frame's colour of interpolation: our copy of the last encode's colour (0.1.205), or the game's texture
// (which the next frame may already have overwritten: the runtime does not hold command buffers back for the game's
// event waits).
std::atomic<uint64_t> g_prev_own{0}, g_prev_game{0};
// Set by every interpolator encode: the next game-fg present is the generated frame (the game presents it first),
// the one after it the real frame.
std::atomic<bool> g_gen_pending{false};
// Presents since the last encode (0 = the next is the generated frame, 1 = the real one, more = presents of a game
// frame without an encode: log 084144 had game frames with three presents and frames with none in the trace).
std::atomic<int> g_pair_pos{2};
std::atomic<uint64_t> g_extra_presents{0}, g_unpresented{0};
// MetalDebugOptions::mtlfx_fg_timed (real_target).
std::atomic<bool> g_timed{true};
// Time the game spent in nextDrawable acquiring swapchain images since the last encode (the trace).
std::atomic<int64_t> g_acquire_ns{0};

// The timeline of the last game frames (0.1.165): one row per interpolator encode, filled on by the pacer thread.
// Log 082055 (0.1.164): the game's time steps of consecutive frames were 66, 23, 55, 26, 21 ms while its encodes came
// 54, 28, 19, 21, 21 ms apart, and the camera moved in proportion to the time step (3.3-3.5 units per second on every
// frame): frames shown at the rhythm of the GPU advance the picture unevenly. The game's clock - its time steps
// summed - says when each picture belongs; real_target shows the real frame at that clock plus a latency.
struct FrameRow {
    uint64_t id = 0;
    int64_t encode_ns = 0, sim_ns = 0, dt_ns = 0, interval_ns = 0, acquire_ns = 0;
    float move_m = 0.0f, turn_deg = 0.0f, ahead = 0.0f;
    int64_t real_ready_ns = 0, real_target_ns = 0, real_at_ns = 0, gen_at_ns = 0, lat_cap_ns = 0;
    bool real_shown = false, gen_shown = false;
};
constexpr uint64_t kRows = 64;
constexpr int kLatWindow = 12;               // real frames whose latency the target covers
constexpr int64_t kResyncNs = 100'000'000;   // a latency this far from the window: start the clock again
constexpr uint64_t kTraceEvery = 600, kTraceRows = 40;  // trace rows: 40 frames out of every 600
std::mutex g_row_mtx;
FrameRow g_rows[kRows] CYP_GUARDED_BY(g_row_mtx);
uint64_t g_frame_id CYP_GUARDED_BY(g_row_mtx) = 0;
int64_t g_sim_ns CYP_GUARDED_BY(g_row_mtx) = 0;
int64_t g_lat[kLatWindow] CYP_GUARDED_BY(g_row_mtx) = {};
int g_lat_n CYP_GUARDED_BY(g_row_mtx) = 0, g_lat_pos CYP_GUARDED_BY(g_row_mtx) = 0;
uint64_t g_resyncs CYP_GUARDED_BY(g_row_mtx) = 0;

void record_frame(int64_t now, int64_t gdt, int64_t interval, bool gap) {
    std::lock_guard lk(g_row_mtx);
    const uint64_t id = ++g_frame_id;
    FrameRow& r = g_rows[id % kRows];
    r = FrameRow{};
    r.id = id;
    r.encode_ns = now;
    r.dt_ns = gdt;
    r.interval_ns = gap ? 0 : interval;
    r.acquire_ns = g_acquire_ns.exchange(0, std::memory_order_relaxed);
    const int64_t adv = gdt > 0 ? gdt : interval;
    if (gap || g_sim_ns == 0 || adv <= 0) {
        g_sim_ns = now;
        g_lat_n = g_lat_pos = 0;
    } else {
        // The game's steps sum to more or less than the real time (log 085147: the window fell from 33 to -10 ms
        // over 40 frames, the clock running ahead, and real frames were held up to 67 ms): each frame the clock is
        // pulled an eighth of the way towards the encode time, so its spacing follows the game's steps from frame
        // to frame and its drift settles to a constant offset, which the latency window absorbs.
        g_sim_ns += adv;
        g_sim_ns += (now - g_sim_ns) / 8;
    }
    r.sim_ns = g_sim_ns;
}

uint64_t current_frame() {
    std::lock_guard lk(g_row_mtx);
    return g_frame_id;
}

void trace_camera(uint64_t id, double move_m, double turn_deg, double ahead) {
    std::lock_guard lk(g_row_mtx);
    FrameRow& r = g_rows[id % kRows];
    if (r.id != id) return;
    r.move_m = static_cast<float>(move_m);
    r.turn_deg = static_cast<float>(turn_deg);
    r.ahead = static_cast<float>(ahead);
}

void note_encode(int64_t now, float game_dt_s) {
    const int64_t gdt = game_dt_s > 0.0f && game_dt_s < 1.0f ? static_cast<int64_t>(static_cast<double>(game_dt_s) * 1e9) : 0;
    {
        const int64_t last = g_last_encode_ns.load(std::memory_order_relaxed);
        const int64_t iv = last ? now - last : 0;
        record_frame(now, gdt, iv, iv <= 0 || iv > kActiveWindowNs);
    }
    g_dt_ns.store(gdt, std::memory_order_relaxed);
    if (gdt > 0) {
        g_dt_sum_ns.fetch_add(gdt, std::memory_order_relaxed);
        g_dt_count.fetch_add(1, std::memory_order_relaxed);
    }
    g_gen_pending.store(true, std::memory_order_relaxed);
    if (g_pair_pos.exchange(0, std::memory_order_relaxed) == 0) g_unpresented.fetch_add(1, std::memory_order_relaxed);
    const int64_t last = g_last_encode_ns.exchange(now, std::memory_order_relaxed);
    const int64_t dt = last ? now - last : 0;
    if (dt <= 0 || dt > kActiveWindowNs) {
        g_period_ns.store(0, std::memory_order_relaxed);  // first frame or a gap (loading, menu): measure again
        return;
    }
    if (dt < 2'000'000) return;  // two encodes in one frame: not a frame interval
    const int64_t p = g_period_ns.load(std::memory_order_relaxed);
    g_period_ns.store(p > 0 ? p + (dt - p) / 10 : dt, std::memory_order_relaxed);
}

bool active(int64_t now) {
    const int64_t last = g_last_encode_ns.load(std::memory_order_relaxed);
    return last != 0 && now - last < kActiveWindowNs;
}

int64_t period_ns() { return g_period_ns.load(std::memory_order_relaxed); }

// Time between the presents of the current game frame: half the measured (smoothed) game frame period, else half the
// game's time step. 0.1.161-0.1.162 used the game's time step first; it is not the period at which frames reach the
// display (log 074741: steps of 12.5 ms in a 33.2 ms game frame, 18.7 in 55.8), and it changes from one frame to the
// next, so the generated frame went out at a different point of every frame period: uneven intervals, seen as jerks
// while the camera turned. The picture of the generated frame is half a frame ahead (or back), so half the period is
// also where it belongs in time.
// 0.1.164: rounded to whole display refreshes. The panel shows a frame at a refresh, so a step of 22 ms on a 120 Hz
// panel (2.64 refreshes) put the generated frame 2 or 3 refreshes after the real one depending on where the real one
// fell (log 080219: still jerks after 0.1.163 evened the presents); a whole number of refreshes keeps the same distance
// every frame, and the extrapolated picture is warped for exactly that time (extrapolation_fraction).
// 0.1.182: the game frame is counted in whole refreshes first (N, with hysteresis), and the generated frame gets the
// smaller half, floor(N / 2) refreshes. Rounding half the period on its own flipped between two values while the
// period wandered around an odd number of refreshes (log 194215: game frame 36.3 -> 42.1 -> 34.4 ms at 120 Hz, step
// 16.7 -> 25.0 -> 16.7), and the larger value left the real frame only one refresh after the generated one (the
// real frame's hold is at least one refresh: "before the real one min 8.4 ms"). N changes only when the measured
// period is 0.75 refreshes away from it, and the display's rate is read live (framegen::set_display_hz).
std::atomic<int> g_step_refreshes{0};      // N of the last step, 0 = none yet
std::atomic<int64_t> g_step_vsync_ns{0};   // the refresh interval N counts in
int64_t present_step_ns() {
    int64_t full = period_ns();
    if (full <= 0) full = g_dt_ns.load(std::memory_order_relaxed);
    const int64_t half = std::clamp<int64_t>(full / 2, 4'000'000, 125'000'000);
    const int64_t vsync = framegen::display_period_ns();
    if (vsync < 2'000'000 || vsync > 42'000'000) return half;
    const double x = 2.0 * static_cast<double>(half) / static_cast<double>(vsync);
    int n = g_step_refreshes.load(std::memory_order_relaxed);
    if (n <= 0 || g_step_vsync_ns.load(std::memory_order_relaxed) != vsync ||
        std::fabs(x - static_cast<double>(n)) > 0.75) {
        n = std::max(1, static_cast<int>(std::lround(x)));
        g_step_refreshes.store(n, std::memory_order_relaxed);
        g_step_vsync_ns.store(vsync, std::memory_order_relaxed);
    }
    return static_cast<int64_t>(std::max(1, n / 2)) * vsync;
}

// Extrapolation: how far ahead of the real frame the generated one is warped, as a fraction of the camera step between
// the previous and the current frame - the time it is shown after the real one (present_step_ns) over the game's time
// step of that camera step (setDeltaTime:, the game moves the camera by its velocity times it; bounded to 0.5-2 game
// frame periods against odd values). 0.5 when nothing is known. Bounded to 0.25-1 (never more than a whole step ahead).
double extrapolation_fraction(float game_dt_s) {
    const int64_t step = present_step_ns();
    const int64_t period = period_ns();
    int64_t dt = game_dt_s > 0.0f && game_dt_s < 1.0f ? static_cast<int64_t>(static_cast<double>(game_dt_s) * 1e9) : 0;
    if (period > 0) dt = dt > 0 ? std::clamp<int64_t>(dt, period / 2, period * 2) : period;
    if (dt <= 0 || step <= 0) return 0.5;
    return std::clamp(static_cast<double>(step) / static_cast<double>(dt), 0.25, 1.0);
}

// Interpolation (0.1.202): how far back from the current frame towards the previous one the generated picture lies.
// MetalFX makes the frame "with a timestamp in between" the two; which timestamp is the one it is shown at. The pacer
// shows the generated frame as soon as it is ready - about a game frame period after the previous real frame, since
// both finish with the frame's GPU work - and the real frame `present_step_ns()` after it (fg_pacer: the step after
// the last present). So the generated frame is on screen `step` before the current frame and `period - step` after the
// previous one, and its picture belongs at step / period back from the current frame. That is a half only when the
// game frame is an even number of refreshes: at 50 ms on a 60 Hz panel (3 refreshes) the step is one refresh, and a
// halfway picture moves twice as fast into the real frame as out of the previous one; 1/3 back keeps the speed even.
// 0.5 when nothing is measured yet. Bounded to 0.25-0.5: the step is the smaller half of the game frame.
double interpolation_back() {
    const int64_t step = present_step_ns();
    const int64_t period = period_ns();
    if (step <= 0 || period <= 0) return 0.5;
    return std::clamp(static_cast<double>(step) / static_cast<double>(period), 0.25, 0.5);
}

// When the real frame of game frame `id`, finished on the GPU at `ready`, should be shown (0 = at once): its time on
// the game's clock plus the largest latency (finished minus clock) of the last kLatWindow real frames, so the frames
// are spaced on screen as the game spaced them and nearly none has to wait for being late. A latency 100 ms off the
// window (the game's clock drifting from the real one, a hitch) starts the window again.
int64_t real_target(uint64_t id, int64_t ready) {
    if (!g_timed.load(std::memory_order_relaxed) || !g_extrapolate.load(std::memory_order_relaxed)) return 0;
    std::lock_guard lk(g_row_mtx);
    FrameRow& r = g_rows[id % kRows];
    if (r.id != id || r.sim_ns == 0) return 0;
    const int64_t lat = ready - r.sim_ns;
    int64_t cap = INT64_MIN;
    for (int i = 0; i < g_lat_n; ++i) cap = std::max(cap, g_lat[i]);
    if (g_lat_n > 0 && (lat > cap + kResyncNs || lat < cap - kResyncNs)) {
        g_lat_n = g_lat_pos = 0;
        ++g_resyncs;
    }
    g_lat[g_lat_pos] = lat;
    g_lat_pos = (g_lat_pos + 1) % kLatWindow;
    g_lat_n = std::min(g_lat_n + 1, kLatWindow);
    cap = lat;
    for (int i = 0; i < g_lat_n; ++i) cap = std::max(cap, g_lat[i]);
    r.real_ready_ns = ready;
    r.lat_cap_ns = cap;
    // Never held longer than 3/4 of a game frame: a longer hold keeps swapchain images from the game, which then
    // waits in nextDrawable (log 084144).
    const int64_t period = period_ns();
    const int64_t max_hold = period > 0 ? period * 3 / 4 : 30'000'000;
    r.real_target_ns = std::min(r.sim_ns + cap, ready + max_hold);
    return r.real_target_ns;
}

// A present of game frame `id` went out at `at`; once both of the pair did, frames in the trace window get a log row.
void note_shown(uint64_t id, bool gen, int64_t at) {
    FrameRow row;
    uint64_t resyncs = 0;
    {
        std::lock_guard lk(g_row_mtx);
        FrameRow& r = g_rows[id % kRows];
        if (r.id != id) return;
        (gen ? r.gen_at_ns : r.real_at_ns) = at;
        (gen ? r.gen_shown : r.real_shown) = true;
        if (!r.real_shown || !r.gen_shown || id % kTraceEvery >= kTraceRows) return;
        row = r;
        resyncs = g_resyncs;
    }
    auto rel = [&](int64_t t) { return t ? static_cast<double>(t - row.encode_ns) / 1e6 : -1.0; };
    CYP_LOGI(kTag, "FG trace #%llu: game step %.1f ms, encode +%.1f ms, acquire %.1f ms | camera move %.3f m turn %.2f "
             "deg, warped %.2f ahead (negative: back, interpolation) | from the encode: real ready %.1f target %.1f shown %.1f, generated shown %.1f ms | "
             "latency cap %.1f ms (clock restarts %llu)",
             static_cast<unsigned long long>(row.id), static_cast<double>(row.dt_ns) / 1e6,
             static_cast<double>(row.interval_ns) / 1e6, static_cast<double>(row.acquire_ns) / 1e6,
             static_cast<double>(row.move_m), static_cast<double>(row.turn_deg), static_cast<double>(row.ahead),
             rel(row.real_ready_ns), rel(row.real_target_ns), rel(row.real_at_ns), rel(row.gen_at_ns),
             static_cast<double>(row.lat_cap_ns) / 1e6, static_cast<unsigned long long>(resyncs));
}

}  // namespace game_fg

// Present path: FSR 1 / SGSR 1 upscaler, drawable composite, frame generation: metal_runtime_present.inl
#include "metal_runtime_present.inl"

void drawable_dtor(objc::ObjcObject* o);  // with the completion tracking below

// MTLTexture wrapper of swapchain image `idx`: one object per image of the current swapchain, reset to the state of
// a fresh texture at every acquire. (Until 0.1.95 every nextDrawable allocated a new wrapper that nothing freed.)
// An image is only acquired again after its previous frame was presented, so nothing of that frame still records
// through the wrapper; render pass descriptors that keep pointing at it stay valid. Wrappers of a replaced
// swapchain are abandoned (a handful per surface change).
CypMTLTexture* swapchain_texture_wrapper(uint32_t idx, uint64_t swap_gen) {
    static std::mutex s_mtx;
    static std::vector<CypMTLTexture*> s_wrappers;
    static uint64_t s_gen = ~0ULL;
    std::lock_guard lock(s_mtx);
    if (s_gen != swap_gen) {
        s_wrappers.clear();
        s_gen = swap_gen;
    }
    if (s_wrappers.size() <= idx) s_wrappers.resize(idx + 1, nullptr);
    CypMTLTexture*& t = s_wrappers[idx];
    if (!t) {
        t = alloc_with_defaults<CypMTLTexture>(g_cls_texture);
    } else {
        construct_defaults(t);
    }
    return t;
}

// Frame rate limit (launcher / in-game panel, set_fps_limit): game frames start at least 1/limit apart. The wait
// sits in nextDrawable, where a CAMetalLayer makes its client wait too: the game blocks before it starts a frame, so
// the limit adds no latency between rendering and showing it. An even frame period is also what frame generation
// needs to place its frames evenly. A game slower than the limit never sleeps here.
std::atomic<uint32_t> g_fps_limit{0};  // frames per second, 0 = off

// Battery saver of the game's frame generation (MetalDebugOptions::mtlfx_fg_eco): the game frame period it asks for
// now, 0 = none. Defined after the GPU statistics it reads.
namespace fg_eco {
std::atomic<bool> g_on{false};
int64_t game_period_ns(int64_t now);
}  // namespace fg_eco

// What the game does with drawables ("Drawables 10.0s" log line). The game's own frame generation (FSR 3) shows two
// drawables per rendered frame, the second one through presentDrawable:afterMinimumDuration:; these counters say
// whether it asks for them and whether a present is lost on the way (two on one command buffer keep the last).
std::atomic<uint64_t> g_stat_next_drawable{0}, g_stat_next_drawable_failed{0};
std::atomic<uint64_t> g_stat_present_plain{0}, g_stat_present_min_duration{0}, g_stat_present_at_time{0};
std::atomic<uint64_t> g_stat_present_replaced{0};
std::atomic<uint64_t> g_stat_present_duration_max_us{0};  // largest afterMinimumDuration since the last log line

void pace_next_drawable() {
    static std::mutex s_mtx;      // nextDrawable comes from one thread; the lock only keeps the statics honest
    static int64_t s_target_ns = 0;
    static int64_t s_period_seen = 0;
    const uint32_t limit = g_fps_limit.load(std::memory_order_relaxed);
    const int64_t now0 = mono_now_ns();
    const bool fg = game_fg::active(now0);
    const int64_t eco_period = fg ? fg_eco::game_period_ns(now0) : 0;
    int64_t sleep_ns = 0;
    {
        std::lock_guard lock(s_mtx);
        {
            // The panel's slider passes through every value on its way: one line a second at most.
            static uint32_t s_logged = 0;
            static int64_t s_logged_ns = 0;
            const int64_t t = mono_now_ns();
            if (limit != s_logged && t - s_logged_ns > 1'000'000'000LL) {
                if (limit) {
                    CYP_LOGI(kTag, "Frame rate limit: %u fps (%.2f ms per game frame; was %u)", limit, 1000.0 / limit,
                             s_logged);
                } else {
                    CYP_LOGI(kTag, "Frame rate limit: off (was %u fps)", s_logged);
                }
                s_logged = limit;
                s_logged_ns = t;
            }
        }
        if (limit == 0 && eco_period == 0) {
            s_target_ns = 0;
            s_period_seen = 0;
            return;
        }
        const int64_t now = mono_now_ns();
        // The game's own frame generation takes two drawables per game frame: the limit is about game frames. The
        // battery saver's period, when longer, wins.
        const int64_t game_period = std::max<int64_t>(limit ? 1'000'000'000LL / limit : 0, eco_period);
        const int64_t period = game_period / (fg ? 2 : 1);
        // A new limit, the first frame or a long gap (loading, pause): start the grid at "now" rather than racing to
        // catch up with frames that never happened.
        if (period != s_period_seen || s_target_ns == 0 || now - s_target_ns > 4 * period) {
            s_period_seen = period;
            s_target_ns = now;
            return;
        }
        s_target_ns = std::max(s_target_ns + period, now);
        sleep_ns = s_target_ns - now;
    }
    if (sleep_ns > 0) {
        const int64_t t0 = mono_now_ns();
        std::this_thread::sleep_for(std::chrono::nanoseconds(sleep_ns));
        stage0::note_pace(stage0::kPaceFpsLimit, t0, mono_now_ns());
    }
}

void* layer_next_drawable(CypCAMetalLayer* l, objc::SEL) {
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return nullptr;
    apply_surface_changes();
    if (g_surface_lost.load(std::memory_order_acquire) || g_vk->swapchain() == VK_NULL_HANDLE) return nullptr;
    g_stat_next_drawable.fetch_add(1, std::memory_order_relaxed);
    pace_next_drawable();
    VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore acq_sem = VK_NULL_HANDLE;
    vkCreateSemaphore(g_vk->device(), &smci, nullptr, &acq_sem);
    uint32_t img_idx = 0;
    VkResult acq_res = VK_SUCCESS;
    const int64_t acq_t0 = mono_now_ns();
    bool acquired = acquire_drawable_image(img_idx, acq_sem, acq_res);
    const int64_t acq_t1 = mono_now_ns();
    game_fg::g_acquire_ns.fetch_add(acq_t1 - acq_t0, std::memory_order_relaxed);
    stage0::note_pace(stage0::kPaceAcquire, acq_t0, acq_t1);
    if (!acquired && acq_res == VK_ERROR_OUT_OF_DATE_KHR) {
        {
            std::lock_guard lock(g_vk_cmd_mtx);
            std::lock_guard qlock(g_vk->queue_mutex());
            vkDeviceWaitIdle(g_vk->device());
            purge_swapchain_fb_cache_locked();
            const bool ok = g_vk->recreate_swapchain();
            g_swapchain_gen.fetch_add(1, std::memory_order_relaxed);
            CYP_LOGI(kTag, "Swapchain out of date: recreated %s (%ux%u)", ok ? "ok" : "FAILED",
                     g_vk->swapchain_extent().width, g_vk->swapchain_extent().height);
        }
        acquired = acquire_drawable_image(img_idx, acq_sem, acq_res);
    }
    if (!acquired) {
        static std::atomic<uint64_t> s_fail{0};
        const uint64_t n = s_fail.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 5 || (n & (n - 1)) == 0) {
            CYP_LOGW(kTag, "acquire_next_image failed in layer_next_drawable: VkResult %d%s (x%llu)", static_cast<int>(acq_res),
                     acq_res == VK_ERROR_SURFACE_LOST_KHR ? " SURFACE_LOST" : acq_res == VK_ERROR_DEVICE_LOST ? " DEVICE_LOST" : "",
                     static_cast<unsigned long long>(n));
        }
        vkDestroySemaphore(g_vk->device(), acq_sem, nullptr);
        g_stat_next_drawable_failed.fetch_add(1, std::memory_order_relaxed);
        return nullptr;
    }
    static std::atomic<uint64_t> next_drw_id{1};
    auto* drw = static_cast<CypCAMetalDrawable*>(objc::alloc_object(g_cls_drawable, sizeof(CypCAMetalDrawable)));
    drw->layer = l;
    drw->image_index = img_idx;
    drw->swap_gen = g_swapchain_gen.load(std::memory_order_relaxed);
    drw->drawable_id = next_drw_id.fetch_add(1, std::memory_order_relaxed);
    drw->acquire_sem = acq_sem;
    // +0 like -[CAMetalLayer nextDrawable]: the caller's pool owns it; presentDrawable: retains it until the
    // presenting command buffer completed.
    objc::set_object_dtor(drw, &drawable_dtor);
    objc::autorelease_object(drw);

    // Metal: the drawable texture is drawableSize and CoreAnimation fits it into the view. The game sizes its
    // output from NSScreen (1920x1080) while the Android surface is wider (2362x1080 on the target phone): the
    // game then renders into an offscreen drawableSize texture (shaders see exactly the coordinates they
    // expect, [[position]] included) and presenting composites it centered into the swapchain image.
    const VkExtent2D sc_ext = g_vk->swapchain_extent();
    const uint32_t lw = (l && l->width) ? l->width : sc_ext.width;
    const uint32_t lh = (l && l->height) ? l->height : sc_ext.height;
    // Frame generation reads the game's frame as a texture and presents several swapchain images per frame: it
    // needs the offscreen drawable even when the sizes match (one copy into the swapchain per presented image). So
    // does a pre-rotated swapchain (portrait images holding the picture turned: the present pass turns it).
    if (lw != sc_ext.width || lh != sc_ext.height || framegen::wanted() || g_vk->swapchain_rotation() != 0) {
        if (CypMTLTexture* backing = composite_backing_texture(l, lw, lh, sc_ext)) {
            drw->texture = backing;
            drw->composite = true;
            drw->swap_image = g_vk->swapchain_images()[img_idx];
            drw->swap_extent = sc_ext;
            return drw;
        }
    }

    auto* tex = swapchain_texture_wrapper(img_idx, drw->swap_gen);
    tex->is_swapchain_image = true;
    tex->swapchain_index = img_idx;
    // Consumed (waited on) by the first command buffer that writes or presents this image.
    tex->pending_acquire_sem = acq_sem;
    tex->mtl_pixel_format = l ? l->pixel_format : 80;
    tex->width = sc_ext.width;
    tex->height = sc_ext.height;
    tex->vk_img.image = g_vk->swapchain_images()[img_idx];
    tex->vk_img.view = g_vk->swapchain_views()[img_idx];
    tex->vk_img.width = sc_ext.width;
    tex->vk_img.height = sc_ext.height;
    tex->vk_img.format = g_vk->swapchain_format();
    drw->texture = tex;
    return drw;
}
void* drawable_texture(CypCAMetalDrawable* d, objc::SEL) { return d ? d->texture : nullptr; }

// --- GPU completion tracking ------------------------------------------------------------------------
// The engine learns about GPU progress only through Metal: MTLCommandBuffer completion / scheduled
// handlers, -status, -waitUntilCompleted, GPUStartTime/GPUEndTime, and MTLSharedEvent values signalled by
// encodeSignalEvent:value: (+ notifyListener:atValue:block:). One thread waits on the submission fences
// in submission order; when a fence signals it marks the command buffer completed, applies its event
// signals, fires the event listeners that became ready and runs the completion handlers (Metal also runs
// them on an internal thread). Earlier builds ran none of this: handlers were dropped, events were set at
// encode time (before the GPU work) and waitUntilCompleted returned immediately.
struct GuestBlockLiteral {
    void* isa;
    int flags;
    int reserved;
    void* invoke;
    void* descriptor;
};
// Balances darwin_Block_copy (refcounted heap blocks, Apple Block ABI).
void release_guest_block(void* raw) { darwin_Block_release(raw); }

int64_t mono_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

struct EventSignal {
    std::atomic<uint64_t>* value = nullptr;  // MTLSharedEvent signaled_value
    void* event = nullptr;
    uint64_t target = 0;
};
struct EventWait {
    const void* event = nullptr;
    std::atomic<uint64_t>* value = nullptr;  // MTLSharedEvent signaled_value (the CPU side of the event)
    uint64_t target = 0;
};
struct CbSyncInfo {
    std::vector<void*> completed_handlers;  // heap block copies: void (^)(id<MTLCommandBuffer>)
    std::vector<void*> scheduled_handlers;
    std::vector<EventSignal> signals;
    std::vector<EventWait> waits;  // encodeWaitForEvent:value: (ev_order diagnostics)
    std::vector<CypCAMetalDrawable*> presented;  // retained; their presented handlers fire on completion
    std::vector<objc::ObjcObject*> keep;         // retained until the command buffer completed (adopt_cb_transient)
};
std::mutex g_cbsync_mtx;
std::unordered_map<const void*, CbSyncInfo> g_cbsync;  // per command buffer until commit
std::unordered_map<const void*, std::vector<void*>> g_drawable_presented;  // drawable -> void (^)(id<MTLDrawable>)
std::atomic<uint64_t> g_stat_presented_handlers{0};

// --- Lifetime of the objects Metal hands out at +0 --------------------------------------------------------------
// -commandBuffer, the *CommandEncoder methods and -nextDrawable return autoreleased objects: the caller's
// autorelease pool owns the reference (the game's Metal backend brackets its work with NSAutoreleasePool objects),
// and Metal itself keeps a command buffer's encoders alive until the buffer completes. Until 0.1.95 there were no
// pools, so every one of these objects (a render encoder is ~3.8 KiB) stayed for ever.
// Now: the creation reference goes to the caller's pool, and for encoders the command buffer holds a second one
// until the GPU finished it. An encoder therefore outlives every use the runtime makes of it (recording, the
// parallel encoder's list of sub-encoders, pointer comparisons such as raster_owner), whatever the game's pools do.
void* adopt_cb_transient(CypMTLCommandBuffer* cb, objc::ObjcObject* obj, bool returned_to_game = true) {
    if (!obj) return nullptr;
    if (cb && !cb->committed) {
        if (returned_to_game) objc::retain_object(obj);  // internal objects pass their creation reference instead
        std::lock_guard lock(g_cbsync_mtx);
        g_cbsync[cb].keep.push_back(obj);
    }
    return returned_to_game ? objc::autorelease_object(obj) : obj;
}

void release_guest_block(void* raw);

// A command buffer that dies without having been committed: drop what was queued for its completion, so that a
// later command buffer at the same address does not inherit it. (A committed one has handed it to the completion
// thread already.)
void cmd_buffer_dtor(objc::ObjcObject* o) {
    CbSyncInfo info;
    {
        std::lock_guard lock(g_cbsync_mtx);
        auto it = g_cbsync.find(o);
        if (it == g_cbsync.end()) return;
        info = std::move(it->second);
        g_cbsync.erase(it);
    }
    for (void* h : info.completed_handlers) release_guest_block(h);
    for (void* h : info.scheduled_handlers) release_guest_block(h);
    for (CypCAMetalDrawable* d : info.presented) objc::release_object(d);
    for (objc::ObjcObject* k : info.keep) objc::release_object(k);
}

void drawable_dtor(objc::ObjcObject* o) {
    std::vector<void*> handlers;
    {
        std::lock_guard lock(g_cbsync_mtx);
        auto it = g_drawable_presented.find(o);
        if (it == g_drawable_presented.end()) return;
        handlers = std::move(it->second);
        g_drawable_presented.erase(it);
    }
    for (void* h : handlers) release_guest_block(h);
}

struct PendingCompletion {
    uint64_t seq = 0;
    VkFence fence = VK_NULL_HANDLE;
    CypMTLCommandBuffer* cb = nullptr;  // retained until the handlers ran
    CbSyncInfo sync;
};
std::mutex g_cq_mtx;
std::condition_variable g_cq_cv;    // new work for the completion thread
std::condition_variable g_done_cv;  // g_completed_seq advanced
std::deque<PendingCompletion> g_cq;
std::atomic<uint64_t> g_completed_seq{0};
// When each of the last kDoneTimes submissions finished on the GPU (mono_now_ns on the completion thread), for
// gpu_done_ns: the pacer reaches a frame later than that when it held the previous one.
struct DoneTime {
    std::atomic<uint64_t> seq{0};
    std::atomic<int64_t> ns{0};
};
constexpr uint64_t kDoneTimes = 512;
DoneTime g_done_times[kDoneTimes];
// The time submission `seq` finished, 0 = not finished or too long ago.
int64_t gpu_done_ns(uint64_t seq) {
    const DoneTime& d = g_done_times[seq % kDoneTimes];
    if (d.seq.load(std::memory_order_acquire) != seq) return 0;
    return d.ns.load(std::memory_order_relaxed);
}
uint64_t g_next_submit_seq = 0;  // guarded by g_vk_cmd_mtx (assigned in cb_commit)
bool g_cq_thread_started = false;

// Statistics for the periodic "GPU sync" log line.
std::atomic<uint64_t> g_stat_handlers{0}, g_stat_sched_handlers{0}, g_stat_listeners{0}, g_stat_signals{0};
std::atomic<uint64_t> g_stat_wait_completed{0}, g_stat_wait_completed_ns{0};
std::atomic<uint64_t> g_stat_gpu_busy_ns{0}, g_stat_cmdbufs_done{0}, g_stat_max_latency_ns{0};

// Battery saver of the game's frame generation (MetalDebugOptions::mtlfx_fg_eco, the word "eco" in the marker file).
// 0.1.166 (log 084144) held the game back by accident - GPU busy 51-76% instead of 99%, about 20 game fps and 40 shown
// - and the user found it looked like the game without frame generation while the phone did much less work. A fixed
// frame limit cannot do that on a phone: the same scene runs 30 fps cool, 20 after five minutes, 16 when hot. So the
// limit follows the measured GPU load: game frames are 2k display refreshes apart (every shown frame k refreshes, even
// on screen), one level slower when the GPU stays busier than kHigh (it got slower: heat), one level faster when the
// load at the faster level would still stay below kUp (it cooled down, or the scene got lighter).
namespace fg_eco {
constexpr double kHigh = 0.85;
constexpr double kUp = 0.75;
constexpr int kDownWindows = 2;  // seconds above kHigh before slowing down
constexpr int kUpWindows = 4;    // seconds of room before speeding up
constexpr int64_t kWindowNs = 1'000'000'000;
std::mutex g_mtx;
int g_k = 0;  // display refreshes per shown frame, 0 = not started yet
int64_t g_vsync = 0;  // the refresh interval g_k counts in (the display switches its rate while the game runs)
int64_t g_win_start = 0;
uint64_t g_win_busy = 0;
int g_high = 0, g_low = 0;

int64_t game_period_ns(int64_t now) {
    if (!g_on.load(std::memory_order_relaxed)) return 0;
    const int64_t vsync = framegen::display_period_ns();
    if (vsync < 2'000'000 || vsync > 42'000'000) return 0;
    // Shown frames: at most ~60 per second, at least ~30 (fewer look worse than the game without frame generation).
    const int k_min = std::max<int>(1, static_cast<int>((16'000'000 + vsync - 1) / vsync));
    const int k_max = std::max<int>(k_min, static_cast<int>(34'000'000 / vsync));
    auto fps = [&](int k, int per) { return 1e9 / static_cast<double>(per * k * vsync); };
    std::lock_guard lk(g_mtx);
    const uint64_t busy = g_stat_gpu_busy_ns.load(std::memory_order_relaxed);
    if (g_k != 0 && g_vsync != vsync) {
        // Another display rate: the level that keeps the shown-frame interval nearest to what it was (k counts
        // refreshes: 3 at 120 Hz would be 50 ms at 60 Hz).
        const int nk = std::clamp<int>(static_cast<int>((g_k * g_vsync + vsync / 2) / vsync), k_min, k_max);
        CYP_LOGI(kTag, "FG battery saver: display refresh %.2f -> %.2f ms, every %d -> %d refreshes (%.1f game fps, "
                 "levels %d-%d)", static_cast<double>(g_vsync) / 1e6, static_cast<double>(vsync) / 1e6, g_k, nk,
                 fps(nk, 2), k_min, k_max);
        g_k = nk;
        g_high = g_low = 0;
    }
    g_vsync = vsync;
    if (g_k == 0 || now - g_win_start > 4 * kWindowNs) {
        // Frame generation starts (again): the level of the last session (the phone's heat), the middle one at first.
        if (g_k == 0) {
            g_k = std::min(k_min + 1, k_max);
            CYP_LOGI(kTag, "FG battery saver: starts at %.1f game fps (%.1f shown, every %d refreshes of %.2f ms); "
                     "levels %d-%d refreshes, slower above %.0f%% GPU busy, faster when the next level would stay below "
                     "%.0f%%", fps(g_k, 2), fps(g_k, 1), g_k, static_cast<double>(vsync) / 1e6, k_min, k_max,
                     kHigh * 100.0, kUp * 100.0);
        }
        g_win_start = now;
        g_win_busy = busy;
        g_high = g_low = 0;
        return 2 * g_k * vsync;
    }
    if (now - g_win_start >= kWindowNs) {
        const double b = static_cast<double>(busy - g_win_busy) / static_cast<double>(now - g_win_start);
        g_win_start = now;
        g_win_busy = busy;
        // GPU work per game frame stays about the same, so the load scales with the frame rate.
        const double b_up = g_k > k_min ? b * g_k / (g_k - 1) : 1e9;
        g_high = b > kHigh ? g_high + 1 : 0;
        g_low = b_up < kUp ? g_low + 1 : 0;
        int nk = g_k;
        if (g_high >= kDownWindows && g_k < k_max) {
            nk = g_k + 1;
        } else if (g_low >= kUpWindows) {
            nk = g_k - 1;
        }
        if (nk != g_k) {
            CYP_LOGI(kTag, "FG battery saver: %.1f -> %.1f game fps (%.1f shown, every %d refreshes); GPU busy %.0f%% "
                     "over the last second", fps(g_k, 2), fps(nk, 2), fps(nk, 1), nk, b * 100.0);
            g_k = nk;
            g_high = g_low = 0;
        }
    }
    return 2 * g_k * vsync;
}
}  // namespace fg_eco
// Heavy compute dispatches split the VkCommandBuffer (split_cmd_buf_after_heavy_compute_locked) only while command
// buffers actually come close to the per-IB hangcheck: every split costs a vkQueueSubmit and a full barrier, and
// splitting after every >= 1024-group dispatch made ~43 of the ~48 submissions per frame (log 125910), while the
// longest command buffer ran 79 ms.
//   * Armed when a command buffer that holds such a dispatch took longer than kSplitHeavyComputeAfterNs from its
//     last vkQueueSubmit (or the end of the command buffer before it) to its fence. Up to 0.1.117 the clock started
//     at the top of commit and any command buffer armed it: log 232928 armed on the loading screen (1192 ms, with
//     the GPU 8 % busy in the window before and pipelines compiling), and the splitting stayed on for the session.
//   * Disarmed after kSplitHeavyComputeIdleNs without a command buffer with heavy dispatches above
//     kSplitHeavyComputeKeepNs (all its chunks together: the fence is on the last one). A second arming stays for
//     the rest of the run: the load that needs the splitting has then shown that it comes back.
constexpr uint32_t kHeavyDispatchGroups = 1024;
constexpr int64_t kSplitHeavyComputeAfterNs = 1'000'000'000;
constexpr int64_t kSplitHeavyComputeKeepNs = 250'000'000;
constexpr int64_t kSplitHeavyComputeIdleNs = 20'000'000'000;
std::atomic<bool> g_split_heavy_compute{false};

// Completion thread only. `ran_ns`: from the command buffer's last vkQueueSubmit (or the previous completion) to its
// fence; `done_ns`: when the fence signalled.
void split_heavy_compute_update(const CypMTLCommandBuffer* cb, int64_t ran_ns, int64_t done_ns) {
    static int64_t s_last_long_ns = 0;
    static uint32_t s_armings = 0, s_other_logs = 0;
    const bool heavy = cb->heavy_dispatches != 0;
    if (heavy && ran_ns > kSplitHeavyComputeKeepNs) s_last_long_ns = done_ns;
    if (!g_split_heavy_compute.load(std::memory_order_relaxed)) {
        if (ran_ns <= kSplitHeavyComputeAfterNs) return;
        const double commit_ms = static_cast<double>(std::max<int64_t>(0, cb->queued_ns - cb->submit_ns)) * 1e-6;
        const int compiling = g_pipeline_compile_depth.load(std::memory_order_relaxed);
        if (!heavy) {
            // Splitting after heavy dispatches cannot shorten this one: name it instead of arming.
            if (s_other_logs++ < 8) {
                CYP_LOGW(kTag, "Command buffer #%llu took %.0f ms from its submit to its fence without a compute dispatch "
                         "of >= %u groups (commit to submit %.0f ms, swapchain passes %u, pipeline compiles running "
                         "now: %d): heavy-compute splitting stays off",
                         static_cast<unsigned long long>(cb->submit_seq), static_cast<double>(ran_ns) * 1e-6,
                         kHeavyDispatchGroups, commit_ms, cb->swap_passes, compiling);
            }
            return;
        }
        g_split_heavy_compute.store(true, std::memory_order_relaxed);
        ++s_armings;
        CYP_LOGW(kTag, "A command buffer ran %.0f ms on the GPU (kgsl hangcheck ~2 s per IB): heavy compute "
                 "dispatches (>= %u groups) now end their VkCommandBuffer (separate submissions). Command buffer "
                 "#%llu: %u heavy dispatches, commit to submit %.0f ms, swapchain passes %u, pipeline compiles "
                 "running now: %d; arming %u (%s)",
                 static_cast<double>(ran_ns) * 1e-6, kHeavyDispatchGroups,
                 static_cast<unsigned long long>(cb->submit_seq), cb->heavy_dispatches, commit_ms, cb->swap_passes,
                 compiling, s_armings,
                 s_armings < 2 ? "ends after 20 s without a command buffer above 250 ms" : "stays for this run");
        return;
    }
    if (s_armings < 2 && done_ns - s_last_long_ns > kSplitHeavyComputeIdleNs) {
        g_split_heavy_compute.store(false, std::memory_order_relaxed);
        CYP_LOGI(kTag, "No command buffer with heavy compute dispatches above %lld ms for %lld s: heavy compute "
                 "dispatches share their VkCommandBuffer again",
                 static_cast<long long>(kSplitHeavyComputeKeepNs / 1'000'000),
                 static_cast<long long>(kSplitHeavyComputeIdleNs / 1'000'000'000));
    }
}
// MetalFX scaler encodes (temporal / spatial): shows in the pacing log whether the game upscales through MetalFX
// (0 while another upscaler such as FSR, or none, is active).
std::atomic<uint64_t> g_stat_mtlfx_temporal{0}, g_stat_mtlfx_spatial{0};
// MetalFX frame interpolation (metal_runtime_mtlfx.inl): encodes, generated frames written, interpolators created.
std::atomic<uint64_t> g_stat_mtlfx_interp{0}, g_stat_mtlfx_interp_copied{0}, g_stat_mtlfx_interp_created{0},
    g_stat_mtlfx_interp_warped{0};
std::atomic<uint64_t> g_stat_samplers_unique{0}, g_stat_samplers_reused{0};
std::atomic<uint64_t> g_stat_gpu_errors{0};

struct EventListener {
    uint64_t value = 0;
    void* block = nullptr;  // void (^)(id<MTLSharedEvent>, uint64_t)
};
std::mutex g_ev_mtx;
std::condition_variable g_ev_cv;  // any MTLSharedEvent value changed
std::unordered_map<const void*, std::vector<EventListener>> g_ev_listeners;

void fire_event_listeners(void* ev, std::atomic<uint64_t>* value) {
    if (!ev || !value) return;
    std::vector<EventListener> ready;
    {
        std::lock_guard lock(g_ev_mtx);
        auto it = g_ev_listeners.find(ev);
        if (it == g_ev_listeners.end()) return;
        const uint64_t now = value->load(std::memory_order_acquire);
        auto& v = it->second;
        for (size_t i = 0; i < v.size();) {
            if (v[i].value <= now) {
                ready.push_back(v[i]);
                v.erase(v.begin() + static_cast<std::ptrdiff_t>(i));
            } else {
                ++i;
            }
        }
        if (v.empty()) g_ev_listeners.erase(it);
    }
    for (const auto& l : ready) {
        auto* b = static_cast<GuestBlockLiteral*>(l.block);
        if (b && b->invoke) {
            reinterpret_cast<void (*)(void*, void*, uint64_t)>(b->invoke)(b, ev, l.value);
        }
        release_guest_block(l.block);
        g_stat_listeners.fetch_add(1, std::memory_order_relaxed);
    }
}

void set_shared_event_value(void* ev, std::atomic<uint64_t>* value, uint64_t v) {
    if (!value) return;
    {
        std::lock_guard lock(g_ev_mtx);
        value->store(v, std::memory_order_release);
    }
    g_ev_cv.notify_all();
    fire_event_listeners(ev, value);
}

void add_event_listener(void* ev, std::atomic<uint64_t>* value, uint64_t at, void* block) {
    if (!ev || !value || !block) return;
    void* copy = darwin_Block_copy(block);
    {
        std::lock_guard lock(g_ev_mtx);
        g_ev_listeners[ev].push_back({at, copy});
    }
    // Already reached: Metal notifies right away.
    fire_event_listeners(ev, value);
}

bool wait_shared_event(std::atomic<uint64_t>* value, uint64_t v, uint64_t timeout_ms) {
    if (!value) return false;
    std::unique_lock lock(g_ev_mtx);
    return g_ev_cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                            [&] { return value->load(std::memory_order_acquire) >= v; });
}

void invoke_cb_handlers(std::vector<void*>& handlers, CypMTLCommandBuffer* cb) {
    for (void* h : handlers) {
        auto* b = static_cast<GuestBlockLiteral*>(h);
        if (b && b->invoke) reinterpret_cast<void (*)(void*, void*)>(b->invoke)(b, cb);
        release_guest_block(h);
    }
    handlers.clear();
}

void completion_thread_main() {
    for (;;) {
        PendingCompletion pc;
        {
            std::unique_lock lock(g_cq_mtx);
            g_cq_cv.wait(lock, [] { return !g_cq.empty(); });
            pc = std::move(g_cq.front());
            g_cq.pop_front();
        }
        // Metal runs the handlers inside an autorelease pool of its own: what they autorelease dies with this
        // iteration.
        objc::AutoreleasePoolScope handler_pool;
        if (pc.cb) pc.cb->status.store(3, std::memory_order_release);  // MTLCommandBufferStatusScheduled
        g_stat_sched_handlers.fetch_add(pc.sync.scheduled_handlers.size(), std::memory_order_relaxed);
        invoke_cb_handlers(pc.sync.scheduled_handlers, pc.cb);

        uint32_t status = 4;  // MTLCommandBufferStatusCompleted
        const int64_t wait_start = mono_now_ns();
        if (pc.fence != VK_NULL_HANDLE && g_vk && g_vk->device() != VK_NULL_HANDLE) {
            bool warned = false;
            for (;;) {
                const VkResult r = vkWaitForFences(g_vk->device(), 1, &pc.fence, VK_TRUE, 100000000ULL);
                if (r == VK_SUCCESS) break;
                if (r == VK_TIMEOUT) {
                    if (!warned && mono_now_ns() - wait_start > 5000000000LL) {
                        warned = true;
                        CYP_LOGW(kTag, "GPU: command buffer #%llu still running after 5 s (GPU hang or very long work)",
                                 static_cast<unsigned long long>(pc.seq));
                        // Name the stuck work now, while its command buffer is still inside the breadcrumb
                        // window (the game keeps submitting until the driver declares DEVICE_LOST).
                        static std::atomic<bool> s_hang_dumped{false};
                        if (!s_hang_dumped.exchange(true)) dump_breadcrumbs(true);
                    }
                    continue;
                }
                status = 5;  // MTLCommandBufferStatusError (DEVICE_LOST)
                if (g_stat_gpu_errors.fetch_add(1, std::memory_order_relaxed) == 0) {
                    CYP_LOGE(kTag, "GPU: waiting for command buffer #%llu failed: VkResult %d",
                             static_cast<unsigned long long>(pc.seq), static_cast<int>(r));
                }
                break;
            }
        }
        const int64_t done_ns = mono_now_ns();
        if (status == 4 && pc.fence != VK_NULL_HANDLE) gpu_timing_collect(pc.seq);
        if (pc.cb) {
            // GPU busy time: from max(submit, previous completion) to this completion.
            static int64_t s_prev_done = 0;
            const int64_t begin = std::max(pc.cb->submit_ns, s_prev_done);
            if (done_ns > begin) g_stat_gpu_busy_ns.fetch_add(static_cast<uint64_t>(done_ns - begin), std::memory_order_relaxed);
            // For the hangcheck guard the clock starts when the driver had the whole command buffer (queued_ns).
            const int64_t ran_ns =
                done_ns - std::max(pc.cb->queued_ns != 0 ? pc.cb->queued_ns : pc.cb->submit_ns, s_prev_done);
            s_prev_done = done_ns;
            stage0::note_cmdbuf_done(pc.cb, done_ns, pc.fence != VK_NULL_HANDLE);
            if (status == 4 && pc.fence != VK_NULL_HANDLE) split_heavy_compute_update(pc.cb, ran_ns, done_ns);
            const uint64_t lat = static_cast<uint64_t>(std::max<int64_t>(0, done_ns - pc.cb->submit_ns));
            uint64_t prev_max = g_stat_max_latency_ns.load(std::memory_order_relaxed);
            while (lat > prev_max && !g_stat_max_latency_ns.compare_exchange_weak(prev_max, lat)) {}
            pc.cb->complete_ns.store(done_ns, std::memory_order_release);
            pc.cb->status.store(status, std::memory_order_release);
        }
        g_stat_cmdbufs_done.fetch_add(1, std::memory_order_relaxed);
        {
            DoneTime& dt = g_done_times[pc.seq % kDoneTimes];
            dt.ns.store(done_ns, std::memory_order_relaxed);
            dt.seq.store(pc.seq, std::memory_order_release);
        }
        {
            std::lock_guard lock(g_cq_mtx);
            g_completed_seq.store(pc.seq, std::memory_order_release);
        }
        g_done_cv.notify_all();

        for (const auto& s : pc.sync.signals) {
            // MTLSharedEvent values only move forward.
            if (s.value && s.value->load(std::memory_order_acquire) < s.target) set_shared_event_value(s.event, s.value, s.target);
            g_stat_signals.fetch_add(1, std::memory_order_relaxed);
        }
        g_stat_handlers.fetch_add(pc.sync.completed_handlers.size(), std::memory_order_relaxed);
        invoke_cb_handlers(pc.sync.completed_handlers, pc.cb);
        for (CypCAMetalDrawable* d : pc.sync.presented) {
            d->presented_time = static_cast<double>(done_ns) * 1e-9;
            std::vector<void*> hs;
            {
                std::lock_guard lock(g_cbsync_mtx);
                auto it = g_drawable_presented.find(d);
                if (it != g_drawable_presented.end()) {
                    hs = std::move(it->second);
                    g_drawable_presented.erase(it);
                }
            }
            g_stat_presented_handlers.fetch_add(hs.size(), std::memory_order_relaxed);
            for (void* h : hs) {
                auto* b = static_cast<GuestBlockLiteral*>(h);
                if (b && b->invoke) reinterpret_cast<void (*)(void*, void*)>(b->invoke)(b, d);
                release_guest_block(h);
            }
            objc::release_object(d);
        }
        // The GPU is done with this command buffer: its encoders (and what else it kept alive) lose the reference
        // the command buffer held (adopt_cb_transient).
        for (objc::ObjcObject* k : pc.sync.keep) objc::release_object(k);
        if (pc.cb) objc::release_object(pc.cb);
    }
}

// Called by cb_commit with g_vk_cmd_mtx held, after vkQueueSubmit (fence may be VK_NULL_HANDLE when the
// command buffer could not be recorded: it then completes immediately).
void enqueue_completion(CypMTLCommandBuffer* cb, VkFence fence) {
    PendingCompletion pc;
    pc.seq = cb->submit_seq;
    pc.fence = fence;
    pc.cb = cb;
    objc::retain_object(cb);
    {
        std::lock_guard lock(g_cbsync_mtx);
        auto it = g_cbsync.find(cb);
        if (it != g_cbsync.end()) {
            pc.sync = std::move(it->second);
            g_cbsync.erase(it);
        }
    }
    {
        std::lock_guard lock(g_cq_mtx);
        if (!g_cq_thread_started) {
            g_cq_thread_started = true;
            std::thread(completion_thread_main).detach();
            CYP_LOGI(kTag, "GPU completion thread started (command buffer handlers, status, MTLSharedEvent signals)");
        }
        g_cq.push_back(std::move(pc));
    }
    g_cq_cv.notify_one();
}

void cb_add_completed_handler(CypMTLCommandBuffer* cb, objc::SEL, void* block) {
    if (!cb || !block) return;
    if (cb->status.load(std::memory_order_acquire) >= 4) {
        // Added after completion: run it right away.
        std::vector<void*> one{darwin_Block_copy(block)};
        invoke_cb_handlers(one, cb);
        return;
    }
    if (cb->submit_seq != 0) {
        // Metal forbids adding handlers after commit; the entry was already handed to the completion
        // thread, so this one would never run.
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
            CYP_LOGW(kTag, "addCompletedHandler: called after commit on command buffer #%llu (handler dropped)",
                     static_cast<unsigned long long>(cb->submit_seq));
        }
        return;
    }
    std::lock_guard lock(g_cbsync_mtx);
    g_cbsync[cb].completed_handlers.push_back(darwin_Block_copy(block));
}
void cb_add_scheduled_handler(CypMTLCommandBuffer* cb, objc::SEL, void* block) {
    if (!cb || !block) return;
    if (cb->status.load(std::memory_order_acquire) >= 3) {
        std::vector<void*> one{darwin_Block_copy(block)};
        invoke_cb_handlers(one, cb);
        return;
    }
    std::lock_guard lock(g_cbsync_mtx);
    g_cbsync[cb].scheduled_handlers.push_back(darwin_Block_copy(block));
}
void drawable_add_presented_handler(CypCAMetalDrawable* d, objc::SEL, void* block) {
    if (!d || !block) return;
    void* copy = darwin_Block_copy(block);
    if (d->presented_time > 0.0) {  // already presented
        auto* b = static_cast<GuestBlockLiteral*>(copy);
        if (b && b->invoke) reinterpret_cast<void (*)(void*, void*)>(b->invoke)(b, d);
        release_guest_block(copy);
        return;
    }
    std::lock_guard lock(g_cbsync_mtx);
    g_drawable_presented[d].push_back(copy);
}
void cb_queue_present(CypMTLCommandBuffer* cb, CypCAMetalDrawable* d) {
    if (!cb || !d) return;
    objc::retain_object(d);
    std::lock_guard lock(g_cbsync_mtx);
    g_cbsync[cb].presented.push_back(d);
}
// DIAGNOSTIC (0.1.196, black silhouettes / dotted foliage on Turnip): encodeWaitForEvent: is not a GPU wait here, the
// runtime relies on submission order. This checks that order at every commit: a command buffer that waits for an
// event value no earlier-committed command buffer signals runs on the GPU before the work it waits for. All state
// under g_cbsync_mtx; on_commit is called under g_vk_cmd_mtx, so its order is the submission order.
namespace ev_order {
std::unordered_map<const void*, uint64_t> g_committed;  // event -> highest value signalled by a committed buffer
struct Early {
    const void* event;
    uint64_t target;
    uint64_t seq;  // submission of the waiting buffer
    int64_t ns;
};
std::vector<Early> g_early;  // waits submitted before their signal, until the signal is committed
std::atomic<uint64_t> g_waits{0}, g_waits_early{0}, g_plain_waits{0}, g_plain_signals{0};
std::atomic<uint32_t> g_logs{0};

void on_commit(CypMTLCommandBuffer* cb, uint64_t seq) {
    std::lock_guard lock(g_cbsync_mtx);
    auto it = g_cbsync.find(cb);
    if (it == g_cbsync.end()) return;
    const CbSyncInfo& info = it->second;
    // The game waits for and signals the same value inside one command buffer (log 001133: every wait of the first
    // event is signalled by the buffer that waits); recording keeps one buffer's encoders in order, so those count.
    auto own_signal = [&info](const void* ev) {
        uint64_t v = 0;
        for (const EventSignal& s : info.signals) {
            if (s.event == ev && s.target > v) v = s.target;
        }
        return v;
    };
    for (const EventWait& w : info.waits) {
        g_waits.fetch_add(1, std::memory_order_relaxed);
        auto c = g_committed.find(w.event);
        const uint64_t committed = (c == g_committed.end()) ? 0 : c->second;
        const uint64_t cpu = w.value ? w.value->load(std::memory_order_acquire) : 0;
        if (committed >= w.target || cpu >= w.target || own_signal(w.event) >= w.target) continue;
        g_waits_early.fetch_add(1, std::memory_order_relaxed);
        if (g_early.size() < 4096) g_early.push_back({w.event, w.target, seq, mono_now_ns()});
        if (g_logs.fetch_add(1, std::memory_order_relaxed) < 30) {
            CYP_LOGW(kTag, "EVENT ORDER: command buffer #%llu committed waiting for event %p value %llu, but no "
                     "committed command buffer signals it yet (committed signals up to %llu, CPU value %llu): the GPU "
                     "runs it BEFORE the work it waits for", static_cast<unsigned long long>(seq), w.event,
                     static_cast<unsigned long long>(w.target), static_cast<unsigned long long>(committed),
                     static_cast<unsigned long long>(cpu));
        }
    }
    for (const EventSignal& s : info.signals) {
        uint64_t& c = g_committed[s.event];
        if (s.target > c) c = s.target;
        for (auto e = g_early.begin(); e != g_early.end();) {
            if (e->event != s.event || e->target > s.target) {
                ++e;
                continue;
            }
            if (g_logs.fetch_add(1, std::memory_order_relaxed) < 60) {
                CYP_LOGW(kTag, "EVENT ORDER: event %p value %llu signalled by command buffer #%llu, %llu submissions "
                         "and %.1f ms after command buffer #%llu that waits for it", s.event,
                         static_cast<unsigned long long>(e->target), static_cast<unsigned long long>(seq),
                         static_cast<unsigned long long>(seq - e->seq),
                         static_cast<double>(mono_now_ns() - e->ns) / 1e6, static_cast<unsigned long long>(e->seq));
            }
            e = g_early.erase(e);
        }
    }
}

// -setSignaledValue: from the CPU. A wait it satisfies that was already submitted ran on the GPU without waiting.
std::atomic<uint64_t> g_cpu_late{0};
void on_cpu_signal(const void* ev, uint64_t v) {
    std::lock_guard lock(g_cbsync_mtx);
    for (auto e = g_early.begin(); e != g_early.end();) {
        if (e->event != ev || e->target > v) {
            ++e;
            continue;
        }
        g_cpu_late.fetch_add(1, std::memory_order_relaxed);
        const uint64_t done = g_completed_seq.load(std::memory_order_acquire);
        if (g_logs.fetch_add(1, std::memory_order_relaxed) < 60) {
            CYP_LOGW(kTag, "EVENT ORDER: event %p value %llu set by the CPU (setSignaledValue) %.1f ms after command "
                     "buffer #%llu that waits for it was submitted; the GPU had %s it (completed up to #%llu)", ev,
                     static_cast<unsigned long long>(e->target), static_cast<double>(mono_now_ns() - e->ns) / 1e6,
                     static_cast<unsigned long long>(e->seq), done >= e->seq ? "already FINISHED" : "not finished",
                     static_cast<unsigned long long>(done));
        }
        e = g_early.erase(e);
    }
}
}  // namespace ev_order

void cb_queue_event_wait(CypMTLCommandBuffer* cb, void* ev, std::atomic<uint64_t>* value, uint64_t v) {
    if (!cb || !ev || !value) return;
    objc::retain_object(static_cast<objc::ObjcObject*>(ev));
    std::lock_guard lock(g_cbsync_mtx);
    CbSyncInfo& info = g_cbsync[cb];
    info.waits.push_back({ev, value, v});
    info.keep.push_back(static_cast<objc::ObjcObject*>(ev));
}

void cb_queue_event_signal(CypMTLCommandBuffer* cb, void* ev, std::atomic<uint64_t>* value, uint64_t v) {
    if (!cb || !ev || !value) return;
    // `value` points into the event object: the command buffer keeps the event alive until the signal was applied
    // (Metal retains it too).
    objc::retain_object(static_cast<objc::ObjcObject*>(ev));
    std::lock_guard lock(g_cbsync_mtx);
    CbSyncInfo& info = g_cbsync[cb];
    info.signals.push_back({value, ev, v});
    info.keep.push_back(static_cast<objc::ObjcObject*>(ev));
}

// Blocks until the command buffer's GPU work finished (no-op for never-committed buffers, which Metal
// would wait on forever).
void cb_wait_completed(CypMTLCommandBuffer* cb, objc::SEL) {
    if (!cb || cb->submit_seq == 0) return;
    if (g_completed_seq.load(std::memory_order_acquire) >= cb->submit_seq) return;
    const int64_t t0 = mono_now_ns();
    {
        std::unique_lock lock(g_cq_mtx);
        g_done_cv.wait(lock, [cb] { return g_completed_seq.load(std::memory_order_acquire) >= cb->submit_seq; });
    }
    g_stat_wait_completed.fetch_add(1, std::memory_order_relaxed);
    g_stat_wait_completed_ns.fetch_add(static_cast<uint64_t>(mono_now_ns() - t0), std::memory_order_relaxed);
}

// --- Vulkan call accounting (performance diagnostics) ----------------------------------------------------------
// Every vk* entry point below is replaced by a thunk that counts calls (per window, per frame in the log) and, for
// the calls that can block or allocate, the CPU time spent inside the driver. State-setting commands also count
// redundant calls: the same pipeline / viewport / scissor / descriptor set / index buffer as the previous call on the
// same command buffer (tracked per recording thread), i.e. work the runtime could skip.
#define CYP_VK_COUNTED(X)                                                                                         \
    X(vkCmdBeginRenderPass, 0) X(vkCmdEndRenderPass, 0) X(vkCmdExecuteCommands, 0) X(vkCmdBindVertexBuffers, 0)  \
    X(vkCmdBlitImage, 0) X(vkCmdClearColorImage, 0) X(vkCmdClearDepthStencilImage, 0) X(vkCmdCopyBuffer, 0)      \
    X(vkCmdCopyBufferToImage, 0) X(vkCmdCopyImage, 0) X(vkCmdCopyImageToBuffer, 0) X(vkCmdDispatch, 0)           \
    X(vkCmdDispatchIndirect, 0) X(vkCmdDraw, 0) X(vkCmdDrawIndexed, 0) X(vkCmdDrawIndexedIndirect, 0)            \
    X(vkCmdDrawIndirect, 0) X(vkCmdFillBuffer, 0) X(vkCmdPipelineBarrier, 0) X(vkCmdSetBlendConstants, 0)        \
    X(vkCmdSetDepthBias, 0) X(vkCmdSetStencilCompareMask, 0) X(vkCmdSetStencilReference, 0)                      \
    X(vkCmdSetStencilWriteMask, 0) X(vkCmdWriteTimestamp, 0) X(vkCmdResetQueryPool, 0) X(vkQueueSubmit, 1)       \
    X(vkQueuePresentKHR, 1) X(vkAcquireNextImageKHR, 1) X(vkWaitForFences, 1) X(vkGetFenceStatus, 1)             \
    X(vkResetFences, 1) X(vkDeviceWaitIdle, 1) X(vkQueueWaitIdle, 1) X(vkAllocateMemory, 1) X(vkFreeMemory, 1)   \
    X(vkMapMemory, 1) X(vkCreateBuffer, 1) X(vkDestroyBuffer, 1) X(vkCreateImage, 1) X(vkDestroyImage, 1)        \
    X(vkCreateImageView, 1) X(vkDestroyImageView, 1) X(vkCreateFramebuffer, 1) X(vkCreateRenderPass, 1)          \
    X(vkCreateGraphicsPipelines, 1) X(vkCreateComputePipelines, 1) X(vkUpdateDescriptorSets, 1)                  \
    X(vkAllocateDescriptorSets, 1) X(vkAllocateCommandBuffers, 1) X(vkFreeCommandBuffers, 1)                    \
    X(vkBeginCommandBuffer, 1) X(vkEndCommandBuffer, 1) X(vkCreateFence, 1) X(vkDestroyFence, 1)                 \
    X(vkCreateSemaphore, 1) X(vkDestroySemaphore, 1) X(vkGetQueryPoolResults, 1) X(vkCreateSampler, 1)
// Hand-written thunks (redundancy checks); index after the generic ones.
#define CYP_VK_STATEFUL(X) \
    X(vkCmdBindPipeline) X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdBindDescriptorSets) X(vkCmdBindIndexBuffer) X(vkCmdPushConstants)

enum VkCallId : size_t {
#define CYP_VK_ENUM(name, timed) kVc_##name,
    CYP_VK_COUNTED(CYP_VK_ENUM)
#undef CYP_VK_ENUM
#define CYP_VK_ENUM2(name) kVc_##name,
    CYP_VK_STATEFUL(CYP_VK_ENUM2)
#undef CYP_VK_ENUM2
    kVcCount
};
constexpr const char* kVkCallNames[kVcCount] = {
#define CYP_VK_NAME(name, timed) #name,
    CYP_VK_COUNTED(CYP_VK_NAME)
#undef CYP_VK_NAME
#define CYP_VK_NAME2(name) #name,
    CYP_VK_STATEFUL(CYP_VK_NAME2)
#undef CYP_VK_NAME2
};
// Counters are per thread: until 0.1.95 every Vulkan call of every recording thread did an atomic add on one shared
// array (neighbouring counters on the same cache lines), so seven threads recording ~17k calls per frame kept those
// lines bouncing between cores -- the diagnostics slowed down exactly what they measured. Each thread now writes
// its own block (single writer: plain load + store); the log line sums the blocks.
struct VkCallCounters {
    std::array<std::atomic<uint64_t>, kVcCount> n{}, ns{}, redundant{}, max_ns{};
};
std::mutex g_vk_counters_mtx;
std::vector<VkCallCounters*> g_vk_counters;  // one per thread that ever recorded; never freed
bool g_vk_thunks_installed = false;

VkCallCounters& vk_counters() {
    thread_local VkCallCounters* t = nullptr;
    if (!t) {
        t = new VkCallCounters();
        std::lock_guard lock(g_vk_counters_mtx);
        g_vk_counters.push_back(t);
    }
    return *t;
}
inline void bump(std::atomic<uint64_t>& c, uint64_t d = 1) {
    c.store(c.load(std::memory_order_relaxed) + d, std::memory_order_relaxed);
}

template <size_t I, bool Timed, typename R, typename... A>
struct VkThunk {
    static inline R(VKAPI_PTR* orig)(A...) = nullptr;
    struct Timer {
        int64_t t0;
        VkCallCounters* c;
        ~Timer() {
            const uint64_t d = static_cast<uint64_t>(mono_now_ns() - t0);
            bump(c->ns[I], d);
            if (d > c->max_ns[I].load(std::memory_order_relaxed)) c->max_ns[I].store(d, std::memory_order_relaxed);
        }
    };
    static R VKAPI_PTR call(A... a) {
        VkCallCounters& c = vk_counters();
        bump(c.n[I]);
        if constexpr (Timed) {
            Timer t{mono_now_ns(), &c};
            return orig(a...);
        } else {
            return orig(a...);
        }
    }
};
template <size_t I, bool Timed, typename R, typename... A>
void install_vk_thunk(R(VKAPI_PTR*& p)(A...)) {
    if (!p) return;
    VkThunk<I, Timed, R, A...>::orig = p;
    p = &VkThunk<I, Timed, R, A...>::call;
}

// Last state sent to the command buffer this thread recorded into last.
struct VkRecState {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkPipeline pipe[2]{};  // graphics, compute
    VkViewport vp{};
    VkRect2D sc{};
    bool vp_valid = false, sc_valid = false;
    uint64_t ds_hash[2]{};
    VkBuffer ib = VK_NULL_HANDLE;
    VkDeviceSize ib_off = 0;
    VkIndexType ib_type = VK_INDEX_TYPE_MAX_ENUM;
    uint64_t pc_hash = 0;
};
VkRecState& rec_state(VkCommandBuffer cmd) {
    thread_local VkRecState s;
    if (s.cmd != cmd) s = VkRecState{cmd};
    return s;
}
PFN_vkCmdBindPipeline g_orig_bind_pipeline = nullptr;
PFN_vkCmdSetViewport g_orig_set_viewport = nullptr;
PFN_vkCmdSetScissor g_orig_set_scissor = nullptr;
PFN_vkCmdBindDescriptorSets g_orig_bind_ds = nullptr;
PFN_vkCmdBindIndexBuffer g_orig_bind_ib = nullptr;
PFN_vkCmdPushConstants g_orig_push_constants = nullptr;
void count_call(size_t i, bool redundant) {
    VkCallCounters& c = vk_counters();
    bump(c.n[i]);
    if (redundant) bump(c.redundant[i]);
}
// Eight bytes per step (the push-constant block is hashed on every draw; byte-wise FNV took 168 multiplies).
uint64_t fnv_bytes(uint64_t h, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    while (n >= 8) {
        uint64_t w;
        std::memcpy(&w, b, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ULL;
        h ^= h >> 29;
        b += 8;
        n -= 8;
    }
    for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ULL;
    return h;
}
void VKAPI_PTR thunk_bind_pipeline(VkCommandBuffer cmd, VkPipelineBindPoint bp, VkPipeline p) {
    VkRecState& s = rec_state(cmd);
    const int k = bp == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0;
    count_call(kVc_vkCmdBindPipeline, s.pipe[k] == p);
    s.pipe[k] = p;
    g_orig_bind_pipeline(cmd, bp, p);
}
void VKAPI_PTR thunk_set_viewport(VkCommandBuffer cmd, uint32_t first, uint32_t n, const VkViewport* v) {
    VkRecState& s = rec_state(cmd);
    const bool same = first == 0 && n == 1 && s.vp_valid && std::memcmp(&s.vp, v, sizeof(VkViewport)) == 0;
    count_call(kVc_vkCmdSetViewport, same);
    if (first == 0 && n >= 1) {
        s.vp = v[0];
        s.vp_valid = true;
    }
    g_orig_set_viewport(cmd, first, n, v);
}
void VKAPI_PTR thunk_set_scissor(VkCommandBuffer cmd, uint32_t first, uint32_t n, const VkRect2D* r) {
    VkRecState& s = rec_state(cmd);
    const bool same = first == 0 && n == 1 && s.sc_valid && std::memcmp(&s.sc, r, sizeof(VkRect2D)) == 0;
    count_call(kVc_vkCmdSetScissor, same);
    if (first == 0 && n >= 1) {
        s.sc = r[0];
        s.sc_valid = true;
    }
    g_orig_set_scissor(cmd, first, n, r);
}
void VKAPI_PTR thunk_bind_ds(VkCommandBuffer cmd, VkPipelineBindPoint bp, VkPipelineLayout layout, uint32_t first,
                             uint32_t n, const VkDescriptorSet* sets, uint32_t ndyn, const uint32_t* dyn) {
    VkRecState& s = rec_state(cmd);
    const int k = bp == VK_PIPELINE_BIND_POINT_COMPUTE ? 1 : 0;
    uint64_t h = 1469598103934665603ULL;
    h = fnv_bytes(h, &layout, sizeof(layout));
    h = fnv_bytes(h, &first, sizeof(first));
    h = fnv_bytes(h, sets, sizeof(VkDescriptorSet) * n);
    if (ndyn) h = fnv_bytes(h, dyn, sizeof(uint32_t) * ndyn);
    count_call(kVc_vkCmdBindDescriptorSets, s.ds_hash[k] == h);
    s.ds_hash[k] = h;
    g_orig_bind_ds(cmd, bp, layout, first, n, sets, ndyn, dyn);
}
void VKAPI_PTR thunk_bind_ib(VkCommandBuffer cmd, VkBuffer b, VkDeviceSize off, VkIndexType t) {
    VkRecState& s = rec_state(cmd);
    count_call(kVc_vkCmdBindIndexBuffer, s.ib == b && s.ib_off == off && s.ib_type == t);
    s.ib = b;
    s.ib_off = off;
    s.ib_type = t;
    g_orig_bind_ib(cmd, b, off, t);
}
void VKAPI_PTR thunk_push_constants(VkCommandBuffer cmd, VkPipelineLayout layout, VkShaderStageFlags st, uint32_t off,
                                    uint32_t size, const void* data) {
    VkRecState& s = rec_state(cmd);
    uint64_t h = fnv_bytes(1469598103934665603ULL, &layout, sizeof(layout));
    h = fnv_bytes(h, &st, sizeof(st));
    h = fnv_bytes(h, &off, sizeof(off));
    h = fnv_bytes(h, data, size);
    count_call(kVc_vkCmdPushConstants, s.pc_hash == h);
    s.pc_hash = h;
    g_orig_push_constants(cmd, layout, st, off, size, data);
}

// Once, after the device exists (performance diagnostics only). The pointers are swapped while no other thread
// records yet; a racing call would still reach the driver through either pointer.
void install_vk_call_accounting() {
    if (g_vk_thunks_installed) return;
    g_vk_thunks_installed = true;
#define CYP_VK_INSTALL(name, timed) install_vk_thunk<kVc_##name, (timed) != 0>(name);
    CYP_VK_COUNTED(CYP_VK_INSTALL)
#undef CYP_VK_INSTALL
    if (vkCmdBindPipeline) { g_orig_bind_pipeline = vkCmdBindPipeline; vkCmdBindPipeline = &thunk_bind_pipeline; }
    if (vkCmdSetViewport) { g_orig_set_viewport = vkCmdSetViewport; vkCmdSetViewport = &thunk_set_viewport; }
    if (vkCmdSetScissor) { g_orig_set_scissor = vkCmdSetScissor; vkCmdSetScissor = &thunk_set_scissor; }
    if (vkCmdBindDescriptorSets) { g_orig_bind_ds = vkCmdBindDescriptorSets; vkCmdBindDescriptorSets = &thunk_bind_ds; }
    if (vkCmdBindIndexBuffer) { g_orig_bind_ib = vkCmdBindIndexBuffer; vkCmdBindIndexBuffer = &thunk_bind_ib; }
    if (vkCmdPushConstants) { g_orig_push_constants = vkCmdPushConstants; vkCmdPushConstants = &thunk_push_constants; }
    CYP_LOGI(kTag, "Vulkan call accounting installed (%zu entry points): per-frame counts in the \"Vulkan calls\" lines",
             static_cast<size_t>(kVcCount));
}

// Per-frame Vulkan call counts of the window: commands sorted by count (with the redundant share), then the calls
// that cost the most CPU time inside the driver.
void log_vk_call_window(double secs, uint64_t frames) {
    if (!g_vk_thunks_installed) return;
    static std::array<uint64_t, kVcCount> s_prev_n{}, s_prev_ns{}, s_prev_red{};
    struct Row {
        size_t i;
        uint64_t n, ns, red, max_ns;
    };
    std::vector<Row> rows;
    uint64_t total = 0;
    std::vector<VkCallCounters*> blocks;
    {
        std::lock_guard lock(g_vk_counters_mtx);
        blocks = g_vk_counters;
    }
    for (size_t i = 0; i < kVcCount; ++i) {
        uint64_t n = 0, ns = 0, red = 0, mx = 0;
        for (VkCallCounters* c : blocks) {
            n += c->n[i].load(std::memory_order_relaxed);
            ns += c->ns[i].load(std::memory_order_relaxed);
            red += c->redundant[i].load(std::memory_order_relaxed);
            // The owner may store a new maximum between the read and the reset: that one sample is lost.
            mx = std::max(mx, c->max_ns[i].exchange(0, std::memory_order_relaxed));
        }
        Row r{i, n - s_prev_n[i], ns - s_prev_ns[i], red - s_prev_red[i], mx};
        s_prev_n[i] = n;
        s_prev_ns[i] = ns;
        s_prev_red[i] = red;
        total += r.n;
        if (r.n) rows.push_back(r);
    }
    const double f = static_cast<double>(std::max<uint64_t>(1, frames));
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.n > b.n; });
    std::string line;
    char buf[160];
    for (const Row& r : rows) {
        if (r.red) {
            std::snprintf(buf, sizeof(buf), " %s=%.1f(redundant %.0f%%)", kVkCallNames[r.i] + 2,
                          static_cast<double>(r.n) / f, 100.0 * static_cast<double>(r.red) / static_cast<double>(r.n));
        } else {
            std::snprintf(buf, sizeof(buf), " %s=%.1f", kVkCallNames[r.i] + 2, static_cast<double>(r.n) / f);
        }
        line += buf;
    }
    CYP_LOGI(kTag, "Vulkan calls %.1fs per frame (%.0f total):%s", secs, static_cast<double>(total) / f, line.c_str());
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return a.ns > b.ns; });
    line.clear();
    for (size_t k = 0; k < rows.size() && k < 12 && rows[k].ns; ++k) {
        const Row& r = rows[k];
        std::snprintf(buf, sizeof(buf), " %s=%.2f ms/frame (%.1f/frame, avg %.0f us, max %.1f ms)",
                      kVkCallNames[r.i] + 2, static_cast<double>(r.ns) * 1e-6 / f, static_cast<double>(r.n) / f,
                      static_cast<double>(r.ns) * 1e-3 / static_cast<double>(r.n), static_cast<double>(r.max_ns) * 1e-6);
        line += buf;
    }
    if (!line.empty()) CYP_LOGI(kTag, "Vulkan CPU time in driver %.1fs:%s", secs, line.c_str());
}

// Per-thread CPU use of the process over the window (/proc/self/task/*/stat utime+stime), the busiest threads with
// their names, and the global recording lock (g_vk_cmd_mtx): who holds it, who waits on it.
void log_cpu_threads_window(double secs, uint64_t frames) {
    struct ThreadCpu {
        uint64_t ticks = 0;
        std::string name;
    };
    static std::unordered_map<int, uint64_t> s_prev;
    static const long hz = sysconf(_SC_CLK_TCK) > 0 ? sysconf(_SC_CLK_TCK) : 100;
    std::vector<std::pair<int, ThreadCpu>> cur;
    std::unordered_map<int, uint64_t> next;
    std::error_code ec;
    for (const auto& de : std::filesystem::directory_iterator("/proc/self/task", ec)) {
        const std::string tid_s = de.path().filename().string();
        const int tid = std::atoi(tid_s.c_str());
        if (tid <= 0) continue;
        FILE* fp = std::fopen((de.path() / "stat").c_str(), "r");
        if (!fp) continue;
        char sb[1024];
        const size_t n = std::fread(sb, 1, sizeof(sb) - 1, fp);
        std::fclose(fp);
        sb[n] = 0;
        const char* lp = std::strchr(sb, '(');
        const char* rp = std::strrchr(sb, ')');
        if (!lp || !rp || rp < lp) continue;
        ThreadCpu tc;
        tc.name.assign(lp + 1, rp);
        // Fields after ")": state(3) ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime(14) stime(15)
        unsigned long long ut = 0, st = 0;
        if (std::sscanf(rp + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &ut, &st) != 2) continue;
        const uint64_t t = ut + st;
        next[tid] = t;
        auto it = s_prev.find(tid);
        tc.ticks = it != s_prev.end() ? t - std::min(t, it->second) : t;
        cur.emplace_back(tid, std::move(tc));
    }
    s_prev.swap(next);
    uint64_t total = 0;
    for (const auto& c : cur) total += c.second.ticks;
    std::sort(cur.begin(), cur.end(), [](const auto& a, const auto& b) { return a.second.ticks > b.second.ticks; });
    const double tick_pct = 100.0 / (static_cast<double>(hz) * secs);  // % of one core per tick
    std::string line;
    char buf[128];
    for (size_t i = 0; i < cur.size() && i < 10; ++i) {
        if (!cur[i].second.ticks) break;
        std::snprintf(buf, sizeof(buf), " %s(%d)=%.0f%%", cur[i].second.name.c_str(), cur[i].first,
                      static_cast<double>(cur[i].second.ticks) * tick_pct);
        line += buf;
    }
    CYP_LOGI(kTag, "CPU threads %.1fs: process %.2f cores over %zu threads | busiest (%% of one core):%s", secs,
             static_cast<double>(total) * tick_pct / 100.0, cur.size(), line.c_str());

    // g_vk_cmd_mtx: exclusive mode -- share of wall time held (1.00 = a single-threaded bottleneck) and waits; shared
    // (recording) mode -- acquisitions, recording time summed over threads, and waits (behind an exclusive holder).
    static uint64_t s_acq = 0, s_cont = 0, s_wait = 0, s_hold = 0;
    static uint64_t s_sacq = 0, s_scont = 0, s_swait = 0, s_shold = 0;
    const uint64_t acq = g_vk_cmd_mtx.acq_.load(std::memory_order_relaxed);
    const uint64_t cont = g_vk_cmd_mtx.contended_.load(std::memory_order_relaxed);
    const uint64_t wait = g_vk_cmd_mtx.wait_ns_.load(std::memory_order_relaxed);
    const uint64_t hold = g_vk_cmd_mtx.hold_ns_.load(std::memory_order_relaxed);
    const uint64_t sacq = g_vk_cmd_mtx.sh_acq_.load(std::memory_order_relaxed);
    const uint64_t scont = g_vk_cmd_mtx.sh_contended_.load(std::memory_order_relaxed);
    const uint64_t swait = g_vk_cmd_mtx.sh_wait_ns_.load(std::memory_order_relaxed);
    const uint64_t shold = g_vk_cmd_mtx.sh_hold_ns_.load(std::memory_order_relaxed);
    const double wall_ns = secs * 1e9;
    const double f = static_cast<double>(std::max<uint64_t>(1, frames));
    std::unordered_map<int, std::string> names;
    for (const auto& c : cur) names[c.first] = c.second.name;
    struct LRow {
        int tid;
        uint64_t acq, cont, wait, hold;
    };
    static std::array<LRow, kLockThreadSlots> s_lprev{};
    std::vector<LRow> lrows;
    const int nslots = std::min(g_lock_thread_next.load(std::memory_order_relaxed), kLockThreadSlots);
    for (int i = 0; i < nslots; ++i) {
        const auto& ts = g_lock_thread_stats[static_cast<size_t>(i)];
        LRow r{ts.tid.load(std::memory_order_relaxed), ts.acq.load(std::memory_order_relaxed),
               ts.contended.load(std::memory_order_relaxed), ts.wait_ns.load(std::memory_order_relaxed),
               ts.hold_ns.load(std::memory_order_relaxed)};
        LRow d{r.tid, r.acq - s_lprev[i].acq, r.cont - s_lprev[i].cont, r.wait - s_lprev[i].wait,
               r.hold - s_lprev[i].hold};
        s_lprev[i] = r;
        if (d.acq) lrows.push_back(d);
    }
    std::sort(lrows.begin(), lrows.end(), [](const LRow& a, const LRow& b) { return a.hold + a.wait > b.hold + b.wait; });
    line.clear();
    for (size_t i = 0; i < lrows.size() && i < 8; ++i) {
        const LRow& r = lrows[i];
        auto it = names.find(r.tid);
        std::snprintf(buf, sizeof(buf), " %s(%d): held %.1f ms/frame, waited %.1f ms/frame (%llu waits)",
                      it != names.end() ? it->second.c_str() : "?", r.tid, static_cast<double>(r.hold) * 1e-6 / f,
                      static_cast<double>(r.wait) * 1e-6 / f, static_cast<unsigned long long>(r.cont));
        line += buf;
    }
    CYP_LOGI(kTag, "Recording lock %.1fs: exclusive %.0f locks/frame, held %.0f%% of wall time (%.1f ms/frame), "
             "contended %llu x (waited %.1f ms/frame total); recording (shared) %.0f locks/frame, %.1f ms/frame "
             "recorded over all threads, waited %llu x (%.1f ms/frame total); %llu command pools created | per thread "
             "(both modes):%s",
             secs, static_cast<double>(acq - s_acq) / f, 100.0 * static_cast<double>(hold - s_hold) / wall_ns,
             static_cast<double>(hold - s_hold) * 1e-6 / f, static_cast<unsigned long long>(cont - s_cont),
             static_cast<double>(wait - s_wait) * 1e-6 / f, static_cast<double>(sacq - s_sacq) / f,
             static_cast<double>(shold - s_shold) * 1e-6 / f, static_cast<unsigned long long>(scont - s_scont),
             static_cast<double>(swait - s_swait) * 1e-6 / f,
             static_cast<unsigned long long>(g_stat_cmd_pools_created.load(std::memory_order_relaxed)), line.c_str());
    s_acq = acq;
    s_cont = cont;
    s_wait = wait;
    s_hold = hold;
    s_sacq = sacq;
    s_scont = scont;
    s_swait = swait;
    s_shold = shold;

    // Frames-in-flight waits of the game (dispatch_semaphore_wait that blocked) and render pass shape.
    static uint64_t s_sw = 0, s_sns = 0;
    uint64_t sw = 0, sns = 0;
    darwin_dispatch_semaphore_stats(&sw, &sns);
    static uint64_t s_rp[7]{};
    const uint64_t rp[7] = {g_stat_rp_begun.load(std::memory_order_relaxed), g_stat_rp_atts.load(std::memory_order_relaxed),
                            g_stat_rp_att_load.load(std::memory_order_relaxed),
                            g_stat_rp_att_clear.load(std::memory_order_relaxed),
                            g_stat_rp_att_store.load(std::memory_order_relaxed),
                            g_stat_rp_b2b_same.load(std::memory_order_relaxed),
                            g_stat_rp_b2b_mergeable.load(std::memory_order_relaxed)};
    double d[7];
    for (int i = 0; i < 7; ++i) {
        d[i] = static_cast<double>(rp[i] - s_rp[i]) / f;
        s_rp[i] = rp[i];
    }
    CYP_LOGI(kTag, "Waits/passes %.1fs: dispatch_semaphore blocked %llu x %.1f ms/frame | render passes/frame %.1f: "
             "attachments %.1f (load %.1f, clear %.1f, store %.1f), back-to-back on the same attachments %.1f "
             "(mergeable, no clear: %.1f)",
             secs, static_cast<unsigned long long>(sw - s_sw), static_cast<double>(sns - s_sns) * 1e-6 / f, d[0], d[1],
             d[2], d[3], d[4], d[5], d[6]);
    s_sw = sw;
    s_sns = sns;

    // Runtime pipeline barriers by reason (the "Vulkan calls" line counts all CmdPipelineBarrier calls).
    static std::array<uint64_t, kBarSiteCount> s_bar{};
    static uint64_t s_skip = 0;
    double bar_total = 0.0;
    line.clear();
    for (size_t i = 0; i < kBarSiteCount; ++i) {
        const uint64_t v = g_barrier_sites[i].load(std::memory_order_relaxed);
        const double per = static_cast<double>(v - s_bar[i]) / f;
        s_bar[i] = v;
        bar_total += per;
        std::snprintf(buf, sizeof(buf), "%s %s=%.1f", i ? "," : "", kBarrierSiteNames[i], per);
        line += buf;
    }
    const uint64_t skip = g_xfer_barriers_skipped.load(std::memory_order_relaxed);
    // Not vkCmdPipelineBarrier calls, but the same thing to the driver: the two external subpass dependencies of every
    // game render pass (begin_render_pass deps[0] / deps[1]). Turnip applies them as a barrier at vkCmdBeginRenderPass
    // and at vkCmdEndRenderPass (tu_subpass_barrier), and with their access masks that is a clean + invalidate of
    // every cache and a wait for idle. Barriers with no command between them share one flush (tu_emit_cache_flush).
    CYP_LOGI(kTag, "Barriers %.1fs per frame: %.1f counted:%s | blit copies without a barrier (disjoint ranges) %.1f | "
             "plus render pass begin + end dependencies %.1f (not in the count)",
             secs, bar_total, line.c_str(), static_cast<double>(skip - s_skip) / f, 2.0 * d[0]);
    if (sync_test::g_sites.load(std::memory_order_relaxed) != 0 || sync_test::g_serial.load(std::memory_order_relaxed)) {
        static uint64_t s_full = 0;
        const uint64_t full = sync_test::g_full_barriers.load(std::memory_order_relaxed);
        CYP_LOGI(kTag, "SYNC TEST %.1fs per frame: %.1f extra full barriers%s", secs,
                 static_cast<double>(full - s_full) / f,
                 sync_test::g_serial.load(std::memory_order_relaxed) ? ", recording serialized" : "");
        s_full = full;
    }
    {
        static uint64_t s_clamp = 0;
        const uint64_t clamp = g_depth_clamp_states.load(std::memory_order_relaxed);
        CYP_LOGI(kTag, "Depth clamp %.1fs per frame: %.1f raster states ask for setDepthClipMode:Clamp (%s)", secs,
                 static_cast<double>(clamp - s_clamp) / f,
                 !g_dyn_ds.depth_clamp_enable ? "driver has no dynamic depth clamp: clipped"
                 : g_depth_clamp_allowed.load(std::memory_order_relaxed) ? "applied"
                                                                         : "ignored by cyport_no_depth_clamp: clipped");
        s_clamp = clamp;
    }
    {
        static uint64_t s_w = 0, s_we = 0, s_pw = 0, s_ps = 0;
        const uint64_t w = ev_order::g_waits.load(std::memory_order_relaxed);
        const uint64_t we = ev_order::g_waits_early.load(std::memory_order_relaxed);
        const uint64_t pw = ev_order::g_plain_waits.load(std::memory_order_relaxed);
        const uint64_t ps = ev_order::g_plain_signals.load(std::memory_order_relaxed);
        static uint64_t s_cl = 0;
        const uint64_t cl = ev_order::g_cpu_late.load(std::memory_order_relaxed);
        CYP_LOGI(kTag, "Event order %.1fs: %llu shared-event waits committed, %llu of them before their signal, %llu "
                 "set later by the CPU | plain MTLEvent (ignored): %llu waits, %llu signals", secs,
                 static_cast<unsigned long long>(w - s_w), static_cast<unsigned long long>(we - s_we),
                 static_cast<unsigned long long>(cl - s_cl), static_cast<unsigned long long>(pw - s_pw),
                 static_cast<unsigned long long>(ps - s_ps));
        s_cl = cl;
        s_w = w;
        s_we = we;
        s_pw = pw;
        s_ps = ps;
    }
    // Up to 0.1.127 every binding was its own call (see bind_vertex_buffers_locked).
    static uint64_t s_vbc = 0, s_vbb = 0;
    const uint64_t vbc = g_stat_vb_calls.load(std::memory_order_relaxed);
    const uint64_t vbb = g_stat_vb_bindings.load(std::memory_order_relaxed);
    CYP_LOGI(kTag, "Vertex buffers %.1fs per frame: %.1f bind calls carrying %.1f changed bindings", secs,
             static_cast<double>(vbc - s_vbc) / f, static_cast<double>(vbb - s_vbb) / f);
    s_vbc = vbc;
    s_vbb = vbb;
    s_skip = skip;
    // "image layout" by source, and how many uploads continued on the image of the previous upload of their command
    // buffer (their transition pairs could be shared).
    static uint64_t s_lay[kLaySiteCount]{}, s_up = 0, s_up_same = 0;
    double lay[kLaySiteCount];
    for (size_t i = 0; i < kLaySiteCount; ++i) {
        const uint64_t v = g_stat_layout_site[i].load(std::memory_order_relaxed);
        lay[i] = static_cast<double>(v - s_lay[i]) / f;
        s_lay[i] = v;
    }
    const uint64_t up = g_stat_uploads.load(std::memory_order_relaxed);
    const uint64_t up_same = g_stat_uploads_same_image.load(std::memory_order_relaxed);
    CYP_LOGI(kTag, "Image layout barriers %.1fs per frame: buffer->texture uploads %.1f, readbacks %.1f, texture copies "
             "%.1f, mipmap runs %.1f | uploads %.1f/frame, %.1f of them onto the previous upload's image",
             secs, lay[kLaySiteUpload], lay[kLaySiteReadback], lay[kLaySiteTexCopy], lay[kLaySiteMipmap],
             static_cast<double>(up - s_up) / f, static_cast<double>(up_same - s_up_same) / f);
    s_up = up;
    s_up_same = up_same;
    // Texture -> texture copies over the period (counts, not per frame: the rare kinds are the interesting ones).
    static uint64_t s_tc[kTcCount]{};
    unsigned long long tc[kTcCount];
    for (size_t i = 0; i < kTcCount; ++i) {
        const uint64_t v = g_stat_tex_copy[i].load(std::memory_order_relaxed);
        tc[i] = static_cast<unsigned long long>(v - s_tc[i]);
        s_tc[i] = v;
    }
    CYP_LOGI(kTag, "Texture copies %.1fs: region %llu, surfaces %llu, whole %llu (%llu pairing level n with level n+k) | "
             "levels %llu | with views %llu | size mismatch %llu, blits %llu, skipped %llu | uploads into views %llu",
             secs, tc[kTcRegion], tc[kTcSurfaces], tc[kTcWhole], tc[kTcShifted], tc[kTcLevels], tc[kTcViews],
             tc[kTcSizeMismatch], tc[kTcBlit], tc[kTcSkipped], tc[kTcUploadViews]);

    // Copies of a StageArgs table written to the args ring: one per stage of a draw, or per dispatch, whose table
    // slots changed since the last one (stage_args_slot_in_table). Compare with draws/frame of "Frame pacing".
    static uint64_t s_sa = 0, s_disp = 0;
    const uint64_t sa = g_stat_stage_args_uploads.load(std::memory_order_relaxed);
    const uint64_t disp = g_total_dispatch_count.load(std::memory_order_relaxed);
    const double sa_pf = static_cast<double>(sa - s_sa) / f;
    CYP_LOGI(kTag, "StageArgs tables %.1fs per frame: %.1f uploaded (%.0f KiB of the args ring) | dispatches %.1f",
             secs, sa_pf, sa_pf * static_cast<double>((sizeof(StageArgs) + 63) & ~size_t{63}) / 1024.0,
             static_cast<double>(disp - s_disp) / f);
    s_sa = sa;
    s_disp = disp;
}

// M9 (docs/optimization-audit-5.md): which frames the device memory allocations of the game's resources delay. The
// presenting thread (under s_present_stats_mtx) records every present with the run's vkAllocateMemory + vkFreeMemory
// time so far; the "Memory allocations" line then gives the long frames of the window with the allocation time inside
// them, and the slowest calls with the frame each one ended in.
namespace alloc_log {
constexpr size_t kRing = 2048;  // ~1 min of frames at 30 fps
struct Present {
    uint64_t frame = 0;
    int64_t ns = 0;          // CLOCK_MONOTONIC (VkContext::now_ns)
    uint64_t alloc_ns = 0;   // VkContext::alloc_busy_ns() at that present
};
Present g_ring[kRing];
uint64_t g_last_frame = 0;
// Long frames of the window: present-to-present >= 50 ms.
constexpr int64_t kLongNs = 50'000'000;
uint64_t g_long = 0, g_long_100 = 0, g_long_with_alloc = 0;  // ... with >= 2 ms of allocation time inside
int64_t g_longest_ns = 0;
uint64_t g_longest_alloc_ns = 0;
std::string g_long_list;  // "120 ms (alloc 45.1)" for the first ones of the window

void on_present(uint64_t frame, int64_t now) {
    if (!g_vk) return;
    const uint64_t busy = g_vk->alloc_busy_ns();
    const Present& prev = g_ring[(frame - 1) % kRing];
    if (frame > 1 && prev.frame == frame - 1) {
        const int64_t iv = now - prev.ns;
        const uint64_t a = busy - prev.alloc_ns;
        if (iv >= kLongNs) {
            ++g_long;
            if (iv >= 2 * kLongNs) ++g_long_100;
            if (a >= 2'000'000) ++g_long_with_alloc;
            if (iv > g_longest_ns) {
                g_longest_ns = iv;
                g_longest_alloc_ns = a;
            }
            if (g_long_list.size() < 360) {
                char b[64];
                std::snprintf(b, sizeof(b), "%s%.0f ms (alloc %.1f)", g_long_list.empty() ? "" : ", ",
                              static_cast<double>(iv) * 1e-6, static_cast<double>(a) * 1e-6);
                g_long_list += b;
            }
        }
    }
    g_ring[frame % kRing] = Present{frame, now, busy};
    g_last_frame = frame;
}

// The frame a call that returned at `t` delayed: the first present after it (0 = not in the ring).
uint64_t frame_after(int64_t t, int64_t* interval_ns) {
    *interval_ns = 0;
    for (uint64_t f = g_last_frame, n = 0; f > 0 && n < kRing; --f, ++n) {
        const Present& p = g_ring[f % kRing];
        if (p.frame != f) return 0;
        if (p.ns < t) {
            const uint64_t next = f + 1;
            const Present& q = g_ring[next % kRing];
            if (q.frame != next) return 0;
            *interval_ns = q.ns - p.ns;
            return next;
        }
    }
    return 0;
}

void log_window(double secs, uint64_t frames) {
    if (!g_vk) return;
    vk::VkContext::AllocWindow w = g_vk->take_alloc_window();
    const double f = static_cast<double>(std::max<uint64_t>(1, frames));
    auto ms = [](uint64_t ns) { return static_cast<double>(ns) * 1e-6; };
    auto mib = [](uint64_t b) { return static_cast<double>(b) / (1024.0 * 1024.0); };
    static const char* kKind[vk::VkContext::kAllocKinds] = {"buffers", "images", "heap blocks"};
    std::string kinds;
    uint64_t total_n = 0;
    for (int k = 0; k < vk::VkContext::kAllocKinds; ++k) {
        total_n += w.n[k] + w.free_n[k];
        char b[200];
        std::snprintf(b, sizeof(b), "%s %s %llu x %.1f MiB in %.1f ms, freed %llu in %.1f ms", k ? " |" : "", kKind[k],
                      static_cast<unsigned long long>(w.n[k]), mib(w.bytes[k]), ms(w.ns[k]),
                      static_cast<unsigned long long>(w.free_n[k]), ms(w.free_ns[k]));
        kinds += b;
    }
    const std::string long_list = g_long_list;
    const uint64_t n_long = g_long, n_long_100 = g_long_100, n_long_alloc = g_long_with_alloc;
    const int64_t longest = g_longest_ns;
    const uint64_t longest_alloc = g_longest_alloc_ns;
    g_long = g_long_100 = g_long_with_alloc = 0;
    g_longest_ns = 0;
    g_longest_alloc_ns = 0;
    g_long_list.clear();
    if (total_n == 0 && n_long == 0) return;
    static const char* kTime[vk::VkContext::kAllocTimeBuckets] = {"<0.1", "<0.5", "<2", "<8", "<32", ">=32"};
    static const char* kSize[vk::VkContext::kAllocSizeBuckets] = {"<64K", "<1M", "<4M", "<16M", "<64M", ">=64M"};
    std::string th, sz;
    for (int i = 0; i < vk::VkContext::kAllocTimeBuckets; ++i) {
        char b[40];
        std::snprintf(b, sizeof(b), "%s%s:%llu", i ? " " : "", kTime[i], static_cast<unsigned long long>(w.time_hist[i]));
        th += b;
    }
    for (int i = 0; i < vk::VkContext::kAllocSizeBuckets; ++i) {
        char b[64];
        std::snprintf(b, sizeof(b), "%s%s:%llu/%.1fms", i ? " " : "", kSize[i],
                      static_cast<unsigned long long>(w.size_hist[i]), ms(w.size_ns[i]));
        sz += b;
    }
    CYP_LOGI(kTag,
             "Memory allocations %.1fs (M9): %s | per frame %.2f ms | longest alloc %.1f ms, free %.1f ms | time (ms) %s "
             "| size: count/time %s | frames >= 50 ms: %llu (>= 100 ms: %llu), %llu with >= 2 ms of allocation inside, "
             "longest %.0f ms (alloc %.1f ms inside)%s%s",
             secs, kinds.c_str(), ms(w.ns[0] + w.ns[1] + w.ns[2] + w.free_ns[0] + w.free_ns[1] + w.free_ns[2]) / f,
             ms(w.max_ns), ms(w.free_max_ns), th.c_str(), sz.c_str(), static_cast<unsigned long long>(n_long),
             static_cast<unsigned long long>(n_long_100), static_cast<unsigned long long>(n_long_alloc),
             ms(static_cast<uint64_t>(std::max<int64_t>(0, longest))), ms(longest_alloc),
             long_list.empty() ? "" : ": ", long_list.c_str());
    if (w.slow.empty()) return;
    std::sort(w.slow.begin(), w.slow.end(), [](const auto& a, const auto& b) { return a.us > b.us; });
    std::string line;
    const int64_t now = vk::VkContext::now_ns();
    for (const auto& s : w.slow) {
        int64_t iv = 0;
        const uint64_t fr = frame_after(s.end_ns, &iv);
        char b[200];
        std::snprintf(b, sizeof(b), "%s%.1f ms %s %s %.2f MiB type %u tid %d %.1fs ago, frame %llu (%.0f ms)",
                      line.empty() ? " " : "; ", static_cast<double>(s.us) * 1e-3, s.is_free ? "free" : "alloc",
                      kKind[s.kind < vk::VkContext::kAllocKinds ? s.kind : 2], mib(s.bytes),
                      static_cast<unsigned>(s.mem_type), s.tid, static_cast<double>(now - s.end_ns) * 1e-9,
                      static_cast<unsigned long long>(fr), static_cast<double>(iv) * 1e-6);
        line += b;
    }
    CYP_LOGI(kTag, "Memory allocations %.1fs (M9) calls >= 2 ms:%s", secs, line.c_str());
}
}  // namespace alloc_log

// Every ~10 s of presenting: where the frame time goes (called after a present, outside g_vk_cmd_mtx, serialised by
// present_after_commit).
void log_frame_pacing(uint64_t frames_now, uint64_t draws_now) {
    struct Snap {
        int64_t ns = 0;
        uint64_t frames = 0, draws = 0, busy = 0, cbs = 0, wc = 0, wc_ns = 0, h = 0, sh = 0, ph = 0, l = 0, sig = 0;
        uint64_t pipe_ns = 0, tr_ns = 0, pipes = 0;
    };
    static Snap prev;
    Snap cur;
    cur.ns = mono_now_ns();
    cur.frames = frames_now;
    cur.draws = draws_now;
    cur.busy = g_stat_gpu_busy_ns.load(std::memory_order_relaxed);
    cur.cbs = g_stat_cmdbufs_done.load(std::memory_order_relaxed);
    cur.wc = g_stat_wait_completed.load(std::memory_order_relaxed);
    cur.wc_ns = g_stat_wait_completed_ns.load(std::memory_order_relaxed);
    cur.h = g_stat_handlers.load(std::memory_order_relaxed);
    cur.sh = g_stat_sched_handlers.load(std::memory_order_relaxed);
    cur.ph = g_stat_presented_handlers.load(std::memory_order_relaxed);
    cur.l = g_stat_listeners.load(std::memory_order_relaxed);
    cur.sig = g_stat_signals.load(std::memory_order_relaxed);
    cur.pipe_ns = g_pipeline_compile_ns.load(std::memory_order_relaxed);
    cur.tr_ns = g_shader_translate_ns.load(std::memory_order_relaxed);
    cur.pipes = g_pipelines_created.load(std::memory_order_relaxed);
    if (prev.ns == 0) {
        prev = cur;
        return;
    }
    const int64_t dt = cur.ns - prev.ns;
    if (dt < 10000000000LL) return;
    const double secs = static_cast<double>(dt) * 1e-9;
    const uint64_t df = std::max<uint64_t>(1, cur.frames - prev.frames);
    auto ms = [](uint64_t ns) { return static_cast<double>(ns) * 1e-6; };
    CYP_LOGI(kTag,
             "Frame pacing %.1fs: frames=%llu (%.2f fps, %.0f ms/frame) draws/frame=%.1f | GPU busy %.0f%% (%.1f ms/frame, "
             "%llu cmdbufs, max submit->done %.1f ms) | CPU stalls: waitUntilCompleted %llu x %.1f ms, pipeline compile "
             "%.0f ms (%llu new), AIR->SPIR-V %.0f ms | handlers: completed=%llu scheduled=%llu presented=%llu "
             "listeners=%llu event signals=%llu",
             secs, static_cast<unsigned long long>(cur.frames - prev.frames), static_cast<double>(cur.frames - prev.frames) / secs,
             secs * 1000.0 / static_cast<double>(df), static_cast<double>(cur.draws - prev.draws) / static_cast<double>(df),
             100.0 * static_cast<double>(cur.busy - prev.busy) / static_cast<double>(dt), ms(cur.busy - prev.busy) / static_cast<double>(df),
             static_cast<unsigned long long>(cur.cbs - prev.cbs), ms(g_stat_max_latency_ns.exchange(0, std::memory_order_relaxed)),
             static_cast<unsigned long long>(cur.wc - prev.wc),
             (cur.wc > prev.wc) ? ms(cur.wc_ns - prev.wc_ns) / static_cast<double>(cur.wc - prev.wc) : 0.0,
             ms(cur.pipe_ns - prev.pipe_ns), static_cast<unsigned long long>(cur.pipes - prev.pipes), ms(cur.tr_ns - prev.tr_ns),
             static_cast<unsigned long long>(cur.h - prev.h), static_cast<unsigned long long>(cur.sh - prev.sh),
             static_cast<unsigned long long>(cur.ph - prev.ph), static_cast<unsigned long long>(cur.l - prev.l),
             static_cast<unsigned long long>(cur.sig - prev.sig));
    log_device_thermal_state();
    log_cpu_threads_window(secs, df);
    stage0::log_window(secs, df);
    heapmem::log_stats(secs);
    texmem::log_stats(secs);
    alloc_log::log_window(secs, df);
    log_vk_call_window(secs, df);
    {
        static uint64_t s_prev_t = 0, s_prev_s = 0;
        const uint64_t t = g_stat_mtlfx_temporal.load(std::memory_order_relaxed);
        const uint64_t s = g_stat_mtlfx_spatial.load(std::memory_order_relaxed);
        const uint64_t fi = g_stat_mtlfx_interp.load(std::memory_order_relaxed);
        const uint64_t fic = g_stat_mtlfx_interp_copied.load(std::memory_order_relaxed);
        const uint64_t fin = g_stat_mtlfx_interp_created.load(std::memory_order_relaxed);
        const uint64_t fiw = g_stat_mtlfx_interp_warped.load(std::memory_order_relaxed);
        static uint64_t s_prev_fi = 0, s_prev_fic = 0, s_prev_fin = 0, s_prev_fiw = 0;
        CYP_LOGI(kTag, "Upscaler %.1fs: MetalFX temporal encodes=%llu spatial encodes=%llu (0 = MetalFX not used: FSR or none) "
                 "| frame interpolation encodes=%llu (reprojected %llu, copied %llu), interpolators created %llu",
                 secs, static_cast<unsigned long long>(t - s_prev_t), static_cast<unsigned long long>(s - s_prev_s),
                 static_cast<unsigned long long>(fi - s_prev_fi), static_cast<unsigned long long>(fiw - s_prev_fiw),
                 static_cast<unsigned long long>(fic - s_prev_fic), static_cast<unsigned long long>(fin - s_prev_fin));
        if (fi != s_prev_fi) {
            // 0.1.201: what made the game's generated frames, and the depth / motion copies they were made from.
            static uint64_t s_prev_l[18] = {};
            const uint64_t l[18] = {game_fg::g_late_exact.load(std::memory_order_relaxed),
                                    game_fg::g_late_gpu.load(std::memory_order_relaxed),
                                    game_fg::g_late_deadline.load(std::memory_order_relaxed),
                                    game_fg::g_late_lost.load(std::memory_order_relaxed),
                                    game_fg::g_late_noslot.load(std::memory_order_relaxed),
                                    game_fg::g_late_stall_ns.load(std::memory_order_relaxed),
                                    game_fg::g_late_stalls.load(std::memory_order_relaxed),
                                    game_fg::g_mv_agree.load(std::memory_order_relaxed),
                                    game_fg::g_mv_flipped.load(std::memory_order_relaxed),
                                    game_fg::g_mv_samples.load(std::memory_order_relaxed),
                                    game_fg::g_pair_alt_agree.load(std::memory_order_relaxed),
                                    game_fg::g_pair_alt_samples.load(std::memory_order_relaxed),
                                    game_fg::g_pair_switches.load(std::memory_order_relaxed),
                                    game_fg::g_prev_own.load(std::memory_order_relaxed),
                                    game_fg::g_prev_game.load(std::memory_order_relaxed),
                                    game_fg::g_pair_only_cur.load(std::memory_order_relaxed),
                                    game_fg::g_pair_only_alt.load(std::memory_order_relaxed), 0};
            uint64_t dl[18];
            for (int i = 0; i < 18; ++i) dl[i] = l[i] - s_prev_l[i];
            for (int i = 0; i < 18; ++i) s_prev_l[i] = l[i];
            if (dl[0] + dl[1] + dl[2] + dl[3] + dl[4] > 0) {
                CYP_LOGI(kTag, "Game frame generation %.1fs, extrapolated frames seen from: the next frame's camera %llu, "
                         "the predicted one %llu (the GPU got there first, waited avg %.2f ms), deadline %llu, no next "
                         "frame %llu, no free slot %llu",
                         secs, static_cast<unsigned long long>(dl[0]), static_cast<unsigned long long>(dl[1]),
                         dl[6] ? static_cast<double>(dl[5]) / 1e6 / static_cast<double>(dl[6]) : 0.0,
                         static_cast<unsigned long long>(dl[2]), static_cast<unsigned long long>(dl[3]),
                         static_cast<unsigned long long>(dl[4]));
            }
            if (dl[9] + dl[11] + dl[13] + dl[14] > 0) {
                // 0.1.205: is the snapshot the interpolator's own frame, and where its previous colour came from.
                CYP_LOGI(kTag, "Game frame generation %.1fs checks | game motion vectors vs the camera's motion (sampled "
                         "still pixels): the paired snapshot agrees %llu of %llu (opposite sign %llu), the other "
                         "pairing's %llu of %llu; where only one fits: the paired %llu, the other %llu; pairing: "
                         "interpolator encode n <-> scaler encode n+%d (switched %llu times) | previous colour: our copy "
                         "%llu, the game's texture %llu",
                         secs, static_cast<unsigned long long>(dl[7]), static_cast<unsigned long long>(dl[9]),
                         static_cast<unsigned long long>(dl[8]), static_cast<unsigned long long>(dl[10]),
                         static_cast<unsigned long long>(dl[11]), static_cast<unsigned long long>(dl[15]),
                         static_cast<unsigned long long>(dl[16]), game_fg::g_pair_offset.load(std::memory_order_relaxed),
                         static_cast<unsigned long long>(dl[12]), static_cast<unsigned long long>(dl[13]),
                         static_cast<unsigned long long>(dl[14]));
            }
            static uint64_t s_prev_g[12] = {};
            const uint64_t g[12] = {game_fg::g_made[0].load(std::memory_order_relaxed),
                                    game_fg::g_made[1].load(std::memory_order_relaxed),
                                    game_fg::g_made[2].load(std::memory_order_relaxed),
                                    game_fg::g_made[3].load(std::memory_order_relaxed),
                                    game_fg::g_snap_taken.load(std::memory_order_relaxed),
                                    game_fg::g_snap_taken_mv.load(std::memory_order_relaxed),
                                    game_fg::g_snap_hit.load(std::memory_order_relaxed),
                                    game_fg::g_snap_miss.load(std::memory_order_relaxed),
                                    game_fg::g_snap_failed.load(std::memory_order_relaxed),
                                    game_fg::g_look_cuts.load(std::memory_order_relaxed),
                                    game_fg::g_lsfg_fallbacks.load(std::memory_order_relaxed), 0};
            uint64_t dg[12];
            for (int i = 0; i < 12; ++i) dg[i] = g[i] - s_prev_g[i];
            CYP_LOGI(kTag, "Game frame generation %.1fs: generator setting %u, %s | made by camera %llu, motion vectors "
                     "%llu, LSFG %llu (LSFG fell back %llu), copies %llu | depth/motion copies taken %llu (with motion "
                     "%llu), of the frame itself %llu, not found (newest used) %llu, failed %llu | turns cut at look "
                     "release %llu",
                     secs, game_fg::g_engine.load(std::memory_order_relaxed),
                     game_fg::g_user_extrapolate.load(std::memory_order_relaxed) ? "extrapolation" : "interpolation",
                     static_cast<unsigned long long>(dg[1]), static_cast<unsigned long long>(dg[2]),
                     static_cast<unsigned long long>(dg[3]), static_cast<unsigned long long>(dg[10]),
                     static_cast<unsigned long long>(dg[0]), static_cast<unsigned long long>(dg[4]),
                     static_cast<unsigned long long>(dg[5]), static_cast<unsigned long long>(dg[6]),
                     static_cast<unsigned long long>(dg[7]), static_cast<unsigned long long>(dg[8]),
                     static_cast<unsigned long long>(dg[9]));
            for (int i = 0; i < 12; ++i) s_prev_g[i] = g[i];
        }
        s_prev_t = t;
        s_prev_s = s;
        s_prev_fi = fi;
        s_prev_fic = fic;
        s_prev_fin = fin;
        s_prev_fiw = fiw;
    }
    {
        // Two drawables per rendered frame = the game's own frame generation is presenting generated frames.
        static uint64_t s_prev[6] = {};
        const uint64_t now[6] = {g_stat_next_drawable.load(std::memory_order_relaxed),
                                 g_stat_next_drawable_failed.load(std::memory_order_relaxed),
                                 g_stat_present_plain.load(std::memory_order_relaxed),
                                 g_stat_present_min_duration.load(std::memory_order_relaxed),
                                 g_stat_present_at_time.load(std::memory_order_relaxed),
                                 g_stat_present_replaced.load(std::memory_order_relaxed)};
        CYP_LOGI(kTag, "Drawables %.1fs: nextDrawable %llu (%llu failed) | presentDrawable: %llu, "
                 "afterMinimumDuration: %llu (longest %.1f ms), atTime: %llu | replaced on the same command buffer %llu "
                 "| shown %llu",
                 secs, static_cast<unsigned long long>(now[0] - s_prev[0]), static_cast<unsigned long long>(now[1] - s_prev[1]),
                 static_cast<unsigned long long>(now[2] - s_prev[2]), static_cast<unsigned long long>(now[3] - s_prev[3]),
                 static_cast<double>(g_stat_present_duration_max_us.exchange(0, std::memory_order_relaxed)) * 1e-3,
                 static_cast<unsigned long long>(now[4] - s_prev[4]), static_cast<unsigned long long>(now[5] - s_prev[5]),
                 static_cast<unsigned long long>(cur.frames - prev.frames));
        for (int i = 0; i < 6; ++i) s_prev[i] = now[i];
    }
    {
        // objc_msgSend method cache: slow lookups are cache misses (first call of a class + selector, or after a
        // method registration invalidated the cache).
        static uint64_t s_prev_slow = 0;
        const objc::ImpCacheStats st = objc::imp_cache_stats();
        CYP_LOGI(kTag, "ObjC msgSend cache %.1fs: %llu misses (%.1f/frame), %llu entries / %llu slots, %llu invalidations",
                 secs, static_cast<unsigned long long>(st.slow_lookups - s_prev_slow),
                 static_cast<double>(st.slow_lookups - s_prev_slow) / static_cast<double>(df),
                 static_cast<unsigned long long>(st.entries), static_cast<unsigned long long>(st.capacity),
                 static_cast<unsigned long long>(st.invalidations));
        s_prev_slow = st.slow_lookups;
    }
    log_gpu_timing_window(secs, df);
    // Memory / object churn since the last line (live = created - freed over the whole run).
    {
        size_t pending = 0, free_ids = 0, images_live = 0;
        {
            std::lock_guard lock(g_release_mtx);
            pending = g_releases.size();
            free_ids = g_free_tex_ids.size();
            images_live = g_image_owners.size();
        }
        const uint64_t nb = g_stat_new_buffers.load(std::memory_order_relaxed);
        const uint64_t nbb = g_stat_new_buffer_bytes.load(std::memory_order_relaxed);
        const uint64_t fb = g_stat_freed_buffers.load(std::memory_order_relaxed);
        const uint64_t fbb = g_stat_freed_buffer_bytes.load(std::memory_order_relaxed);
        CYP_LOGI(kTag,
                 "Resources: MTLBuffers live=%llu (%.1f MiB; created %llu, freed %llu) | images live=%llu (freed %llu) | "
                 "texture ids next=0x%llx free=%zu recycled=%llu | releases pending=%zu | init batches=%llu (%llu ops) | "
                 "staging new=%llu reused=%llu | render passes created=%llu, framebuffers created=%llu, cache hits=%llu | "
                 "samplers unique=%llu reused=%llu",
                 static_cast<unsigned long long>(nb - fb), static_cast<double>(nbb - fbb) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(nb), static_cast<unsigned long long>(fb),
                 static_cast<unsigned long long>(images_live),
                 static_cast<unsigned long long>(g_stat_freed_images.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_next_tex_id.load(std::memory_order_relaxed)), free_ids,
                 static_cast<unsigned long long>(g_stat_recycled_slots.load(std::memory_order_relaxed)), pending,
                 static_cast<unsigned long long>(g_stat_init_batches.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_init_ops.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_staging_new.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_staging_reuse.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_rp_created.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_fb_created.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_rp_cache_hits.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_samplers_unique.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_samplers_reused.load(std::memory_order_relaxed)));
        // Run totals of newBuffer* by storage / CPU cache mode: which buffers the CPU could read through a cached
        // mapping (Shared + DefaultCache) and how much is Private (never CPU-accessed by the game).
        auto opt = [](uint32_t s, uint32_t c, char* out, size_t n) {
            std::snprintf(out, n, "%llu (%.0f MiB)",
                          static_cast<unsigned long long>(g_stat_buf_opt_n[s][c].load(std::memory_order_relaxed)),
                          static_cast<double>(g_stat_buf_opt_bytes[s][c].load(std::memory_order_relaxed)) /
                              (1024.0 * 1024.0));
        };
        char sd[48], sw[48], md[48], pd[48], pw[48];
        opt(0, 0, sd, sizeof(sd));
        opt(0, 1, sw, sizeof(sw));
        opt(1, 0, md, sizeof(md));
        opt(2, 0, pd, sizeof(pd));
        opt(2, 1, pw, sizeof(pw));
        CYP_LOGI(kTag, "MTLBuffer options (run): Shared default-cache %s, Shared write-combined %s, Managed %s, "
                 "Private %s (+%s write-combined), Private zeroed on the GPU %llu", sd, sw, md, pd, pw,
                 static_cast<unsigned long long>(g_stat_buf_gpu_zeroed.load(std::memory_order_relaxed)));
    }
    // Host objects by class and autorelease pool activity (audit 3, A1): a class whose live count grows by its
    // creation rate is leaking.
    objc::log_object_stats(secs, df);
    {
        // Process memory from /proc/self/status (kB) next to what the runtime dropped or avoided: shader sources
        // released after module creation (A2) and the TLV thunk's slow-path entries (A3; the fast path is uncounted).
        long rss = -1, anon = -1, file = -1, swap = -1;
        if (FILE* f = std::fopen("/proc/self/status", "re")) {
            char line[160];
            while (std::fgets(line, sizeof(line), f)) {
                long v = 0;
                if (std::sscanf(line, "VmRSS: %ld", &v) == 1) rss = v;
                else if (std::sscanf(line, "RssAnon: %ld", &v) == 1) anon = v;
                else if (std::sscanf(line, "RssFile: %ld", &v) == 1) file = v;
                else if (std::sscanf(line, "VmSwap: %ld", &v) == 1) swap = v;
            }
            std::fclose(f);
        }
        // What the system has left and what the runtime holds on the GPU (not all of it is in RSS): the vendor's
        // memory manager kills by the sum.
        long mem_avail = -1;
        if (FILE* f = std::fopen("/proc/meminfo", "re")) {
            char line[160];
            while (std::fgets(line, sizeof(line), f)) {
                long v = 0;
                if (std::sscanf(line, "MemAvailable: %ld", &v) == 1) {
                    mem_avail = v;
                    break;
                }
            }
            std::fclose(f);
        }
        if (g_vk) {
            const vk::VkContext::MemoryStats ms = g_vk->memory_stats();
            size_t args_chunks = 0;
            {
                std::lock_guard block(g_bindless_mtx);
                args_chunks = g_args_chunks.empty() ? 1 : g_args_chunks.size();
            }
            CYP_LOGI(kTag, "GPU memory: buffers %llu MiB (%llu MiB of them mapped; args ring %zu MiB) + images %llu MiB + "
                     "MTLHeap + texture pool blocks %llu MiB (%llu MiB mapped) = %llu MiB allocated by the runtime | system "
                     "MemAvailable %ld MiB",
                     static_cast<unsigned long long>(ms.buffers >> 20),
                     static_cast<unsigned long long>(ms.buffers_mapped >> 20),
                     args_chunks * static_cast<size_t>(kArgsRingBytes >> 20),
                     static_cast<unsigned long long>(ms.images >> 20),
                     static_cast<unsigned long long>(ms.heaps >> 20),
                     static_cast<unsigned long long>(ms.heaps_mapped >> 20),
                     static_cast<unsigned long long>((ms.buffers + ms.images + ms.heaps) >> 20), mem_avail / 1024);
        }
        static uint64_t s_prev_tlv = 0;
        static uint64_t s_prev_big_n = 0, s_prev_big_bytes = 0;
        const loader::TlvStats tlv = loader::tlv_stats();
        uint64_t big_n = 0, big_bytes = 0;
        darwin_large_malloc_stats(&big_n, &big_bytes);
        CYP_LOGI(kTag, "Process memory: RSS %ld MiB (anonymous %ld, file %ld), swapped %ld MiB | shader sources "
                 "dropped: %llu SPIR-V + %llu AIR = %.1f MiB | TLV slow path %.1f/frame (%llu blocks) | zero-filled "
                 "large malloc %.2f/frame (%.2f MiB/frame; %llu in the run)",
                 rss / 1024, anon / 1024, file / 1024, swap / 1024,
                 static_cast<unsigned long long>(g_stat_fn_spv_dropped.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(g_stat_fn_air_dropped.load(std::memory_order_relaxed)),
                 static_cast<double>(g_stat_fn_src_bytes_dropped.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                 static_cast<double>(tlv.slow_calls - s_prev_tlv) / static_cast<double>(df),
                 static_cast<unsigned long long>(tlv.blocks),
                 static_cast<double>(big_n - s_prev_big_n) / static_cast<double>(df),
                 static_cast<double>(big_bytes - s_prev_big_bytes) / (1024.0 * 1024.0) / static_cast<double>(df),
                 static_cast<unsigned long long>(big_n));
        // Who holds that memory, once a minute and off this thread (the present path): reading /proc/self/smaps
        // takes tens of milliseconds here.
        static uint32_t s_owner_tick = 0;
        if (s_owner_tick++ % 6 == 0) std::thread(darwin_log_memory_owners).detach();
        s_prev_tlv = tlv.slow_calls;
        s_prev_big_n = big_n;
        s_prev_big_bytes = big_bytes;
        // Mach semaphores (the lookup is lock-free since 0.1.96) and the QoS classes the game set (B4).
        static uint64_t s_prev_ts[6]{};
        uint64_t ts[6]{};
        darwin_thread_stats(ts);
        CYP_LOGI(kTag, "Darwin threads %.1fs: Mach semaphore_signal %.1f/frame, semaphore_wait %.1f/frame (%llu "
                 "created) | QoS requests %llu (run): %llu mapped to nice, %llu refused",
                 secs, static_cast<double>(ts[0] - s_prev_ts[0]) / static_cast<double>(df),
                 static_cast<double>(ts[1] - s_prev_ts[1]) / static_cast<double>(df),
                 static_cast<unsigned long long>(ts[2]), static_cast<unsigned long long>(ts[3]),
                 static_cast<unsigned long long>(ts[4]), static_cast<unsigned long long>(ts[5]));
        std::memcpy(s_prev_ts, ts, sizeof(ts));
        // Commits that found the queue mutex taken (by another submit or by the present) while holding the recording
        // lock exclusively: every recording thread waits behind such a commit (B1).
        static uint64_t s_prev_qn = 0, s_prev_qns = 0;
        const uint64_t qn = g_stat_qlock_waits.load(std::memory_order_relaxed);
        const uint64_t qns = g_stat_qlock_wait_ns.load(std::memory_order_relaxed);
        CYP_LOGI(kTag, "Queue lock %.1fs: commits waited for it %llu x, %.2f ms/frame in total, longest %.1f ms",
                 secs, static_cast<unsigned long long>(qn - s_prev_qn),
                 static_cast<double>(qns - s_prev_qns) * 1e-6 / static_cast<double>(df),
                 static_cast<double>(g_stat_qlock_wait_max_ns.exchange(0, std::memory_order_relaxed)) * 1e-6);
        s_prev_qn = qn;
        s_prev_qns = qns;
    }
    prev = cur;
}

uint64_t cb_status(CypMTLCommandBuffer* cb, objc::SEL) { return cb ? cb->status.load(std::memory_order_acquire) : 0; }
double cb_gpu_start_time(CypMTLCommandBuffer* cb, objc::SEL) {
    return (cb && cb->submit_ns) ? static_cast<double>(cb->submit_ns) * 1e-9 : 0.0;
}
double cb_gpu_end_time(CypMTLCommandBuffer* cb, objc::SEL) {
    const int64_t t = cb ? cb->complete_ns.load(std::memory_order_acquire) : 0;
    return t ? static_cast<double>(t) * 1e-9 : 0.0;
}

// A parallel sub-encoder's secondary command buffer and the pool it was allocated from (its own).
struct SecondaryCmd {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
};
struct CmdOwnedHandles {
    std::vector<VkRenderPass> rps;
    std::vector<VkFramebuffer> fbs;
    VkCommandPool pool = VK_NULL_HANDLE;   // the primary's pool: cmd and prior_cmds
    std::vector<VkCommandBuffer> prior_cmds;
    std::vector<SecondaryCmd> secondaries;  // parallel sub-encoders, executed by cmd / prior_cmds
};
struct RetiredCmdBatch {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkSemaphore acquire_sem = VK_NULL_HANDLE;
    VkSemaphore render_done_sem = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint64_t seq = 0;  // submit sequence: the fence stays alive until the completion thread passed it
    std::vector<VkRenderPass> rps;
    std::vector<VkFramebuffer> fbs;
    VkCommandPool pool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> prior_cmds;
    std::vector<SecondaryCmd> secondaries;
};
std::unordered_map<CypMTLCommandBuffer*, CmdOwnedHandles> g_cmd_handles;  // see g_cmd_handles_mtx
std::vector<RetiredCmdBatch> g_retired_cmds;

// --- Command pools of recording targets ------------------------------------------------------------
// Every primary command buffer and every parallel sub-encoder records from a pool of its own (RecordingLock).
// Retired pools are kept for reuse: their freed command buffers stay in the pool's recycle list, so a reused pool
// hands out already-grown command streams, as the single shared pool did. Guarded by g_cmd_pool_mtx so sub-encoder
// creation can run in shared recording mode (RecGuard) without stopping sibling recording threads.
std::mutex g_cmd_pool_mtx;
std::vector<VkCommandPool> g_free_cmd_pools;
std::atomic<uint64_t> g_stat_cmd_pools_created{0};
constexpr size_t kMaxFreeCmdPools = 96;

VkCommandPool cmd_pool_acquire_locked() {
    {
        std::lock_guard lock(g_cmd_pool_mtx);
        if (!g_free_cmd_pools.empty()) {
            VkCommandPool p = g_free_cmd_pools.back();
            g_free_cmd_pools.pop_back();
            return p;
        }
    }
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = g_vk->graphics_queue_family();
    cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    VkCommandPool p = VK_NULL_HANDLE;
    if (vkCreateCommandPool(g_vk->device(), &cpci, nullptr, &p) != VK_SUCCESS) return VK_NULL_HANDLE;
    g_stat_cmd_pools_created.fetch_add(1, std::memory_order_relaxed);
    return p;
}

// Frees `cmds` (all allocated from `p`, GPU work completed) and keeps `p` for reuse.
void cmd_pool_release_locked(VkCommandPool p, const VkCommandBuffer* cmds, uint32_t n) {
    if (p == VK_NULL_HANDLE) return;
    VkDevice dev = g_vk->device();
    if (n) vkFreeCommandBuffers(dev, p, n, cmds);
    std::lock_guard lock(g_cmd_pool_mtx);
    if (g_free_cmd_pools.size() < kMaxFreeCmdPools) {
        g_free_cmd_pools.push_back(p);
    } else {
        vkDestroyCommandPool(dev, p, nullptr);
    }
}

// Releases everything a retired / abandoned command buffer allocated from its pools. `primary` may be
// VK_NULL_HANDLE; `abandoned`: the primary was never submitted and its handle is unknown (the ObjC object was
// freed and its memory reused): the pool is destroyed, which frees whatever it still holds.
void cmd_pools_release_locked(VkCommandPool pool, VkCommandBuffer primary, std::vector<VkCommandBuffer>& prior,
                              std::vector<SecondaryCmd>& secondaries, bool abandoned) {
    VkDevice dev = g_vk->device();
    for (const SecondaryCmd& s : secondaries) {
        if (abandoned) {
            if (s.pool != VK_NULL_HANDLE) vkDestroyCommandPool(dev, s.pool, nullptr);
        } else {
            cmd_pool_release_locked(s.pool, &s.cmd, s.cmd != VK_NULL_HANDLE ? 1u : 0u);
        }
    }
    secondaries.clear();
    if (pool != VK_NULL_HANDLE) {
        if (abandoned) {
            vkDestroyCommandPool(dev, pool, nullptr);
        } else {
            if (primary != VK_NULL_HANDLE) prior.push_back(primary);
            cmd_pool_release_locked(pool, prior.data(), static_cast<uint32_t>(prior.size()));
        }
    }
    prior.clear();
}

// --- Init batch -----------------------------------------------------------------------------------
// Texture creation (UNDEFINED -> home layout) and replaceRegion uploads used to run as one-shot
// command buffers followed by vkQueueWaitIdle, under g_vk_cmd_mtx: the calling thread waited for ALL
// queued GPU work, every other encoding thread waited for the mutex, and nothing new reached the GPU
// meanwhile (CPU and GPU took turns idling). They are now recorded into one shared "init" command
// buffer that is submitted -- without waiting -- right before the next regular submission, so queue
// order still places them ahead of every command buffer that can use the texture. The init buffer
// starts with a full barrier, so an upload never races an earlier submission still reading the image.
// All of it is guarded by g_vk_cmd_mtx (it shares the command pool and the queue).
struct InflightInitBatch {
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    std::vector<vk::VkAllocatedBuffer> staging;
};
VkCommandBuffer g_init_cmd = VK_NULL_HANDLE;
std::vector<vk::VkAllocatedBuffer> g_init_staging;

// Image work of the init batch (new textures' initial layout, replaceRegion uploads) is queued and recorded when the
// batch is submitted: one barrier moves every queued image into its batch layout (TRANSFER_DST for uploads, the home
// layout for new textures), then all copies, then one barrier (folded into the batch's closing barrier) moves the
// uploaded images home. Recording them one by one cost one barrier per new texture and two per upload, 34-86 a frame
// while the game streams textures (log 180324); every barrier drains the GPU on Adreno.
struct InitImageOp {
    VkImage image = VK_NULL_HANDLE;
    VkImageAspectFlags aspect = 0;
    uint32_t mips = 1, layers = 1;
    VkImageLayout from = VK_IMAGE_LAYOUT_UNDEFINED;  // layout before the batch
    VkImageLayout home = VK_IMAGE_LAYOUT_UNDEFINED;  // layout after the batch
    bool upload = false;                             // has queued copies (passes through TRANSFER_DST)
    std::vector<uint32_t> copies;                    // indices into g_init_copies
};
struct InitCopy {
    VkBuffer src = VK_NULL_HANDLE;
    VkImage image = VK_NULL_HANDLE;
    VkBufferImageCopy region{};
};
std::vector<InitImageOp> g_init_images;                  // guarded by g_vk_cmd_mtx
std::unordered_map<VkImage, size_t> g_init_image_index;  // image -> g_init_images index
std::vector<InitCopy> g_init_copies;

// Staging buffer pool for replaceRegion uploads (each upload used to vkAllocateMemory + map + free its
// own buffer). Sizes are rounded up to a power of two (>= 64 KiB) so buffers get reused; buffers come
// back when their init batch completed.
constexpr VkDeviceSize kStagingMinBytes = 64ULL * 1024;
constexpr VkDeviceSize kStagingMaxPooledBytes = 16ULL * 1024 * 1024;  // larger ones are freed after use
constexpr VkDeviceSize kStagingPoolBytes = 64ULL * 1024 * 1024;
std::mutex g_staging_mtx;
std::vector<vk::VkAllocatedBuffer> g_staging_free;  // guarded by g_staging_mtx
VkDeviceSize g_staging_free_bytes = 0;              // guarded by g_staging_mtx
std::atomic<uint64_t> g_stat_staging_new{0}, g_stat_staging_reuse{0};

bool staging_acquire(VkDeviceSize need, vk::VkAllocatedBuffer& out) {
    {
        std::lock_guard lock(g_staging_mtx);
        size_t best = SIZE_MAX;
        for (size_t i = 0; i < g_staging_free.size(); ++i) {
            if (g_staging_free[i].size >= need && (best == SIZE_MAX || g_staging_free[i].size < g_staging_free[best].size)) {
                best = i;
            }
        }
        if (best != SIZE_MAX && g_staging_free[best].size <= std::max<VkDeviceSize>(need * 4, kStagingMinBytes)) {
            out = g_staging_free[best];
            g_staging_free_bytes -= out.size;
            g_staging_free[best] = g_staging_free.back();
            g_staging_free.pop_back();
            g_stat_staging_reuse.fetch_add(1, std::memory_order_relaxed);
            return true;
        }
    }
    VkDeviceSize sz = kStagingMinBytes;
    while (sz < need && sz < kStagingMaxPooledBytes) sz <<= 1;
    if (sz < need) sz = need;
    out = {};
    if (!g_vk->create_buffer(sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, out) ||
        !out.mapped) {
        g_vk->destroy_buffer(out);
        return false;
    }
    g_stat_staging_new.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void staging_recycle(vk::VkAllocatedBuffer& b) {
    if (b.buffer == VK_NULL_HANDLE) return;
    {
        std::lock_guard lock(g_staging_mtx);
        if (b.size <= kStagingMaxPooledBytes && g_staging_free_bytes + b.size <= kStagingPoolBytes) {
            g_staging_free.push_back(b);
            g_staging_free_bytes += b.size;
            b = {};
            return;
        }
    }
    g_vk->destroy_buffer(b);
}
std::vector<InflightInitBatch> g_init_inflight;
std::vector<VkFence> g_free_fences;  // guarded by g_vk_cmd_mtx
std::atomic<uint64_t> g_stat_init_batches{0};
std::atomic<uint64_t> g_stat_init_ops{0};

VkFence acquire_fence_locked(VkDevice dev) {
    if (!g_free_fences.empty()) {
        VkFence f = g_free_fences.back();
        g_free_fences.pop_back();
        return f;
    }
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence f = VK_NULL_HANDLE;
    vkCreateFence(dev, &fci, nullptr, &f);
    return f;
}

void recycle_fence_locked(VkDevice dev, VkFence f) {
    if (f == VK_NULL_HANDLE) return;
    if (g_free_fences.size() < 128 && vkResetFences(dev, 1, &f) == VK_SUCCESS) {
        g_free_fences.push_back(f);
    } else {
        vkDestroyFence(dev, f, nullptr);
    }
}

void reap_init_batches_locked(bool wait_all) {
    VkDevice dev = g_vk->device();
    size_t write = 0;
    for (size_t i = 0; i < g_init_inflight.size(); ++i) {
        auto& b = g_init_inflight[i];
        if (wait_all && b.fence != VK_NULL_HANDLE) vkWaitForFences(dev, 1, &b.fence, VK_TRUE, 2000000000ULL);
        const VkResult st = b.fence != VK_NULL_HANDLE ? vkGetFenceStatus(dev, b.fence) : VK_SUCCESS;
        if (st == VK_SUCCESS || st == VK_ERROR_DEVICE_LOST) {
            if (b.cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(dev, g_vk->command_pool(), 1, &b.cmd);
            if (b.fence != VK_NULL_HANDLE) {
                if (st == VK_SUCCESS) recycle_fence_locked(dev, b.fence);
                else vkDestroyFence(dev, b.fence, nullptr);
            }
            for (auto& s : b.staging) staging_recycle(s);
        } else {
            if (write != i) g_init_inflight[write] = std::move(b);
            ++write;
        }
    }
    g_init_inflight.resize(write);
}

// Caller holds g_vk_cmd_mtx. Returns the open init command buffer (created on first use).
VkCommandBuffer init_cmd_locked() {
    if (g_init_cmd == VK_NULL_HANDLE) {
        g_init_cmd = g_vk->begin_one_time_commands();
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(g_init_cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
        count_barrier(kBarInitBatch);
    }
    g_stat_init_ops.fetch_add(1, std::memory_order_relaxed);
    return g_init_cmd;
}

// Caller holds g_vk_cmd_mtx. Records the queued image work of the init batch (see InitImageOp). `closing`: also the
// batch's closing full barrier, which then carries the barrier back into the home layouts.
void record_init_images_locked(bool closing) {
    if (g_init_images.empty()) return;
    if (g_init_cmd == VK_NULL_HANDLE) g_init_cmd = g_vk->begin_one_time_commands();
    std::vector<VkImageMemoryBarrier> pre, post;
    pre.reserve(g_init_images.size());
    for (const InitImageOp& op : g_init_images) {
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = op.image;
        b.subresourceRange = {op.aspect, 0, std::max(1u, op.mips), 0, std::max(1u, op.layers)};
        b.oldLayout = op.from;
        b.newLayout = op.upload ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : op.home;
        b.srcAccessMask = op.from == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : VK_ACCESS_MEMORY_WRITE_BIT;
        b.dstAccessMask = op.upload ? VK_ACCESS_TRANSFER_WRITE_BIT
                                    : (VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT);
        if (b.oldLayout != b.newLayout) pre.push_back(b);
        if (op.upload && op.home != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
            b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b.newLayout = op.home;
            b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            post.push_back(b);
        }
    }
    // Everything earlier (prior submissions, buffer zeroing of this batch) -> the transitions and copies. The memory
    // barrier also stands in for init_cmd_locked's opening barrier when the image work opened the batch.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(g_init_cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0,
                         nullptr, static_cast<uint32_t>(pre.size()), pre.data());
    count_barrier(kBarInitBatch);
    for (const InitCopy& c : g_init_copies) {
        vkCmdCopyBufferToImage(g_init_cmd, c.src, c.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c.region);
    }
    if (closing || !post.empty()) {
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(g_init_cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                             closing ? 1u : 0u, &mb, 0, nullptr, static_cast<uint32_t>(post.size()), post.data());
        count_barrier(kBarInitBatch);
    }
    g_init_images.clear();
    g_init_image_index.clear();
    g_init_copies.clear();
}

// New texture: UNDEFINED -> `home` in the init batch (queued). Caller holds g_vk_cmd_mtx.
void init_image_create_locked(VkImage img, VkImageAspectFlags aspect, uint32_t mips, uint32_t layers, VkImageLayout home) {
    if (img == VK_NULL_HANDLE) return;
    g_stat_init_ops.fetch_add(1, std::memory_order_relaxed);
    auto it = g_init_image_index.find(img);
    if (it != g_init_image_index.end() && !g_init_images[it->second].copies.empty()) {
        record_init_images_locked(false);  // a recycled handle with queued copies: keep the old image's work first
        it = g_init_image_index.end();
    }
    InitImageOp op;
    op.image = img;
    op.aspect = aspect;
    op.mips = mips;
    op.layers = layers;
    op.from = VK_IMAGE_LAYOUT_UNDEFINED;
    op.home = home;
    if (it != g_init_image_index.end()) {
        g_init_images[it->second] = std::move(op);
    } else {
        g_init_image_index[img] = g_init_images.size();
        g_init_images.push_back(std::move(op));
    }
}

bool init_copy_overlaps(const VkBufferImageCopy& a, const VkBufferImageCopy& b) {
    if (a.imageSubresource.mipLevel != b.imageSubresource.mipLevel) return false;
    const uint32_t a0 = a.imageSubresource.baseArrayLayer, a1 = a0 + std::max(1u, a.imageSubresource.layerCount);
    const uint32_t b0 = b.imageSubresource.baseArrayLayer, b1 = b0 + std::max(1u, b.imageSubresource.layerCount);
    if (a1 <= b0 || b1 <= a0) return false;
    auto axis = [](int32_t ao, uint32_t ae, int32_t bo, uint32_t be) {
        return ao < bo + static_cast<int32_t>(be) && bo < ao + static_cast<int32_t>(ae);
    };
    return axis(a.imageOffset.x, a.imageExtent.width, b.imageOffset.x, b.imageExtent.width) &&
           axis(a.imageOffset.y, a.imageExtent.height, b.imageOffset.y, b.imageExtent.height) &&
           axis(a.imageOffset.z, a.imageExtent.depth, b.imageOffset.z, b.imageExtent.depth);
}

// replaceRegion upload into the init batch (queued): `cur` is the image's layout before it, `home` after it.
// Copies of one batch run without barriers between them, so a copy overlapping an already queued one of the same
// image first records the queue (Metal applies replaceRegion calls in order). Caller holds g_vk_cmd_mtx.
void init_image_upload_locked(VkImage img, VkImageAspectFlags aspect, uint32_t mips, uint32_t layers, VkImageLayout cur,
                              VkImageLayout home, VkBuffer src, const VkBufferImageCopy& region) {
    if (img == VK_NULL_HANDLE || src == VK_NULL_HANDLE) return;
    g_stat_init_ops.fetch_add(1, std::memory_order_relaxed);
    auto it = g_init_image_index.find(img);
    if (it != g_init_image_index.end()) {
        for (uint32_t ci : g_init_images[it->second].copies) {
            if (init_copy_overlaps(g_init_copies[ci].region, region)) {
                record_init_images_locked(false);
                it = g_init_image_index.end();
                break;
            }
        }
    }
    if (it == g_init_image_index.end()) {
        InitImageOp op;
        op.image = img;
        op.aspect = aspect;
        op.mips = mips;
        op.layers = layers;
        op.from = cur;
        it = g_init_image_index.emplace(img, g_init_images.size()).first;
        g_init_images.push_back(std::move(op));
    }
    InitImageOp& op = g_init_images[it->second];
    op.upload = true;
    op.home = home;
    op.copies.push_back(static_cast<uint32_t>(g_init_copies.size()));
    g_init_copies.push_back({src, img, region});
}

// Caller holds g_vk_cmd_mtx. Submits pending init work ahead of the caller's next vkQueueSubmit.
void flush_init_locked() {
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return;
    reap_init_batches_locked(false);
    if (g_init_cmd == VK_NULL_HANDLE && g_init_images.empty()) return;
    if (!g_init_images.empty()) {
        record_init_images_locked(true);
    } else {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        vkCmdPipelineBarrier(g_init_cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                             0, nullptr, 0, nullptr);
        count_barrier(kBarInitBatch);
    }
    vkEndCommandBuffer(g_init_cmd);
    InflightInitBatch b;
    b.cmd = g_init_cmd;
    b.staging = std::move(g_init_staging);
    g_init_staging.clear();
    g_init_cmd = VK_NULL_HANDLE;
    b.fence = acquire_fence_locked(g_vk->device());
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &b.cmd;
    VkResult r;
    {
        std::lock_guard qlock(g_vk->queue_mutex());
        r = vkQueueSubmit(g_vk->graphics_queue(), 1, &si, b.fence);
    }
    if (r != VK_SUCCESS) {
        static std::atomic<uint32_t> s_fail{0};
        if (s_fail.fetch_add(1, std::memory_order_relaxed) < 4) {
            CYP_LOGW(kTag, "Init batch submit failed: VkResult %d (texture init/uploads dropped)", static_cast<int>(r));
        }
        if (b.fence != VK_NULL_HANDLE) vkDestroyFence(g_vk->device(), b.fence, nullptr);
        b.fence = VK_NULL_HANDLE;  // reaped (and its staging freed) on the next pass
    }
    g_init_inflight.push_back(std::move(b));
    g_stat_init_batches.fetch_add(1, std::memory_order_relaxed);
}

void reap_completed_cmds_locked() {
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return;
    VkDevice dev = g_vk->device();
    size_t write = 0;
    for (size_t i = 0; i < g_retired_cmds.size(); ++i) {
        auto& b = g_retired_cmds[i];
        // The completion thread waits on b.fence: never destroy it before that thread moved past it.
        const bool passed = b.seq <= g_completed_seq.load(std::memory_order_acquire);
        bool done = passed && ((b.fence == VK_NULL_HANDLE) || (vkGetFenceStatus(dev, b.fence) == VK_SUCCESS));
        if (done) {
            for (VkFramebuffer fb : b.fbs) {
                if (fb != VK_NULL_HANDLE) vkDestroyFramebuffer(dev, fb, nullptr);
            }
            for (VkRenderPass rp : b.rps) {
                if (rp != VK_NULL_HANDLE) vkDestroyRenderPass(dev, rp, nullptr);
            }
            cmd_pools_release_locked(b.pool, b.cmd, b.prior_cmds, b.secondaries, /*abandoned=*/false);
            if (b.acquire_sem != VK_NULL_HANDLE) vkDestroySemaphore(dev, b.acquire_sem, nullptr);
            if (b.render_done_sem != VK_NULL_HANDLE) vkDestroySemaphore(dev, b.render_done_sem, nullptr);
            if (b.fence != VK_NULL_HANDLE) recycle_fence_locked(dev, b.fence);
        } else {
            if (write != i) g_retired_cmds[write] = std::move(b);
            ++write;
        }
    }
    g_retired_cmds.resize(write);
}

// --- CommandQueue -> CommandBuffer -> RenderCommandEncoder ---
void* queue_command_buffer(CypMTLCommandQueue*, objc::SEL) {
    auto* cb = static_cast<CypMTLCommandBuffer*>(objc::alloc_object(g_cls_cmd_buf, sizeof(CypMTLCommandBuffer)));
    cb->created_ns = mono_now_ns();
    // +0 like -[MTLCommandQueue commandBuffer]: the caller's pool owns the creation reference; from commit to
    // completion the completion queue holds one of its own (enqueue_completion).
    objc::set_object_dtor(cb, &cmd_buffer_dtor);
    objc::autorelease_object(cb);
    {
        // The allocation may reuse a never-committed command buffer's address: drop its stale traces.
        std::lock_guard tlock(g_trace_mtx);
        g_cb_trace.erase(cb);
        g_cb_bc.erase(cb);
    }
    if (g_vk && g_vk->device() != VK_NULL_HANDLE) {
        std::lock_guard lock(g_vk_cmd_mtx);
        reap_completed_cmds_locked();
        if (auto it = g_cmd_handles.find(cb); it != g_cmd_handles.end()) {
            VkDevice dev = g_vk->device();
            for (VkFramebuffer fb : it->second.fbs) {
                if (fb != VK_NULL_HANDLE) vkDestroyFramebuffer(dev, fb, nullptr);
            }
            for (VkRenderPass rp : it->second.rps) {
                if (rp != VK_NULL_HANDLE) vkDestroyRenderPass(dev, rp, nullptr);
            }
            // A never-committed command buffer whose memory was reused: its primary handle is gone with the object.
            cmd_pools_release_locked(it->second.pool, VK_NULL_HANDLE, it->second.prior_cmds, it->second.secondaries,
                                     /*abandoned=*/true);
            g_cmd_handles.erase(it);
        }
        cb->pool = cmd_pool_acquire_locked();
        if (cb->pool == VK_NULL_HANDLE) {
            CYP_LOGE(kTag, "commandBuffer: vkCreateCommandPool failed; the command buffer records nothing");
            return cb;
        }
        g_cmd_handles[cb].pool = cb->pool;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cb->pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(g_vk->device(), &cbai, &cb->cmd) != VK_SUCCESS) {
            cb->cmd = VK_NULL_HANDLE;
            CYP_LOGE(kTag, "commandBuffer: vkAllocateCommandBuffers failed; the command buffer records nothing");
            return cb;
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cb->cmd, &bi);
        cb->raster_owner = nullptr;
        cb->graphics_desc_bound = false;
        cb->compute_desc_bound = false;
        cb->cur_prim_topology = -1;
        cb->cur_prim_restart = -1;
        cb->compute_finish_pending = false;
        cb->xfer_pending = false;
        cb->xfer_n = 0;
        cb->upload_image = VK_NULL_HANDLE;
        cb->upload_n = 0;
        // Metal tracks hazards across command buffers of a queue (and encodeWaitForEvent orders them);
        // Vulkan submissions on one queue may overlap. Order everything earlier before this buffer.
        {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1,
                                 &mb, 0, nullptr, 0, nullptr);
            count_barrier(kBarCbStart);
        }
        cb->profiled = g_bc_forensic ||
                       (g_present_count.load(std::memory_order_relaxed) % kProfileEvery) == 0;
        breadcrumb(cb, cb->cmd, "command buffer start");  // GPU timing reference point

        // render_done_sem is created lazily in cb_commit only when cb->pending_present != nullptr.
        cb->fence = acquire_fence_locked(g_vk->device());
    }
    return cb;
}

struct PsoVariantKey {
    CypMTLRenderPipelineState* pso = nullptr;
    RtSignature sig;
    VkPipeline pipe = VK_NULL_HANDLE;
    bool debug_vs = false;  // built with the fullscreen debug vertex stub
};
std::vector<PsoVariantKey> g_pso_variant_list;

// Render PSO released by the game: drop its functions and its pass-format variants (a later PSO allocated at the
// same address must not inherit them). Its VkPipelines go once command buffers in flight are done with them.
void render_pso_dtor(objc::ObjcObject* o) {
    auto* pso = static_cast<CypMTLRenderPipelineState*>(o);
    std::vector<VkPipeline> pipes{pso->pipeline};
    pso->pipeline = VK_NULL_HANDLE;
    {
        std::lock_guard lock(g_pso_variant_mtx);
        std::erase_if(g_pso_variant_list, [pso, &pipes](const PsoVariantKey& v) {
            if (v.pso != pso) return false;
            pipes.push_back(v.pipe);
            return true;
        });
    }
    retire_pipelines(std::move(pipes));
    hold_function(pso->vertex_fn, nullptr);
    hold_function(pso->fragment_fn, nullptr);
}

// Pipeline of `pso` for the open pass's attachment signature. Metal requires PSO and pass formats to match; a
// mismatch (e.g. an sRGB PSO on a UNORM drawable) gets a variant built for the pass. Pass slots the PSO leaves
// unused get no writes (writeMask 0), like Metal.
VkPipeline resolve_pso_variant(CypMTLRenderCommandEncoder* enc, CypMTLRenderPipelineState* pso, bool debug_vs) {
    const RtSignature sig = (enc->active_render_pass != VK_NULL_HANDLE) ? enc->active_sig : pso->sig;
    {
        std::lock_guard lock(g_pso_variant_mtx);
        for (const auto& v : g_pso_variant_list) {
            if (v.pso == pso && v.sig == sig && v.debug_vs == debug_vs) return v.pipe;
        }
    }
    BlendStates blend = pso->blend;
    for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
        if (pso->sig.color[i] == VK_FORMAT_UNDEFINED) blend[i] = VkPipelineColorBlendAttachmentState{};
    }
    static std::atomic<uint32_t> s_log{0};
    if (!debug_vs && s_log.fetch_add(1, std::memory_order_relaxed) < 16) {
        CYP_LOGI(kTag, "PSO variant for pass formats: pso c0=%d c1=%d c2=%d c3=%d ds=%d -> pass c0=%d c1=%d c2=%d c3=%d ds=%d "
                 "(fs=%s)", pso->sig.color[0], pso->sig.color[1], pso->sig.color[2], pso->sig.color[3], pso->sig.ds,
                 sig.color[0], sig.color[1], sig.color[2], sig.color[3], sig.ds, fn_name_or(pso->fragment_fn, "none"));
    }
    VkPipeline built = compile_graphics_pipeline_for_rp(
        pso->vertex_fn, pso->fragment_fn, pso->rasterization_enabled, sig, blend, pso->pipeline_layout,
        compat_render_pass(sig), pso->vertex_input, debug_vs);
    std::lock_guard lock(g_pso_variant_mtx);
    for (const auto& v : g_pso_variant_list) {
        if (v.pso == pso && v.sig == sig && v.debug_vs == debug_vs) {
            if (built != VK_NULL_HANDLE && g_vk && g_vk->device() != VK_NULL_HANDLE) {
                vkDestroyPipeline(g_vk->device(), built, nullptr);
            }
            return v.pipe;
        }
    }
    g_pso_variant_list.push_back({pso, sig, built, debug_vs});
    return built;
}

VkPipeline resolve_pso_pipeline(CypMTLRenderCommandEncoder* enc, CypMTLRenderPipelineState* pso) {
    if (!pso) return VK_NULL_HANDLE;
    if (enc->is_swapchain_pass) {
        note_swapchain_pso(pso);
        CypMTLFunction* fs = valid_fn(pso->fragment_fn);
        if (g_debug_opts.swap_fullscreen_debug_vs && fs && fs->is_fallback) {
            uint64_t n = g_swap_debug_vs_overrides.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 3) {
                CYP_LOGI(kTag, "DEBUG swap override #%llu: pso=%p fs=%s is FALLBACK -> fullscreen debug VS "
                         "(expect magenta screen if present path works)",
                         static_cast<unsigned long long>(n), static_cast<void*>(pso), fn_name_or(fs, "?"));
            }
            return resolve_pso_variant(enc, pso, true);
        }
    }
    if (enc->active_render_pass == VK_NULL_HANDLE || enc->active_sig == pso->sig) return pso->pipeline;
    return resolve_pso_variant(enc, pso, false);
}

// MTLLoadAction (0 DontCare, 1 Load, 2 Clear) / MTLStoreAction (0 DontCare, else stored) for depth/stencil.
VkAttachmentLoadOp ds_load_op(uint64_t la) {
    return la == 2 ? VK_ATTACHMENT_LOAD_OP_CLEAR : (la == 0 ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : VK_ATTACHMENT_LOAD_OP_LOAD);
}
VkAttachmentStoreOp ds_store_op(uint64_t sa) {
    return sa == 0 ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
}
// set{Color,Depth,Stencil}StoreAction: on a parallel render encoder. The pass was begun with the store actions of
// its descriptor (MTLStoreActionUnknown is stored), and a VkRenderPass fixes storeOp at vkCmdBeginRenderPass, so the
// later value cannot be applied. The attachment is stored, which is never wrong; the calls are named here instead of
// vanishing (they were empty methods until 0.1.120), so the log shows whether the game relies on them.
void note_late_store_action(const char* aspect, uint64_t action, uint64_t index) {
    static std::atomic<uint64_t> s_calls{0};
    const uint64_t n = s_calls.fetch_add(1, std::memory_order_relaxed) + 1;
    if (n <= 8 || (n & (n - 1)) == 0) {
        CYP_LOGW(kTag, "MTLParallelRenderCommandEncoder: %s store action %llu (attachment index %llu) set after the "
                 "pass began is not applied, the attachment keeps its descriptor's action (call %llu, frame %llu)",
                 aspect, static_cast<unsigned long long>(action), static_cast<unsigned long long>(index),
                 static_cast<unsigned long long>(n),
                 static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)));
    }
}

// Frame probe (per-frame CPU / GPU pacing diagnostics): metal_runtime_frame_probe.inl
#include "metal_runtime_frame_probe.inl"

void flush_compute_writes_locked(CypMTLCommandBuffer* cb);
void upload_run_close_locked(CypMTLCommandBuffer* cb);

// Game frame generation (metal_runtime_mtlfx.inl, fg_snap; 0.1.201): a render pass that writes one of the game
// interpolator's HUD-free colour textures ties that colour to the newest depth / motion snapshot (taken at the MetalFX
// upscaler's encode, or here from the interpolator's depth when there is no upscaler). fg_snap_on(): the game's frame
// generation is running; fg_snap_watched(): `img` is one of its colour textures; fg_snap_tag(): no RecGuard held (it
// may record a snapshot and takes one itself then).
bool fg_snap_on();
bool fg_snap_watched(VkImage img);
void fg_snap_tag(CypMTLCommandBuffer* cb, VkImage color);

// parallel: root of a parallelRenderCommandEncoder. Its render pass is begun with SECONDARY_COMMAND_BUFFERS
// contents: the sub-encoders record into secondary command buffers, executed in creation order at its end.
void* cb_render_encoder_impl(CypMTLCommandBuffer* cb, CypMTLRenderPassDescriptor* rpd, bool parallel) {
    auto* enc = static_cast<CypMTLRenderCommandEncoder*>(objc::alloc_object(g_cls_render_enc, sizeof(CypMTLRenderCommandEncoder)));
    enc->cmd_buf = cb;
    enc->rec = cb;
    enc->raster = EncoderRasterState{};
    enc->active_sig = RtSignature{};
    enc->vs_args_dirty = true;
    enc->fs_args_dirty = true;
    if (!cb || cb->cmd == VK_NULL_HANDLE || !rpd || !g_vk) return enc;
    {
        // Recording mode, like the blit encoder's creation: the flush only touches `cb`. Until 0.1.95 this took the
        // lock exclusively, which stopped every recording thread once per render pass (~130 times per frame in log
        // 204307) on top of the section below (exclusive too until 2026-11-28).
        RecGuard rg(cb);
        flush_compute_writes_locked(cb);  // a compute encoder that was never ended
    }
    if (fg_snap_on() && rpd->color_attachments) {
        // Before the pass begins (a dispatch cannot be recorded inside it): the pass writes the colour the game's frame
        // interpolator will get - tie it to this frame's depth / motion.
        for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
            auto* a = rpd->color_attachments->atts[i];
            if (a && a->texture && fg_snap_watched(a->texture->vk_img.image)) {
                fg_snap_tag(cb, a->texture->vk_img.image);
                break;
            }
        }
    }

    // --- Attachments: color slots 0..7 (holes allowed) + one depth/stencil attachment ---
    RtSignature sig;
    std::array<VkImageView, kMaxColorAttachments> cviews{};
    std::array<CypMTLRenderPassColorAttachment*, kMaxColorAttachments> catts{};
    VkExtent2D ext{0, 0};
    bool have_ext = false;
    auto add_extent = [&](VkExtent2D e) {
        if (!have_ext) {
            ext = e;
            have_ext = true;
        } else if (e.width != ext.width || e.height != ext.height) {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
                CYP_LOGW(kTag, "Render pass attachments differ in size (%ux%u vs %ux%u): using the common area",
                         ext.width, ext.height, e.width, e.height);
            }
            ext.width = std::min(ext.width, e.width);
            ext.height = std::min(ext.height, e.height);
        }
    };
    auto usable = [](CypMTLTexture* tex, uint64_t depth_plane) -> bool {
        if (tex->vk_img.view == VK_NULL_HANDLE || tex->vk_img.width == 0 || tex->vk_img.height == 0) return false;
        if (tex->vk_img.depth > 1) {
            // Rendering into a 3D slice needs a 2D view of a 2D_ARRAY_COMPATIBLE image (not implemented).
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
                CYP_LOGW(kTag, "Render pass into 3D texture id=0x%llx (%ux%ux%u, depthPlane %llu) skipped: unsupported",
                         static_cast<unsigned long long>(tex->gpu_id), tex->vk_img.width, tex->vk_img.height,
                         tex->vk_img.depth, static_cast<unsigned long long>(depth_plane));
            }
            return false;
        }
        return true;
    };
    CypMTLTexture* swap_tex = nullptr;
    for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
        auto* a = rpd->color_attachments ? rpd->color_attachments->atts[i] : nullptr;
        if (!a || !a->texture) continue;
        CypMTLTexture* tex = a->texture;
        if (!usable(tex, a->depth_plane)) continue;
        VkExtent2D e{};
        VkImageView v = render_target_view(tex, a->level, a->slice, e);
        if (v == VK_NULL_HANDLE) continue;
        sig.color[i] = tex->vk_img.format != VK_FORMAT_UNDEFINED ? tex->vk_img.format : g_vk->swapchain_format();
        cviews[i] = v;
        catts[i] = a;
        add_extent(e);
        if (tex->is_swapchain_image && !swap_tex) swap_tex = tex;
    }
    CypMTLRenderPassColorAttachment* da =
        (rpd->depth_attachment && rpd->depth_attachment->texture) ? rpd->depth_attachment : nullptr;
    CypMTLRenderPassColorAttachment* sa =
        (rpd->stencil_attachment && rpd->stencil_attachment->texture) ? rpd->stencil_attachment : nullptr;
    if (da && sa && sa->texture != da->texture) {
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
            CYP_LOGW(kTag, "Render pass with separate depth (id=0x%llx) and stencil (id=0x%llx) textures: Vulkan has one "
                     "depth/stencil attachment, stencil dropped",
                     static_cast<unsigned long long>(da->texture->gpu_id), static_cast<unsigned long long>(sa->texture->gpu_id));
        }
        sa = nullptr;
    }
    CypMTLRenderPassColorAttachment* dsa = da ? da : sa;
    CypMTLTexture* ds_tex = dsa ? dsa->texture : nullptr;
    VkImageView dsv = VK_NULL_HANDLE;
    if (ds_tex && usable(ds_tex, dsa->depth_plane)) {
        if (!vk_format_is_depth(ds_tex->vk_img.format)) {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
                CYP_LOGW(kTag, "Depth/stencil attachment id=0x%llx has non-depth VkFormat %d: dropped",
                         static_cast<unsigned long long>(ds_tex->gpu_id), static_cast<int>(ds_tex->vk_img.format));
            }
        } else {
            VkExtent2D e{};
            dsv = render_target_view(ds_tex, dsa->level, dsa->slice, e);
            if (dsv != VK_NULL_HANDLE) {
                sig.ds = ds_tex->vk_img.format;
                add_extent(e);
            }
        }
    }
    if (!have_ext) {
        if (rpd->rt_width && rpd->rt_height) {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
                CYP_LOGW(kTag, "Attachment-less render pass (%llux%llu) not implemented: draws skipped",
                         static_cast<unsigned long long>(rpd->rt_width), static_cast<unsigned long long>(rpd->rt_height));
            }
        }
        return enc;
    }
    const uint32_t n_color = sig.color_count();
    // Skinning statistics (skin_stats): G-buffer = depth + 3 or more colors, depth only = shadow maps / depth passes.
    enc->pass_kind = (dsv != VK_NULL_HANDLE && n_color >= 3) ? 1 : (dsv != VK_NULL_HANDLE && n_color == 0) ? 2 : 0;

    enc->is_swapchain_pass = swap_tex != nullptr;
    if (swap_tex) {
        cb->swapchain_transitioned = true;
        g_swap_pass_count.fetch_add(1, std::memory_order_relaxed);
        uint64_t srp = g_swap_rp_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (srp <= 5 && catts[0]) {
            CYP_LOGI(kTag, "SWAP RenderPass #%llu: %ux%u fmt=%d load=%llu clear=(%.3f,%.3f,%.3f,%.3f)",
                     static_cast<unsigned long long>(srp), ext.width, ext.height, static_cast<int>(sig.color[0]),
                     static_cast<unsigned long long>(catts[0]->load_action), catts[0]->clear_color.r,
                     catts[0]->clear_color.g, catts[0]->clear_color.b, catts[0]->clear_color.a);
        }
    }
    uint64_t rp_num = g_rp_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
    if (rp_num <= 5) {
        CYP_LOGI(kTag, "RenderPass #%llu: %ux%u colors=%u ds=%d swap=%d", static_cast<unsigned long long>(rp_num),
                 ext.width, ext.height, n_color, static_cast<int>(sig.ds), swap_tex ? 1 : 0);
    }

    // Recording mode (RecGuard: shared g_vk_cmd_mtx + this command buffer) since 2026-11-28
    // (docs/optimization-audit-7.md, 3.1): before, every render pass took the lock exclusively and stopped all other
    // recording threads (~130 times per frame). What other threads share is guarded on its own: the render pass /
    // framebuffer caches by g_rp_fb_mtx, the attachments' tracked layouts by atomic access (layout_now / set_layout).
    // Exclusive still for the frame probe (shared probe state) and for a pass into a swapchain image (its acquire
    // semaphore moves from the texture, which presentDrawable: and nextDrawable also touch, to this command buffer).
    const bool probe = frame_probe::active();
    std::optional<std::lock_guard<RecordingLock>> excl;
    std::optional<RecGuard> rec;
    if (probe || swap_tex) {
        excl.emplace(g_vk_cmd_mtx);
    } else {
        rec.emplace(cb);
    }
    if (probe) {
        // Before the pass: what the attachments it loads hold (written by earlier compute/render work).
        enc->probe_pass = frame_probe::next_pass();
        char d[96];
        for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
            if (!catts[i] || sig.color[i] == VK_FORMAT_UNDEFINED) continue;
            CypMTLTexture* t = catts[i]->texture;
            const uint32_t mip = t->view_base_mip + static_cast<uint32_t>(catts[i]->level);
            const uint32_t layer = t->view_base_layer + static_cast<uint32_t>(catts[i]->slice);
            enc->probe_tex[enc->probe_n] = t;
            enc->probe_mip[enc->probe_n] = mip;
            enc->probe_layer[enc->probe_n++] = layer;
            if (catts[i]->load_action == 1) {
                std::snprintf(d, sizeof(d), "pass#%u color%u BEFORE (load) %ux%u", enc->probe_pass, i, ext.width, ext.height);
                frame_probe::record(cb, t, mip, layer, d);
            }
        }
        if (sig.ds != VK_FORMAT_UNDEFINED && ds_tex) {
            const uint32_t mip = ds_tex->view_base_mip + static_cast<uint32_t>(dsa->level);
            const uint32_t layer = ds_tex->view_base_layer + static_cast<uint32_t>(dsa->slice);
            enc->probe_tex[enc->probe_n] = ds_tex;
            enc->probe_mip[enc->probe_n] = mip;
            enc->probe_layer[enc->probe_n++] = layer;
            if (da && da->load_action == 1) {
                std::snprintf(d, sizeof(d), "pass#%u depth BEFORE (load) %ux%u", enc->probe_pass, ext.width, ext.height);
                frame_probe::record(cb, ds_tex, mip, layer, d);
            }
        }
    }
    if (swap_tex) {
        ++cb->swap_passes;
        // The first command buffer writing the drawable must wait for vkAcquireNextImageKHR,
        // even when presentDrawable: is issued on a different command buffer.
        if (swap_tex->pending_acquire_sem != VK_NULL_HANDLE) {
            if (cb->acquire_sem == VK_NULL_HANDLE) {
                cb->acquire_sem = swap_tex->pending_acquire_sem;
                swap_tex->pending_acquire_sem = VK_NULL_HANDLE;
            } else if (cb->acquire_sem != swap_tex->pending_acquire_sem) {
                CYP_LOGW(kTag, "cmdbuf %p already waits on another acquire semaphore; drawable image %u "
                         "acquire wait deferred", static_cast<void*>(cb), swap_tex->swapchain_index);
            }
        }
    }

    std::vector<VkAttachmentDescription> ads;
    std::vector<VkImageView> views;
    std::vector<VkClearValue> clears;
    std::vector<CypMTLTexture*> att_tex;  // per attachment, for the layout bookkeeping after the pass
    VkAttachmentReference crefs[kMaxColorAttachments];
    for (uint32_t i = 0; i < n_color; ++i) {
        crefs[i] = {VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        if (sig.color[i] == VK_FORMAT_UNDEFINED) continue;
        auto* a = catts[i];
        CypMTLTexture* tex = a->texture;
        VkAttachmentDescription ad{};
        ad.format = sig.color[i];
        ad.samples = VK_SAMPLE_COUNT_1_BIT;
        // MTLLoadActionDontCare / MTLStoreActionDontCare map to DONT_CARE (Apple's tile GPUs discard too): on
        // Adreno that skips the GMEM load / resolve of the attachment for every bin. Unknown (4, set later through
        // setColorStoreAction:) and the resolve actions store.
        ad.loadOp = (a->load_action == 2)   ? VK_ATTACHMENT_LOAD_OP_CLEAR
                    : (a->load_action == 0) ? VK_ATTACHMENT_LOAD_OP_DONT_CARE
                                            : VK_ATTACHMENT_LOAD_OP_LOAD;
        ad.storeOp = (a->store_action == 0) ? VK_ATTACHMENT_STORE_OP_DONT_CARE : VK_ATTACHMENT_STORE_OP_STORE;
        ad.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        ad.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        const VkImageLayout cur = layout_now(tex->vk_img);
        ad.initialLayout = (ad.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD && cur != VK_IMAGE_LAYOUT_UNDEFINED)
                               ? cur
                               : VK_IMAGE_LAYOUT_UNDEFINED;
        ad.finalLayout = tex_home_layout(tex);
        crefs[i].attachment = static_cast<uint32_t>(ads.size());
        ads.push_back(ad);
        views.push_back(cviews[i]);
        VkClearValue cv{};
        cv.color.float32[0] = static_cast<float>(a->clear_color.r);
        cv.color.float32[1] = static_cast<float>(a->clear_color.g);
        cv.color.float32[2] = static_cast<float>(a->clear_color.b);
        cv.color.float32[3] = static_cast<float>(a->clear_color.a);
        clears.push_back(cv);
        att_tex.push_back(tex);
    }
    VkAttachmentReference dref{VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    if (sig.ds != VK_FORMAT_UNDEFINED) {
        const bool has_d = vk_format_has_depth(sig.ds);
        const bool has_s = vk_format_has_stencil(sig.ds);
        VkAttachmentDescription ad{};
        ad.format = sig.ds;
        ad.samples = VK_SAMPLE_COUNT_1_BIT;
        // An aspect the pass does not name (stencil of a D32S8 texture bound only as depth, or the reverse) is
        // preserved; aspects the format lacks are don't-care.
        ad.loadOp = !has_d ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : (da ? ds_load_op(da->load_action) : VK_ATTACHMENT_LOAD_OP_LOAD);
        ad.storeOp = !has_d ? VK_ATTACHMENT_STORE_OP_DONT_CARE : (da ? ds_store_op(da->store_action) : VK_ATTACHMENT_STORE_OP_STORE);
        ad.stencilLoadOp = !has_s ? VK_ATTACHMENT_LOAD_OP_DONT_CARE : (sa ? ds_load_op(sa->load_action) : VK_ATTACHMENT_LOAD_OP_LOAD);
        ad.stencilStoreOp = !has_s ? VK_ATTACHMENT_STORE_OP_DONT_CARE : (sa ? ds_store_op(sa->store_action) : VK_ATTACHMENT_STORE_OP_STORE);
        const bool loads = ad.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || ad.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
        const VkImageLayout cur = layout_now(ds_tex->vk_img);
        ad.initialLayout = (loads && cur != VK_IMAGE_LAYOUT_UNDEFINED) ? cur : VK_IMAGE_LAYOUT_UNDEFINED;
        ad.finalLayout = tex_home_layout(ds_tex);
        dref.attachment = static_cast<uint32_t>(ads.size());
        ads.push_back(ad);
        views.push_back(dsv);
        VkClearValue cv{};
        cv.depthStencil.depth = static_cast<float>(da ? da->clear_depth : 1.0);
        cv.depthStencil.stencil = sa ? sa->clear_stencil : 0;
        clears.push_back(cv);
        att_tex.push_back(ds_tex);
    }

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = n_color;
    sub.pColorAttachments = n_color ? crefs : nullptr;
    sub.pDepthStencilAttachment = sig.ds != VK_FORMAT_UNDEFINED ? &dref : nullptr;
    // Explicit external dependencies: order this pass against earlier attachment writes / shader / transfer
    // work (and the swapchain acquire wait at COLOR_ATTACHMENT_OUTPUT), and make its attachment writes
    // visible to later sampling, loads and copies. The implicit defaults (TOP/BOTTOM, no access)
    // do not cover pass->pass LOAD chains or render-to-texture->sample.
    constexpr VkPipelineStageFlags kDsStages =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    VkSubpassDependency deps[2]{};
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT | kDsStages;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | kDsStages;
    deps[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | kDsStages;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT | kDsStages;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = static_cast<uint32_t>(ads.size());
    rpci.pAttachments = ads.data();
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = 2;
    rpci.pDependencies = deps;
    // Both regular render targets and swapchain targets use the render pass / framebuffer caches.
    // Swapchain framebuffers are purged from g_fb_cache in purge_swapchain_fb_cache_locked() before
    // swapchain recreation/teardown. A miss creates the object outside g_rp_fb_mtx; when another thread inserted the
    // same key meanwhile, its object is used and ours destroyed (nothing recorded it yet).
    // Key buffers are reused per thread (no heap allocation on a cache hit; a miss moves the key into the cache).
    thread_local std::vector<uint32_t> t_rp_key;
    thread_local std::vector<uint64_t> t_fb_key;
    std::vector<uint32_t>& rp_key = t_rp_key;
    rp_key.clear();
    rp_key.reserve(1 + n_color + ads.size() * 7);
    rp_key.push_back(n_color);
    for (uint32_t i = 0; i < n_color; ++i) rp_key.push_back(crefs[i].attachment);
    for (const auto& ad : ads) {
        rp_key.insert(rp_key.end(), {static_cast<uint32_t>(ad.format), static_cast<uint32_t>(ad.loadOp),
                                     static_cast<uint32_t>(ad.storeOp), static_cast<uint32_t>(ad.stencilLoadOp),
                                     static_cast<uint32_t>(ad.stencilStoreOp), static_cast<uint32_t>(ad.initialLayout),
                                     static_cast<uint32_t>(ad.finalLayout)});
    }
    VkRenderPass rp = VK_NULL_HANDLE;
    {
        std::lock_guard rp_lock(g_rp_fb_mtx);
        if (auto it = g_rp_cache.find(rp_key); it != g_rp_cache.end()) rp = it->second;
    }
    if (rp == VK_NULL_HANDLE) {
        if (vkCreateRenderPass(g_vk->device(), &rpci, nullptr, &rp) != VK_SUCCESS || rp == VK_NULL_HANDLE) {
            CYP_LOGW(kTag, "vkCreateRenderPass failed (%u colors, ds=%d): pass skipped", n_color, static_cast<int>(sig.ds));
            return enc;
        }
        VkRenderPass lost = VK_NULL_HANDLE;
        {
            std::lock_guard rp_lock(g_rp_fb_mtx);
            auto [it, inserted] = g_rp_cache.emplace(std::move(rp_key), rp);
            if (!inserted) {
                lost = rp;
                rp = it->second;
            }
        }
        if (lost != VK_NULL_HANDLE) {
            vkDestroyRenderPass(g_vk->device(), lost, nullptr);
        } else {
            g_stat_rp_created.fetch_add(1, std::memory_order_relaxed);
        }
    }

    std::vector<uint64_t>& fb_key = t_fb_key;
    fb_key.clear();
    fb_key.reserve(3 + views.size());
    fb_key.push_back(reinterpret_cast<uint64_t>(rp));
    fb_key.push_back(ext.width);
    fb_key.push_back(ext.height);
    for (VkImageView v : views) fb_key.push_back(reinterpret_cast<uint64_t>(v));
    enc->active_fb = VK_NULL_HANDLE;
    {
        std::lock_guard fb_lock(g_rp_fb_mtx);
        if (auto it = g_fb_cache.find(fb_key); it != g_fb_cache.end()) {
            enc->active_fb = it->second;
            g_stat_rp_cache_hits.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (enc->active_fb == VK_NULL_HANDLE) {
        VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbci.renderPass = rp;
        fbci.attachmentCount = static_cast<uint32_t>(views.size());
        fbci.pAttachments = views.data();
        fbci.width = ext.width;
        fbci.height = ext.height;
        fbci.layers = 1;
        if (vkCreateFramebuffer(g_vk->device(), &fbci, nullptr, &enc->active_fb) != VK_SUCCESS ||
            enc->active_fb == VK_NULL_HANDLE) {
            enc->active_fb = VK_NULL_HANDLE;
            CYP_LOGW(kTag, "vkCreateFramebuffer failed (%zu attachments, %ux%u): pass skipped", views.size(), ext.width,
                     ext.height);
            return enc;
        }
        VkFramebuffer lost = VK_NULL_HANDLE;
        {
            std::lock_guard fb_lock(g_rp_fb_mtx);
            auto [it, inserted] = g_fb_cache.emplace(std::move(fb_key), enc->active_fb);
            if (!inserted) {
                lost = enc->active_fb;
                enc->active_fb = it->second;
            }
        }
        if (lost != VK_NULL_HANDLE) {
            vkDestroyFramebuffer(g_vk->device(), lost, nullptr);
        } else {
            g_stat_fb_created.fetch_add(1, std::memory_order_relaxed);
        }
    }
    enc->active_render_pass = rp;
    enc->active_sig = sig;
    {
        uint64_t h = 1469598103934665603ULL ^ (static_cast<uint64_t>(ext.width) << 32 | ext.height);
        for (VkImageView v : views) h = (h ^ reinterpret_cast<uint64_t>(v)) * 1099511628211ULL;
        enc->att_hash = h;
        bool any_clear = false;
        uint64_t loads = 0, clears_n = 0, stores = 0;
        for (const auto& ad : ads) {
            const bool ld = ad.loadOp == VK_ATTACHMENT_LOAD_OP_LOAD || ad.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_LOAD;
            const bool cl = ad.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR || ad.stencilLoadOp == VK_ATTACHMENT_LOAD_OP_CLEAR;
            loads += ld;
            clears_n += cl;
            any_clear |= cl;
            stores += ad.storeOp == VK_ATTACHMENT_STORE_OP_STORE || ad.stencilStoreOp == VK_ATTACHMENT_STORE_OP_STORE;
        }
        g_stat_rp_begun.fetch_add(1, std::memory_order_relaxed);
        g_stat_rp_atts.fetch_add(ads.size(), std::memory_order_relaxed);
        g_stat_rp_att_load.fetch_add(loads, std::memory_order_relaxed);
        g_stat_rp_att_clear.fetch_add(clears_n, std::memory_order_relaxed);
        g_stat_rp_att_store.fetch_add(stores, std::memory_order_relaxed);
        if (cb->enc_since_rp == 0 && cb->last_rp_att_hash == h) {
            g_stat_rp_b2b_same.fetch_add(1, std::memory_order_relaxed);
            if (!any_clear) g_stat_rp_b2b_mergeable.fetch_add(1, std::memory_order_relaxed);
        }
        cb->enc_since_rp = 1;
    }
    for (size_t i = 0; i < att_tex.size(); ++i) set_layout(att_tex[i]->vk_img, ads[i].finalLayout);

    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = rp;
    rpbi.framebuffer = enc->active_fb;
    rpbi.renderArea = {{0, 0}, ext};
    rpbi.clearValueCount = static_cast<uint32_t>(clears.size());
    rpbi.pClearValues = clears.data();
    sync_test::full_barrier(cb->cmd, sync_test::kRpBegin);
    vkCmdBeginRenderPass(cb->cmd, &rpbi, parallel ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE);
    enc->in_render_pass = true;
    if (enc->probe_pass || bc_wanted(cb)) {
        // Attachment summary for the GPU breadcrumb of this pass (PSO tags are appended by setRenderPipelineState).
        // Read only by the breadcrumb / frame probe at endEncoding, so unprofiled passes skip it.
        char rt_desc[200];
        CypMTLTexture* t0 = !att_tex.empty() ? att_tex[0] : nullptr;
        CypMTLRenderPassColorAttachment* a0 = n_color && catts[0] ? catts[0] : dsa;
        std::snprintf(rt_desc, sizeof(rt_desc), "[rt id=0x%llx fmt=%d %ux%u mip=%u/%u layer=%u/%u load=%llu n=%u ds=%d]",
                      static_cast<unsigned long long>(t0 ? t0->gpu_id : 0), static_cast<int>(ads[0].format), ext.width,
                      ext.height, t0 ? t0->view_base_mip + static_cast<uint32_t>(a0 ? a0->level : 0) : 0,
                      t0 ? t0->vk_img.mip_levels : 0,
                      t0 ? t0->view_base_layer + static_cast<uint32_t>(a0 ? a0->slice : 0) : 0,
                      t0 ? t0->vk_img.array_layers : 0, static_cast<unsigned long long>(a0 ? a0->load_action : 0),
                      n_color, static_cast<int>(sig.ds));
        std::lock_guard tlock(g_trace_mtx);
        g_pass_trace[enc] = rt_desc;
    }

    // Flip viewport Y (Vulkan 1.1+ negative height) so Metal top-left NDC matches Vulkan.
    VkViewport vp{0.0f, static_cast<float>(ext.height), static_cast<float>(ext.width),
                  -static_cast<float>(ext.height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, ext};
    enc->cur_vp = vp;
    enc->cur_sc = sc;
    if (parallel) {
        // Only vkCmdExecuteCommands may follow in this subpass; sub-encoders set their own dynamic state.
        cb->raster_owner = nullptr;
        return enc;
    }
    vkCmdSetViewport(cb->cmd, 0, 1, &vp);
    vkCmdSetScissor(cb->cmd, 0, 1, &sc);
    cb->raster_owner = enc;
    return enc;
}
void* cb_render_encoder(CypMTLCommandBuffer* cb, objc::SEL, CypMTLRenderPassDescriptor* rpd) {
    return adopt_cb_transient(cb, static_cast<objc::ObjcObject*>(cb_render_encoder_impl(cb, rpd, false)));
}

void enc_set_pso(CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLRenderPipelineState* pso) {
    if (!enc || !enc->cmd_buf || !pso) return;
    enc->active_pso = pso;
    // The pass description (PSO list) is only read for GPU-profiled command buffers and frame-probe passes.
    const bool want_pass_desc = enc->probe_pass || bc_wanted(enc->cmd_buf);
    const bool new_trace = enc->cmd_buf->last_traced_pso.exchange(pso, std::memory_order_relaxed) != pso;
    if (new_trace || want_pass_desc) {
        const std::string tag = trace_fn_tag(pso->vertex_fn) + "+" + trace_fn_tag(pso->fragment_fn);
        if (new_trace) trace_cb(enc->cmd_buf, tag);
        if (want_pass_desc) {
            std::lock_guard lock(g_trace_mtx);
            const void* trace_key = (enc->parallel_child && enc->parallel_root) ? enc->parallel_root : enc;
            std::string& pt = g_pass_trace[trace_key];
            if (pt.size() < 1500 && pt.find(tag) == std::string::npos) pt += (pt.empty() ? "" : " ") + tag;
        }
    }
    VkPipeline target_pipe = resolve_pso_pipeline(enc, pso);
    // Same pipeline: already bound in rec->cmd if this encoder owns it, and re-bound by apply_raster_state_locked
    // when the encoder takes ownership back.
    if (target_pipe == enc->bound_pipeline && target_pipe != VK_NULL_HANDLE) return;
    enc->bound_pipeline = target_pipe;
    enc->vb_pipe_rebound = true;
    if (enc->in_render_pass && target_pipe != VK_NULL_HANDLE && enc->rec) {
        RecGuard rg(enc->rec);
        if (enc->rec->raster_owner == enc) {
            vkCmdBindPipeline(enc->rec->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, target_pipe);
        }
    }
}
void enc_set_viewport(CypMTLRenderCommandEncoder* enc, objc::SEL, MTLViewport vp) {
    if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE) return;
    float h = static_cast<float>(vp.height);
    VkViewport v{
        static_cast<float>(vp.originX),
        h > 0.0f ? static_cast<float>(vp.originY + vp.height) : static_cast<float>(vp.originY),
        static_cast<float>(vp.width),
        h > 0.0f ? -h : h,
        static_cast<float>(vp.znear),
        static_cast<float>(vp.zfar)};
    // cur_vp is always either recorded (this encoder owns rec) or recorded by apply_raster_state_locked when the
    // encoder takes ownership back, so an unchanged viewport needs neither the lock nor a command.
    if (std::memcmp(&enc->cur_vp, &v, sizeof(v)) == 0) return;
    enc->cur_vp = v;
    RecGuard rg(enc->rec);
    if (enc->rec->raster_owner == enc) {
        vkCmdSetViewport(enc->rec->cmd, 0, 1, &v);
    }
}
void enc_set_scissor(CypMTLRenderCommandEncoder* enc, objc::SEL, MTLScissorRect sr) {
    if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE) return;
    VkRect2D r{{static_cast<int32_t>(sr.x), static_cast<int32_t>(sr.y)},
               {static_cast<uint32_t>(sr.width), static_cast<uint32_t>(sr.height)}};
    if (std::memcmp(&enc->cur_sc, &r, sizeof(r)) == 0) return;  // see enc_set_viewport
    enc->cur_sc = r;
    RecGuard rg(enc->rec);
    if (enc->rec->raster_owner == enc) {
        vkCmdSetScissor(enc->rec->cmd, 0, 1, &r);
    }
}
// Records a vertex-stage buffer both as a device address (argument buffers / vertex pulling) and as
// VkBuffer + offset (fixed-function vertex input of PSOs with an MTLVertexDescriptor).
void enc_set_vertex_buffer(CypMTLRenderCommandEncoder* enc, CypMTLBuffer* buf, uint64_t off, uint64_t idx) {
    if (!enc || idx >= 32) return;
    uint64_t base = buf ? buf->vk_buf.device_address : 0;
    uint64_t bda = base ? (base + off) : 0;
    if (enc->vs_args.buffers[idx] != bda) {
        enc->vs_args.buffers[idx] = bda;
        if (stage_args_slot_in_table(idx)) enc->vs_args_dirty = true;
    }
    enc->vs_buf_base[idx] = base;
    enc->vb_buf[idx] = buf ? buf->vk_buf.buffer : VK_NULL_HANDLE;
    enc->vb_base_off[idx] = 0;
    enc->vb_off[idx] = off;
    enc->vb_stride[idx] = 0;
}
// attributeStride of the *:attributeStride: setters; MTLAttributeStrideStatic (UINT64_MAX) = the PSO's stride.
void enc_set_vertex_stride(CypMTLRenderCommandEncoder* enc, uint64_t stride, uint64_t idx) {
    if (!enc || idx >= 32) return;
    enc->vb_stride[idx] = (stride == UINT64_MAX) ? 0 : stride;
}

// Applies the encoder's depth/stencil/cull/winding/bias/blend-color state as dynamic state (caller holds
// g_vk_cmd_mtx). Every game pipeline declares the same dynamic set, so the state survives pipeline switches and
// is only re-sent when a setter changed it (each encoder starts dirty). A sub-encoder's secondary command buffer
// starts with no state at all (raster_owner == nullptr): its first draw sends everything.
void apply_raster_state_locked(CypMTLRenderCommandEncoder* enc) {
    EncoderRasterState& r = enc->raster;
    const bool owner_changed = (enc->rec->raster_owner != enc);
    if (owner_changed) {
        // Another encoder (or an internal pass) recorded into rec->cmd since: its buffer bindings replaced ours.
        enc->vb_cache_valid = false;
        enc->ib_cache_valid = false;
        VkCommandBuffer cmd = enc->rec->cmd;
        if (enc->bound_pipeline != VK_NULL_HANDLE) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, enc->bound_pipeline);
        }
        vkCmdSetViewport(cmd, 0, 1, &enc->cur_vp);
        vkCmdSetScissor(cmd, 0, 1, &enc->cur_sc);
    }
    if (!g_dyn_ds.ok || (!r.dirty && !owner_changed)) {
        enc->rec->raster_owner = enc;
        return;
    }
    r.dirty = false;
    enc->rec->raster_owner = enc;
    VkCommandBuffer cmd = enc->rec->cmd;
    const RtSignature& sig = enc->active_sig;
    const bool has_d = vk_format_has_depth(sig.ds);
    const bool has_s = vk_format_has_stencil(sig.ds);
    const DepthStencilValues& ds = r.ds;
    // Metal always runs the depth test (Always + no write == off); Vulkan only writes depth with the test on.
    const bool depth_test = has_d && (ds.depth_cmp != 7 || ds.depth_write);
    g_dyn_ds.depth_test(cmd, depth_test ? VK_TRUE : VK_FALSE);
    g_dyn_ds.depth_write(cmd, (has_d && ds.depth_write) ? VK_TRUE : VK_FALSE);
    g_dyn_ds.depth_cmp(cmd, static_cast<VkCompareOp>(ds.depth_cmp & 7));
    g_dyn_ds.depth_bounds(cmd, VK_FALSE);
    const bool stencil = has_s && (ds.front.active() || ds.back.active());
    g_dyn_ds.stencil_test(cmd, stencil ? VK_TRUE : VK_FALSE);
    auto face = [&](VkStencilFaceFlags f, const StencilFace& s, uint32_t ref) {
        g_dyn_ds.stencil_op(cmd, f, static_cast<VkStencilOp>(s.fail), static_cast<VkStencilOp>(s.pass),
                            static_cast<VkStencilOp>(s.depth_fail), static_cast<VkCompareOp>(s.cmp));
        vkCmdSetStencilCompareMask(cmd, f, s.read_mask);
        vkCmdSetStencilWriteMask(cmd, f, s.write_mask);
        vkCmdSetStencilReference(cmd, f, ref);
    };
    face(VK_STENCIL_FACE_FRONT_BIT, ds.front, r.stencil_ref_front);
    face(VK_STENCIL_FACE_BACK_BIT, ds.back, r.stencil_ref_back);
    // MTLCullMode None/Front/Back; MTLWinding Clockwise/CounterClockwise. Facing is evaluated in window
    // coordinates on both APIs and the flipped viewport keeps Metal's window positions, so they map 1:1.
    g_dyn_ds.cull(cmd, r.cull == 1 ? VK_CULL_MODE_FRONT_BIT : (r.cull == 2 ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE));
    g_dyn_ds.front_face(cmd, r.winding == 1 ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);
    const bool bias = has_d && (r.bias != 0.0f || r.bias_slope != 0.0f);
    g_dyn_ds.depth_bias_enable(cmd, bias ? VK_TRUE : VK_FALSE);
    vkCmdSetDepthBias(cmd, r.bias, g_vk->depth_bias_clamp_enabled() ? r.bias_clamp : 0.0f, r.bias_slope);
    vkCmdSetBlendConstants(cmd, r.blend_color);
    if (r.depth_clip_mode == 1) g_depth_clamp_states.fetch_add(1, std::memory_order_relaxed);
    if (g_dyn_ds.depth_clamp_enable) {
        const bool clamp = r.depth_clip_mode == 1 && g_depth_clamp_allowed.load(std::memory_order_relaxed);
        g_dyn_ds.depth_clamp_enable(cmd, clamp ? VK_TRUE : VK_FALSE);
    }
}

// Binds the vertex buffers the active PSO's vertex input reads (caller holds g_vk_cmd_mtx). Bindings without a
// buffer get the zero-filled null buffer, so a missing setVertexBuffer: reads zeros instead of faulting.
void bind_vertex_buffers_locked(CypMTLRenderCommandEncoder* enc) {
    const VertexInputState* vi = enc->active_pso ? enc->active_pso->vertex_input : nullptr;
    if (!vi || vi->bindings.empty()) return;
    // With VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE every binding's stride comes from the bind call.
    const bool dyn = vi->dyn_stride_mask != 0 && g_pfn_bind_vb2;
    // Binding a pipeline whose stride is static disturbs the dynamic stride state, so with dynamic strides the
    // cached bindings only hold while no other pipeline was bound in between.
    if (!enc->vb_cache_valid || (dyn && enc->vb_pipe_rebound)) {
        for (uint32_t i = 0; i < 32; ++i) enc->vb_last_buf[i] = VK_NULL_HANDLE;
        enc->vb_cache_valid = true;
    }
    enc->vb_pipe_rebound = false;
    constexpr VkDeviceSize kVbStrideStatic = ~VkDeviceSize{0};
    // Bindings (< 32) whose buffer, offset or stride differs from what this encoder last bound. They go to the
    // driver in runs of consecutive indices after the loop instead of one call each: Turnip rewrites the base and
    // size registers of every binding up to the highest bound one on each call (tu_CmdBindVertexBuffers2), so a
    // mesh with four streams wrote that block four times per draw.
    uint32_t changed = 0;
    for (const auto& b : vi->bindings) {
        VkBuffer vb = VK_NULL_HANDLE;
        VkDeviceSize vo = 0;
        if (b.binding < 32 && b.binding != kZeroVertexBinding) {
            vb = enc->vb_buf[b.binding];
            vo = enc->vb_off[b.binding];
        }
        if (vb == VK_NULL_HANDLE) {
            if (b.binding != kZeroVertexBinding) {
                static std::atomic<uint32_t> s_warn{0};
                if (s_warn.fetch_add(1, std::memory_order_relaxed) < 8) {
                    CYP_LOGW(kTag, "Draw with vertex descriptor: no vertex buffer at index %u (vs=%s), binding zeros",
                             b.binding, fn_name_or(enc->active_pso->vertex_fn, "?"));
                }
            }
            vb = g_null_buf.buffer;
            vo = 0;
        }
        if (vb == VK_NULL_HANDLE) continue;
        const bool cacheable = b.binding < 32;
        if (!dyn) {
            if (cacheable && enc->vb_last_buf[b.binding] == vb && enc->vb_last_off[b.binding] == vo &&
                enc->vb_last_stride[b.binding] == kVbStrideStatic) {
                continue;
            }
            if (cacheable) {
                enc->vb_last_buf[b.binding] = vb;
                enc->vb_last_off[b.binding] = vo;
                enc->vb_last_stride[b.binding] = kVbStrideStatic;
                changed |= 1u << b.binding;
            } else {
                vkCmdBindVertexBuffers(enc->rec->cmd, b.binding, 1, &vb, &vo);
            }
            continue;
        }
        VkDeviceSize stride = b.stride;
        if (b.binding < 32 && (vi->dyn_stride_mask & (1u << b.binding))) {
            stride = (vb == g_null_buf.buffer) ? 0 : enc->vb_stride[b.binding];
            if (stride == 0 && vb != g_null_buf.buffer) {
                static std::atomic<uint32_t> s_warn{0};
                if (s_warn.fetch_add(1, std::memory_order_relaxed) < 8) {
                    CYP_LOGW(kTag, "Draw with dynamic vertex stride: buffer %u bound without attributeStride (vs=%s), "
                             "stride 0", b.binding, fn_name_or(enc->active_pso->vertex_fn, "?"));
                }
            }
        }
        if (cacheable && enc->vb_last_buf[b.binding] == vb && enc->vb_last_off[b.binding] == vo &&
            enc->vb_last_stride[b.binding] == stride) {
            continue;
        }
        if (cacheable) {
            enc->vb_last_buf[b.binding] = vb;
            enc->vb_last_off[b.binding] = vo;
            enc->vb_last_stride[b.binding] = stride;
            changed |= 1u << b.binding;
        } else {
            g_pfn_bind_vb2(enc->rec->cmd, b.binding, 1, &vb, &vo, nullptr, &stride);
        }
    }
    // One call per run of consecutive changed bindings, straight from the cache arrays just updated.
    if (changed) {
        g_stat_vb_bindings.fetch_add(static_cast<uint64_t>(__builtin_popcount(changed)), std::memory_order_relaxed);
    }
    while (changed) {
        g_stat_vb_calls.fetch_add(1, std::memory_order_relaxed);
        const uint32_t first = static_cast<uint32_t>(__builtin_ctz(changed));
        const uint32_t rest = ~(changed >> first);  // 0 only when all 32 bindings changed
        const uint32_t n = rest ? static_cast<uint32_t>(__builtin_ctz(rest)) : 32u;
        if (dyn) {
            g_pfn_bind_vb2(enc->rec->cmd, first, n, &enc->vb_last_buf[first], &enc->vb_last_off[first], nullptr,
                           &enc->vb_last_stride[first]);
        } else {
            vkCmdBindVertexBuffers(enc->rec->cmd, first, n, &enc->vb_last_buf[first], &enc->vb_last_off[first]);
        }
        changed &= ~((n >= 32 ? ~0u : ((1u << n) - 1u)) << first);
    }
}

// Binds the index buffer unless this encoder already bound the same one (caller holds g_vk_cmd_mtx; call after
// apply_raster_state_locked, which drops the cache when another encoder recorded into rec->cmd).
void bind_index_buffer_locked(CypMTLRenderCommandEncoder* enc, VkBuffer buf, VkDeviceSize off, VkIndexType type) {
    if (enc->ib_cache_valid && enc->ib_last_buf == buf && enc->ib_last_off == off && enc->ib_last_type == type) return;
    vkCmdBindIndexBuffer(enc->rec->cmd, buf, off, type);
    enc->ib_cache_valid = true;
    enc->ib_last_buf = buf;
    enc->ib_last_off = off;
    enc->ib_last_type = type;
}

void resolve_draw_push_constants(CypMTLRenderCommandEncoder* enc, PushConstantsData& pc) {
    if (enc->vs_args_dirty || enc->vs_args_bda == 0) {
        enc->vs_args_bda = alloc_stage_args(&enc->vs_args);
        enc->vs_args_dirty = false;
    }
    if (enc->fs_args_dirty || enc->fs_args_bda == 0) {
        enc->fs_args_bda = alloc_stage_args(&enc->fs_args);
        enc->fs_args_dirty = false;
    }
    pc.vs_args_bda = enc->vs_args_bda;
    pc.fs_args_bda = enc->fs_args_bda;
    std::memcpy(pc.bufs_a, enc->vs_args.buffers, sizeof(pc.bufs_a));
    std::memcpy(pc.bufs_b, enc->fs_args.buffers, sizeof(pc.bufs_b));
}

void bind_graphics_push_and_desc_locked(CypMTLCommandBuffer* cb, const PushConstantsData& pc) {
    vkCmdPushConstants(cb->cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
    if (!cb->graphics_desc_bound) {
        vkCmdBindDescriptorSets(cb->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                g_shared_pipeline_layout, 0, 1, &g_bindless_set, 0, nullptr);
        cb->graphics_desc_bound = true;
    }
}

// Vertices drawn by skinned vertex shaders (spirv_vs_skinned) against all others, by kind of pass: G-buffer (depth
// and three or more colour targets), depth-only (shadows, depth prepass) and the rest. Counted per encoder and added
// once per pass; one log line every 10 s with per-frame averages. It tells whether skinning the characters once per
// frame and reusing the result in the later passes could pay: only the vertices of the second and later passes of a
// mesh would be saved.
namespace skin_stats {
std::atomic<uint64_t> g_skin_v[3], g_static_v[3], g_skin_d[3];
inline void count_draw(CypMTLRenderCommandEncoder* enc, uint64_t verts) {
    const CypMTLFunction* vs = enc->active_pso ? enc->active_pso->vertex_fn : nullptr;
    if (vs && vs->skinned) {
        enc->skin_verts += verts;
        ++enc->skin_draws;
    } else {
        enc->static_verts += verts;
    }
}
inline void add_pass(const CypMTLRenderCommandEncoder* enc) {
    const int k = enc->pass_kind < 3 ? enc->pass_kind : 0;
    if (enc->skin_verts) g_skin_v[k].fetch_add(enc->skin_verts, std::memory_order_relaxed);
    if (enc->static_verts) g_static_v[k].fetch_add(enc->static_verts, std::memory_order_relaxed);
    if (enc->skin_draws) g_skin_d[k].fetch_add(enc->skin_draws, std::memory_order_relaxed);
}
// Called from the present path under its statistics lock, once per game frame (generated frames are not counted).
void maybe_log(int64_t now_ns, uint64_t present_count) {
    static int64_t s_last_ns = 0;
    static uint64_t s_last_frames = 0;
    if (s_last_ns == 0) {
        s_last_ns = now_ns;
        s_last_frames = present_count;
        return;
    }
    if (now_ns - s_last_ns < 10'000'000'000LL) return;
    const double frames = static_cast<double>(std::max<uint64_t>(1, present_count - s_last_frames));
    uint64_t sv[3], st[3], sd[3];
    for (int k = 0; k < 3; ++k) {
        sv[k] = g_skin_v[k].exchange(0, std::memory_order_relaxed);
        st[k] = g_static_v[k].exchange(0, std::memory_order_relaxed);
        sd[k] = g_skin_d[k].exchange(0, std::memory_order_relaxed);
    }
    const double secs = static_cast<double>(now_ns - s_last_ns) / 1e9;
    s_last_ns = now_ns;
    s_last_frames = present_count;
    CYP_LOGI(kTag, "Skinning %.1fs, per game frame: skinned vertices G-buffer %.0fk (%.0f draws), depth-only %.0fk "
             "(%.0f draws), other %.0fk (%.0f draws); static vertices G-buffer %.0fk, depth-only %.0fk, other %.0fk",
             secs, sv[1] / frames / 1e3, sd[1] / frames, sv[2] / frames / 1e3, sd[2] / frames, sv[0] / frames / 1e3,
             sd[0] / frames, st[1] / frames / 1e3, st[2] / frames / 1e3, st[0] / frames / 1e3);
}
}  // namespace skin_stats

// Why Turnip turns LRZ writes off in the G-buffer pass (log 184010: "incompatible stencil writes based on depth test
// in s/r chain or secondary" from about draw 743 of ~1500). tu_lrz.cc keeps LRZ writes on in a render pass with
// depth-dependent stencil writes only while every depth-writing draw "tags" stencil: compare ALWAYS, pass REPLACE,
// depth-fail KEEP on BOTH faces, one write mask for the whole pass (tu_lrz_track_stencil_tag_state, merged across
// secondaries by tu_lrz_merge_stencil_tag_state_at_rp_boundary). Classes per draw, with the same rules
// (tu6_update_simplified_stencil_state, tu6_stencil_written_based_on_depth_test):
//   0 no depth write, no depth-dependent stencil write (neutral)
//   1 depth write without a depth-dependent stencil write (makes a pass with tags incompatible)
//   2 tag on both faces
//   3 tag on the front face only, back faces culled (or the reverse): the culled face's ops cannot matter, so
//     copying the tag onto it would keep LRZ writes without changing any result
//   4 any other depth-dependent stencil write
// One line every 10 s: G-buffer draws per game frame by class, and G-buffer passes with tags, how many of them
// lose LRZ writes, and how many would keep them if class 3 were tagged on both faces.
namespace lrz_stats {
std::atomic<uint64_t> g_cls[5], g_passes, g_tag_passes, g_off_passes, g_fixable_passes, g_mixed_mask_passes;
inline bool face_dep(const StencilFace& f) {
    if ((f.write_mask & 0xFFu) == 0 || (f.fail == 0 && f.depth_fail == 0 && f.pass == 0)) return false;
    if (f.cmp == 7) return f.depth_fail != 0 || f.pass != 0;  // ALWAYS
    if (f.cmp == 0) return f.fail != 0;                       // NEVER
    return true;
}
inline bool face_tag(const StencilFace& f) {
    return f.cmp == 7 && f.pass == 2 /* REPLACE */ && f.depth_fail == 0 && (f.write_mask & 0xFFu) != 0;
}
inline void count_draw(CypMTLRenderCommandEncoder* enc) {
    if (!vk_format_has_stencil(enc->active_sig.ds)) return;
    const EncoderRasterState& r = enc->raster;
    const DepthStencilValues& ds = r.ds;
    const bool depth_write = vk_format_has_depth(enc->active_sig.ds) && ds.depth_write && ds.depth_cmp != 0;
    const bool test = ds.front.active() || ds.back.active();
    const bool dep = test && (face_dep(ds.front) || face_dep(ds.back));
    uint32_t cls = 0;
    uint8_t mask = 0;
    if (!dep) {
        cls = depth_write ? 1 : 0;
    } else if (face_tag(ds.front) && face_tag(ds.back) &&
               (ds.front.write_mask & 0xFFu) == (ds.back.write_mask & 0xFFu)) {
        cls = 2;
        mask = static_cast<uint8_t>(ds.front.write_mask);
    } else if ((face_tag(ds.front) && r.cull == 2 /* MTLCullModeBack */) ||
               (face_tag(ds.back) && r.cull == 1 /* MTLCullModeFront */)) {
        cls = 3;
        mask = static_cast<uint8_t>(face_tag(ds.front) ? ds.front.write_mask : ds.back.write_mask);
    } else {
        cls = 4;
    }
    ++enc->lrz_cls[cls];
    if (mask != 0) {
        if (enc->lrz_tag_mask == 0) enc->lrz_tag_mask = mask;
        else if (enc->lrz_tag_mask != mask) enc->lrz_mask_mixed = true;
    }
}
inline void merge(CypMTLRenderCommandEncoder* root, const CypMTLRenderCommandEncoder* sub) {
    for (int k = 0; k < 5; ++k) root->lrz_cls[k] += sub->lrz_cls[k];
    root->lrz_mask_mixed = root->lrz_mask_mixed || sub->lrz_mask_mixed;
    if (sub->lrz_tag_mask != 0) {
        if (root->lrz_tag_mask == 0) root->lrz_tag_mask = sub->lrz_tag_mask;
        else if (root->lrz_tag_mask != sub->lrz_tag_mask) root->lrz_mask_mixed = true;
    }
}
inline void add_pass(const CypMTLRenderCommandEncoder* enc) {
    if (enc->pass_kind != 1) return;
    for (int k = 0; k < 5; ++k) {
        if (enc->lrz_cls[k]) g_cls[k].fetch_add(enc->lrz_cls[k], std::memory_order_relaxed);
    }
    g_passes.fetch_add(1, std::memory_order_relaxed);
    const bool tags = enc->lrz_cls[2] + enc->lrz_cls[3] + enc->lrz_cls[4] != 0;
    if (!tags) return;
    g_tag_passes.fetch_add(1, std::memory_order_relaxed);
    if (enc->lrz_mask_mixed) g_mixed_mask_passes.fetch_add(1, std::memory_order_relaxed);
    const bool off_now = enc->lrz_cls[1] != 0 || enc->lrz_cls[3] != 0 || enc->lrz_cls[4] != 0 || enc->lrz_mask_mixed;
    const bool off_fixed = enc->lrz_cls[1] != 0 || enc->lrz_cls[4] != 0 || enc->lrz_mask_mixed;
    if (off_now) g_off_passes.fetch_add(1, std::memory_order_relaxed);
    if (off_now && !off_fixed) g_fixable_passes.fetch_add(1, std::memory_order_relaxed);
}
void maybe_log(int64_t now_ns, uint64_t present_count) {
    static int64_t s_last_ns = 0;
    static uint64_t s_last_frames = 0;
    if (s_last_ns == 0) {
        s_last_ns = now_ns;
        s_last_frames = present_count;
        return;
    }
    if (now_ns - s_last_ns < 10'000'000'000LL) return;
    const double frames = static_cast<double>(std::max<uint64_t>(1, present_count - s_last_frames));
    uint64_t c[5];
    for (int k = 0; k < 5; ++k) c[k] = g_cls[k].exchange(0, std::memory_order_relaxed);
    const uint64_t passes = g_passes.exchange(0, std::memory_order_relaxed);
    const uint64_t tag = g_tag_passes.exchange(0, std::memory_order_relaxed);
    const uint64_t off = g_off_passes.exchange(0, std::memory_order_relaxed);
    const uint64_t fix = g_fixable_passes.exchange(0, std::memory_order_relaxed);
    const uint64_t mixed = g_mixed_mask_passes.exchange(0, std::memory_order_relaxed);
    const double secs = static_cast<double>(now_ns - s_last_ns) / 1e9;
    s_last_ns = now_ns;
    s_last_frames = present_count;
    if (passes == 0) return;
    CYP_LOGI(kTag, "LRZ stencil %.1fs, G-buffer draws per game frame: no depth write %.0f, depth write without "
             "stencil tag %.0f, tag on both faces %.0f, tag on the front face only with back faces culled %.0f, other "
             "depth-dependent stencil %.0f | G-buffer passes %llu: %llu with stencil tags, %llu of them lose LRZ "
             "writes (%llu would keep them with the front tag copied to the culled face, %llu mix write masks)",
             secs, c[0] / frames, c[1] / frames, c[2] / frames, c[3] / frames, c[4] / frames,
             static_cast<unsigned long long>(passes), static_cast<unsigned long long>(tag),
             static_cast<unsigned long long>(off), static_cast<unsigned long long>(fix),
             static_cast<unsigned long long>(mixed));
}
}  // namespace lrz_stats

// Compute threadgroup-size statistics (docs/optimization-audit-8.md, item 1): Adreno 825 executes 64-lane waves
// (minSubgroupSize = maxSubgroupSize = 64), so a workgroup of < 64 threads (e.g. 32, one Metal SIMD-group) occupies a
// full 64-lane wave with half its lanes idle. Counts dispatches (direct + indirect), groups and threads per game frame
// by threads-per-threadgroup bucket every 10 s, to see whether sub-64 workgroups are worth 2-groups-per-wave packing.
namespace cs_tg_stats {
enum Bucket : uint32_t {
    kB1_16 = 0,
    kB17_31 = 1,
    kB32 = 2,
    kB33_63 = 3,
    kB64 = 4,
    kB65_128 = 5,
    kB129_256 = 6,
    kB257_512 = 7,
    kB513Plus = 8,
    kBuckets = 9
};
constexpr const char* kLabels[kBuckets] = {"<=16", "17..31", "32", "33..63", "64", "65..128", "129..256", "257..512", ">512"};
std::atomic<uint64_t> g_direct[kBuckets], g_indirect[kBuckets], g_groups[kBuckets], g_threads[kBuckets], g_waves[kBuckets];

inline uint64_t tg_threads(MTLSize tg) {
    return std::max<uint64_t>(1, tg.width) * std::max<uint64_t>(1, tg.height) * std::max<uint64_t>(1, tg.depth);
}
inline uint32_t bucket_of(uint64_t t) {
    if (t <= 16) return kB1_16;
    if (t < 32) return kB17_31;
    if (t == 32) return kB32;
    if (t < 64) return kB33_63;
    if (t == 64) return kB64;
    if (t <= 128) return kB65_128;
    if (t <= 256) return kB129_256;
    if (t <= 512) return kB257_512;
    return kB513Plus;
}
inline void count_direct(uint32_t gx, uint32_t gy, uint32_t gz, MTLSize tg) {
    const uint64_t t = tg_threads(tg);
    const uint64_t grp = static_cast<uint64_t>(gx) * gy * gz;
    const uint32_t b = bucket_of(t);
    g_direct[b].fetch_add(1, std::memory_order_relaxed);
    g_groups[b].fetch_add(grp, std::memory_order_relaxed);
    g_threads[b].fetch_add(grp * t, std::memory_order_relaxed);
    g_waves[b].fetch_add(grp * ((t + 63) / 64), std::memory_order_relaxed);
}
inline void count_indirect(MTLSize tg) {
    const uint32_t b = bucket_of(tg_threads(tg));
    g_indirect[b].fetch_add(1, std::memory_order_relaxed);
}
void maybe_log(int64_t now_ns, uint64_t present_count) {
    static int64_t s_last_ns = 0;
    static uint64_t s_last_frames = 0;
    if (s_last_ns == 0) {
        s_last_ns = now_ns;
        s_last_frames = present_count;
        return;
    }
    if (now_ns - s_last_ns < 10'000'000'000LL) return;
    const double frames = static_cast<double>(std::max<uint64_t>(1, present_count - s_last_frames));
    uint64_t dir[kBuckets], ind[kBuckets], grp[kBuckets], thr[kBuckets], wav[kBuckets];
    uint64_t tot_dir = 0, tot_ind = 0, tot_grp = 0, tot_thr = 0, tot_wav = 0;
    uint64_t sub64_dir = 0, sub64_ind = 0, sub64_grp = 0, sub64_thr = 0;
    for (uint32_t b = 0; b < kBuckets; ++b) {
        dir[b] = g_direct[b].exchange(0, std::memory_order_relaxed);
        ind[b] = g_indirect[b].exchange(0, std::memory_order_relaxed);
        grp[b] = g_groups[b].exchange(0, std::memory_order_relaxed);
        thr[b] = g_threads[b].exchange(0, std::memory_order_relaxed);
        wav[b] = g_waves[b].exchange(0, std::memory_order_relaxed);
        tot_dir += dir[b];
        tot_ind += ind[b];
        tot_grp += grp[b];
        tot_thr += thr[b];
        tot_wav += wav[b];
        if (b < kB64) {
            sub64_dir += dir[b];
            sub64_ind += ind[b];
            sub64_grp += grp[b];
            sub64_thr += thr[b];
        }
    }
    const double secs = static_cast<double>(now_ns - s_last_ns) / 1e9;
    s_last_ns = now_ns;
    s_last_frames = present_count;
    if (tot_dir + tot_ind == 0) return;
    std::string by_size;
    for (uint32_t b = 0; b < kBuckets; ++b) {
        if (dir[b] == 0 && ind[b] == 0) continue;
        char item[128];
        std::snprintf(item, sizeof(item), "%s%s: %.1f+%.1f disp, %.0f grp, %.1fk thr",
                      by_size.empty() ? "" : " | ", kLabels[b], dir[b] / frames, ind[b] / frames,
                      grp[b] / frames, thr[b] / frames / 1e3);
        by_size += item;
    }
    const uint64_t wave_lanes = tot_wav * 64;
    const double idle_pct = wave_lanes > tot_thr ? 100.0 * static_cast<double>(wave_lanes - tot_thr) / static_cast<double>(wave_lanes) : 0.0;
    CYP_LOGI(kTag, "Compute threadgroups %.1fs, per frame: dispatches %.1f (%.1f direct, %.1f indirect), direct groups %.1fk, "
             "threads %.0fk, waves64 %.1fk (idle wave lanes %.1f%%; tg<64: %.1f+%.1f disp, %.0f grp, %.1fk thr) | "
             "by tg size (direct+indirect/f, direct grp/f, thr/f): %s",
             secs, (tot_dir + tot_ind) / frames, tot_dir / frames, tot_ind / frames, tot_grp / frames / 1e3,
             tot_thr / frames / 1e3, tot_wav / frames / 1e3, idle_pct, sub64_dir / frames, sub64_ind / frames,
             sub64_grp / frames, sub64_thr / frames / 1e3, by_size.c_str());
}
}  // namespace cs_tg_stats

void enc_draw_primitives_impl(
    CypMTLRenderCommandEncoder* enc,
    uint64_t prim,
    uint64_t vstart,
    uint64_t vcount,
    uint64_t inst_count,
    uint64_t base_inst) {
    if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE || !enc->in_render_pass) return;
    VkPipeline pipe = enc->bound_pipeline ? enc->bound_pipeline : (enc->active_pso ? enc->active_pso->pipeline : VK_NULL_HANDLE);
    if (pipe == VK_NULL_HANDLE) return;
    bool ready = ensure_bindless_infra();
    PushConstantsData pc{};
    if (ready) {
        resolve_draw_push_constants(enc, pc);
    }
    probe_log_draw(enc, "draw");
    {
        RecGuard rg(enc->rec);
        if (ready) {
            bind_graphics_push_and_desc_locked(enc->rec, pc);
        }
        if (!cmd_set_primitive_type(enc->rec, prim, enc->active_pso && !enc->active_pso->rasterization_enabled)) return;
        apply_raster_state_locked(enc);
        bind_vertex_buffers_locked(enc);
        vkCmdDraw(enc->rec->cmd, static_cast<uint32_t>(vcount),
                  static_cast<uint32_t>(std::max<uint64_t>(1, inst_count)),
                  static_cast<uint32_t>(vstart), static_cast<uint32_t>(base_inst));
    }
    ++enc->prof_draws;  // added to g_total_draw_count when the pass ends (enc_end_encoding)
    enc->prof_verts += vcount * std::max<uint64_t>(1, inst_count);
    skin_stats::count_draw(enc, vcount * std::max<uint64_t>(1, inst_count));
    lrz_stats::count_draw(enc);
    if (enc->is_swapchain_pass) {
        g_swap_draw_count.fetch_add(1, std::memory_order_relaxed);
        uint64_t sdc = g_swap_draw_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (sdc <= 5) {
            auto* vsf = enc->active_pso ? enc->active_pso->vertex_fn : nullptr;
            auto* fsf = enc->active_pso ? enc->active_pso->fragment_fn : nullptr;
            CYP_LOGI(kTag, "SWAP Draw #%llu: drawPrimitives vcount=%llu inst=%llu vs=%s(%zu)%s fs=%s(%zu)%s",
                     static_cast<unsigned long long>(sdc), static_cast<unsigned long long>(vcount),
                     static_cast<unsigned long long>(inst_count),
                     fn_name_or(vsf, "stub"), fn_words(vsf), fn_tag(vsf),
                     fn_name_or(fsf, "stub"), fn_words(fsf), fn_tag(fsf));
        }
    }
    // Only the first five draws of the run are logged: after that the counter is only read (a write per draw from
    // every recording thread kept its cache line moving between cores).
    const uint64_t dc = g_draw_log_count.load(std::memory_order_relaxed) < 5
                            ? g_draw_log_count.fetch_add(1, std::memory_order_relaxed) + 1
                            : UINT64_MAX;
    if (dc <= 5) {
        CYP_LOGI(kTag, "Draw #%llu: drawPrimitives prim=%llu vstart=%llu vcount=%llu inst=%llu swap=%d",
                 static_cast<unsigned long long>(dc), static_cast<unsigned long long>(prim),
                 static_cast<unsigned long long>(vstart),
                 static_cast<unsigned long long>(vcount), static_cast<unsigned long long>(inst_count),
                 enc->is_swapchain_pass ? 1 : 0);
    }
}
void enc_draw_primitives(CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t prim, uint64_t vstart, uint64_t vcount) {
    enc_draw_primitives_impl(enc, prim, vstart, vcount, 1, 0);
}
void enc_draw_indexed_impl(
    CypMTLRenderCommandEncoder* enc,
    uint64_t prim,
    uint64_t idx_count,
    uint64_t idx_type,
    CypMTLBuffer* idx_buf,
    uint64_t idx_off,
    uint64_t inst_count,
    int64_t base_vertex,
    uint64_t base_inst) {
    if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE || !enc->in_render_pass ||
        !idx_buf || idx_buf->vk_buf.buffer == VK_NULL_HANDLE) return;
    VkPipeline pipe = enc->bound_pipeline ? enc->bound_pipeline : (enc->active_pso ? enc->active_pso->pipeline : VK_NULL_HANDLE);
    if (pipe == VK_NULL_HANDLE) return;
    bool ready = ensure_bindless_infra();
    PushConstantsData pc{};
    if (ready) {
        resolve_draw_push_constants(enc, pc);
    }
    VkIndexType vk_it = (idx_type == 0) ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    probe_log_draw(enc, "drawIndexed");
    {
        RecGuard rg(enc->rec);
        if (ready) {
            bind_graphics_push_and_desc_locked(enc->rec, pc);
        }
        if (!cmd_set_primitive_type(enc->rec, prim, enc->active_pso && !enc->active_pso->rasterization_enabled)) return;
        apply_raster_state_locked(enc);
        bind_index_buffer_locked(enc, idx_buf->vk_buf.buffer, idx_off, vk_it);
        bind_vertex_buffers_locked(enc);
        vkCmdDrawIndexed(enc->rec->cmd, static_cast<uint32_t>(idx_count),
                         static_cast<uint32_t>(std::max<uint64_t>(1, inst_count)),
                         0, static_cast<int32_t>(base_vertex), static_cast<uint32_t>(base_inst));
    }
    ++enc->prof_draws;  // added to g_total_draw_count when the pass ends (enc_end_encoding)
    enc->prof_verts += idx_count * std::max<uint64_t>(1, inst_count);
    skin_stats::count_draw(enc, idx_count * std::max<uint64_t>(1, inst_count));
    lrz_stats::count_draw(enc);
    if (enc->is_swapchain_pass) {
        g_swap_draw_count.fetch_add(1, std::memory_order_relaxed);
        uint64_t sdc = g_swap_draw_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (sdc <= 5) {
            auto* vsf = enc->active_pso ? enc->active_pso->vertex_fn : nullptr;
            auto* fsf = enc->active_pso ? enc->active_pso->fragment_fn : nullptr;
            CYP_LOGI(kTag, "SWAP Draw #%llu: drawIndexed count=%llu vs=%s(%zu)%s fs=%s(%zu)%s",
                     static_cast<unsigned long long>(sdc), static_cast<unsigned long long>(idx_count),
                     fn_name_or(vsf, "stub"), fn_words(vsf), fn_tag(vsf),
                     fn_name_or(fsf, "stub"), fn_words(fsf), fn_tag(fsf));
        }
    }
    // Only the first five draws of the run are logged: after that the counter is only read (a write per draw from
    // every recording thread kept its cache line moving between cores).
    const uint64_t dc = g_draw_log_count.load(std::memory_order_relaxed) < 5
                            ? g_draw_log_count.fetch_add(1, std::memory_order_relaxed) + 1
                            : UINT64_MAX;
    if (dc <= 5) {
        CYP_LOGI(kTag, "Draw #%llu: drawIndexedPrimitives count=%llu type=%s inst=%llu swap=%d",
                 static_cast<unsigned long long>(dc), static_cast<unsigned long long>(idx_count),
                 (idx_type == 0) ? "u16" : "u32", static_cast<unsigned long long>(inst_count),
                 enc->is_swapchain_pass ? 1 : 0);
    }
}
void enc_end_encoding(CypMTLRenderCommandEncoder* enc, objc::SEL) {
    if (enc && enc->cmd_buf && enc->in_render_pass) {
        std::string pass_desc;
        {
            std::lock_guard lock(g_trace_mtx);
            auto it = g_pass_trace.find(enc);
            if (it != g_pass_trace.end()) {
                pass_desc = std::move(it->second);
                g_pass_trace.erase(it);
            }
        }
        if (enc->parallel_child) {
            // Close the sub-encoder's secondary command buffer in shared recording mode (its own pool); draw/vert
            // totals are folded into parallel_root when the parallel encoder ends.
            if (enc->rec && enc->rec != enc->cmd_buf) {
                RecGuard rg(enc->rec);
                if (enc->rec->cmd != VK_NULL_HANDLE && !enc->rec->committed) {
                    vkEndCommandBuffer(enc->rec->cmd);
                    enc->rec->committed = true;  // "recording ended"
                }
            }
        } else {
            // Run-wide draw counter (HUD, frame probe): one add per pass instead of one per draw. A parallel
            // encoder's root carries the draws of its sub-encoders (added above when each of them ended).
            g_total_draw_count.fetch_add(enc->prof_draws, std::memory_order_relaxed);
            skin_stats::add_pass(enc);
            lrz_stats::add_pass(enc);
        }
        // A frame-probe pass records into the probe's shared readback state (exclusive mode); any other pass only
        // touches its own command buffer and ends in recording mode.
        auto end_pass = [&]() {
            vkCmdEndRenderPass(enc->cmd_buf->cmd);
            sync_test::full_barrier(enc->cmd_buf->cmd, sync_test::kRpEnd);
            enc->cmd_buf->enc_since_rp = 0;
            enc->cmd_buf->last_rp_att_hash = enc->att_hash;
            if (bc_wanted(enc->cmd_buf)) {
                if (g_bc_forensic) {
                    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                    vkCmdPipelineBarrier(enc->cmd_buf->cmd, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                }
                {
                    // Draw / vertex counts for the GPU profile, after the attachment signature (skipped by the key).
                    char st[64];
                    std::snprintf(st, sizeof(st), " {d=%u v=%llu}", enc->prof_draws,
                                  static_cast<unsigned long long>(enc->prof_verts));
                    const size_t rb = pass_desc.find(']');
                    pass_desc.insert(rb == std::string::npos ? pass_desc.size() : rb + 1, st);
                }
                breadcrumb(enc->cmd_buf, enc->cmd_buf->cmd,
                           "render pass: " + (pass_desc.empty() ? std::string("(no draws)") : pass_desc));
            }
            if (enc->probe_pass) {
                // After the pass: every attachment; for the swapchain pass also the textures it samples.
                const std::string pd = pass_desc.size() > 400 ? pass_desc.substr(0, 400) + "..." : pass_desc;
                for (uint32_t i = 0; i < enc->probe_n; ++i) {
                    char d[64];
                    std::snprintf(d, sizeof(d), "pass#%u att%u AFTER draws=%u ", enc->probe_pass, i, enc->prof_draws);
                    frame_probe::record(enc->cmd_buf, enc->probe_tex[i], enc->probe_mip[i], enc->probe_layer[i],
                                        d + (pd.empty() ? std::string("(no draws)") : pd));
                }
                if (enc->is_swapchain_pass) {
                    CYP_LOGI(kTag, "PROBE pass#%u is the swapchain pass: fs texture ids [0..3] = 0x%x 0x%x 0x%x 0x%x "
                             "(bindless slots; objects %p %p %p %p) | %s", enc->probe_pass,
                             enc->fs_args.textures[0] + 0x10000001u, enc->fs_args.textures[1] + 0x10000001u,
                             enc->fs_args.textures[2] + 0x10000001u, enc->fs_args.textures[3] + 0x10000001u,
                             static_cast<void*>(enc->fs_tex_obj[0]), static_cast<void*>(enc->fs_tex_obj[1]),
                             static_cast<void*>(enc->fs_tex_obj[2]), static_cast<void*>(enc->fs_tex_obj[3]), pd.c_str());
                    for (uint32_t i = 0; i < 4; ++i) {
                        CypMTLTexture* t = enc->fs_tex_obj[i];
                        if (!t) continue;
                        char d[64];
                        std::snprintf(d, sizeof(d), "pass#%u SCREEN INPUT fs texture %u ", enc->probe_pass, i);
                        frame_probe::record(enc->cmd_buf, t, t->view_base_mip, t->view_base_layer, d + pd);
                    }
                }
            }
        };
        if (!enc->parallel_child && enc->cmd_buf->cmd != VK_NULL_HANDLE) {
            if (enc->probe_pass) {
                std::lock_guard lock(g_vk_cmd_mtx);
                end_pass();
            } else {
                RecGuard rg(enc->cmd_buf);
                end_pass();
            }
        }
        enc->in_render_pass = false;
    }
}

void* cb_compute_encoder(CypMTLCommandBuffer* cb, objc::SEL) {
    auto* enc = static_cast<CypMTLComputeCommandEncoder*>(objc::alloc_object(g_cls_compute_enc, sizeof(CypMTLComputeCommandEncoder)));
    enc->cmd_buf = cb;
    if (cb) ++cb->enc_since_rp;  // render pass statistics
    return adopt_cb_transient(cb, enc);
}
void cenc_set_pso(CypMTLComputeCommandEncoder* enc, objc::SEL, CypMTLComputePipelineState* pso) {
    if (!enc || !enc->cmd_buf || !pso) return;
    enc->active_pso = pso;  // the pipeline variant is bound at dispatch time (depends on threadgroup size)
}
// Compute-stage bindings. The next dispatch uploads a new copy of the StageArgs table only when a slot the shaders
// read from it changed (stage_args_slot_in_table): buffers 0..7 reach them through the push constants.
inline void cenc_set_buffer_slot(CypMTLComputeCommandEncoder* enc, uint64_t idx, uint64_t bda) {
    if (enc->cs_args.buffers[idx] == bda) return;
    enc->cs_args.buffers[idx] = bda;
    if (stage_args_slot_in_table(idx)) enc->cs_args_dirty = true;
}
inline void cenc_set_table_word(CypMTLComputeCommandEncoder* enc, uint32_t& word, uint32_t value) {
    if (word == value) return;
    word = value;
    enc->cs_args_dirty = true;
}

// Common prologue for all dispatch forms: binds the variant for `tg`, uploads StageArgs (with the
// given dispatchThreads grid, zero = no clip) and orders the dispatch against earlier work.
// Takes g_vk_cmd_mtx internally; the caller re-locks it to record the dispatch itself.
bool cenc_prepare_dispatch(CypMTLComputeCommandEncoder* enc, MTLSize tg, const uint32_t grid[3], PushConstantsData& pc,
                           bool indirect = false) {
    static std::atomic<uint32_t> s_drop_warn{0};
    if (!enc || !enc->cmd_buf || enc->cmd_buf->cmd == VK_NULL_HANDLE || !enc->active_pso) {
        if (s_drop_warn.fetch_add(1, std::memory_order_relaxed) < 32) {
            CYP_LOGE(kTag, "Dispatch DROPPED at frame %llu: %s", static_cast<unsigned long long>(g_present_count.load()),
                     !enc ? "no encoder" : !enc->cmd_buf || enc->cmd_buf->cmd == VK_NULL_HANDLE ? "no command buffer"
                                                                                           : "no compute pipeline state set");
        }
        return false;
    }
    if (!ensure_bindless_infra()) return false;
    if (enc->cmd_buf->last_traced_pso.exchange(enc->active_pso, std::memory_order_relaxed) != enc->active_pso) {
        trace_cb(enc->cmd_buf, trace_fn_tag(enc->active_pso->fn));
    }
    VkPipeline pipe = compute_variant(enc->active_pso, tg);
    if (pipe == VK_NULL_HANDLE) {
        if (s_drop_warn.fetch_add(1, std::memory_order_relaxed) < 32) {
            CYP_LOGE(kTag, "Dispatch DROPPED at frame %llu: no pipeline for %s tg=%llux%llux%llu",
                     static_cast<unsigned long long>(g_present_count.load()), trace_fn_tag(enc->active_pso->fn).c_str(),
                     static_cast<unsigned long long>(tg.width), static_cast<unsigned long long>(tg.height),
                     static_cast<unsigned long long>(tg.depth));
        }
        return false;
    }
    const uint32_t grid_size[4] = {grid[0], grid[1], grid[2], 0};
    if (std::memcmp(enc->cs_args.grid_size, grid_size, sizeof(grid_size)) != 0) {
        std::memcpy(enc->cs_args.grid_size, grid_size, sizeof(grid_size));
        enc->cs_args_dirty = true;
    }
    pc = PushConstantsData{};
    if (enc->cs_args_dirty || enc->cs_args_bda == 0) {
        enc->cs_args_bda = alloc_stage_args(&enc->cs_args);
        // A failed ring allocation hands out the null buffer: the next dispatch tries again.
        enc->cs_args_dirty = enc->cs_args_bda == g_null_bda;
    }
    pc.cs_args_bda = enc->cs_args_bda;
    if (pc.cs_args_bda == 0) return false;
    std::memcpy(pc.bufs_a, enc->cs_args.buffers, sizeof(pc.bufs_a));
    g_total_dispatch_count.fetch_add(1, std::memory_order_relaxed);
    if (frame_probe::active()) {
        // Distinct shader tags of this encoder's dispatches, for its frame-probe snapshot at endEncoding.
        const std::string tag = trace_fn_tag(enc->active_pso->fn);
        char gs[48];
        std::snprintf(gs, sizeof(gs), "[%ux%u]", grid[0], grid[1]);
        if (!std::strstr(enc->probe_tags, tag.c_str())) {
            const size_t used = std::strlen(enc->probe_tags);
            std::snprintf(enc->probe_tags + used, sizeof(enc->probe_tags) - used, "%s%s%s", used ? " " : "",
                          tag.c_str(), gs);
        }
        if (enc->probe_ndisp++ == 0) enc->probe_cs = frame_probe::next_pass();
        CYP_LOGI(kTag, "PROBEBIND f=%llu cs#%u dispatch %u %s grid=%ux%ux%u tg=%llux%llux%llu textures:%s",
                 static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)), enc->probe_cs,
                 enc->probe_ndisp, tag.c_str(), grid[0], grid[1], grid[2], static_cast<unsigned long long>(tg.width),
                 static_cast<unsigned long long>(tg.height), static_cast<unsigned long long>(tg.depth),
                 frame_probe::bound_textures(enc->cs_args).c_str());
    }
    RecGuard rg(enc->cmd_buf);
    // A blit encoder that was never ended may have left an uploaded image in TRANSFER_DST: the dispatch may sample it.
    upload_run_close_locked(enc->cmd_buf);
    VkCommandBuffer cmd = enc->cmd_buf->cmd;
    if (enc->bound_pipeline != pipe) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        enc->bound_pipeline = pipe;
    }
    vkCmdPushConstants(cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
    if (!enc->cmd_buf->compute_desc_bound) {
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_shared_pipeline_layout, 0, 1, &g_bindless_set, 0, nullptr);
        enc->cmd_buf->compute_desc_bound = true;
    }
    // A ray tracing pipeline also reads the set of top-level structures; with none built there is nothing to trace
    // and the dispatch is dropped (reported once).
    if (enc->active_pso->rt_linked && !rt::bind_top_level_locked(cmd)) return false;
    // Metal serial compute encoders see all prior writes (transfers, render passes, earlier dispatches).
    // When the previous command of this VkCommandBuffer is a dispatch (its post-dispatch barrier is still pending,
    // see flush_compute_writes_locked), only compute -> compute ordering is needed. Indirect-argument visibility is
    // requested only by indirect dispatches: Turnip turns INDIRECT_COMMAND_READ (a CP read) after shader writes into
    // a UCHE clean to memory, which compute -> compute reads (both through UCHE) do not need.
    //
    // On Turnip the compute -> compute barrier is a wait for idle whatever its access masks say (tu_flush_for_stage:
    // source and destination are the same stage), about 150 a frame in the open world. It is required whenever this
    // dispatch reads or overwrites what the previous one wrote, and which dispatches do is not known here. Measured
    // in 0.1.128 with an experiment that dropped 94 of 148 of them per frame: GPU time moved by at most 0.5 ms of
    // 78 (docs/optimization-audit-3.md), so there is nothing to gain from tracking dispatch dependencies.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    VkPipelineStageFlags src_stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    if (!enc->cmd_buf->compute_finish_pending) {
        src_stages |= VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT;
        mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    } else if (enc->cmd_buf->xfer_pending) {
        // Deferred blit copies (xfer_begin_locked) are only ordered before the compute stage by the first dispatch's
        // barrier: a later indirect dispatch may read arguments one of them wrote.
        src_stages |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    VkPipelineStageFlags dst_stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    if (indirect) {
        dst_stages |= VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT;
        mb.dstAccessMask |= VK_ACCESS_INDIRECT_COMMAND_READ_BIT;
    }
    sync_test::full_barrier(cmd, sync_test::kDispatch);
    vkCmdPipelineBarrier(cmd, src_stages, dst_stages, 0, 1, &mb, 0, nullptr, 0, nullptr);
    count_barrier(enc->cmd_buf->compute_finish_pending ? kBarDispatchCc : kBarDispatchFull);
    return true;
}

// Makes compute writes visible to everything that may follow (draws, copies, indirect args).
void cenc_finish_dispatch(VkCommandBuffer cmd) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
    count_barrier(kBarComputeFinish);
}

// Game dispatches do not end with cenc_finish_dispatch: its broad destination (indirect arguments, the host, copies)
// costs a UCHE clean on Turnip after every dispatch, while a serial compute encoder's next dispatch only needs
// compute -> compute ordering (cenc_prepare_dispatch). A dispatch marks the command buffer instead, and the full
// barrier is recorded once before the next non-compute command: at the compute encoder's endEncoding, and (in case
// an encoder was never ended) when a render / blit encoder starts and at commit. Blit-encoder buffer copies are
// deferred the same way (xfer_pending, xfer_begin_locked); when both are pending one barrier covers them.
// Caller holds g_vk_cmd_mtx (or the target's RecGuard).
//
// It also closes an open run of texture uploads (upload_run_close_locked): every command that is not another upload
// into the same image comes through here first, or through the two other places that close it (the blit encoder's
// endEncoding and cenc_prepare_dispatch).

// Ends the command buffer's run of buffer -> texture uploads: the image returns to its home layout. One transition
// for the whole run (0.1.102 and earlier: one after every upload; log 221611 had 40 uploads a frame, 30 of them into
// the image of the upload before). Caller holds g_vk_cmd_mtx or the target's RecGuard.
void upload_run_close_locked(CypMTLCommandBuffer* cb) {
    if (!cb || cb->upload_image == VK_NULL_HANDLE) return;
    if (cb->cmd != VK_NULL_HANDLE) {
        cmd_transition_image(cb->cmd, cb->upload_image, VK_IMAGE_ASPECT_COLOR_BIT, cb->upload_mips, cb->upload_layers,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cb->upload_home);
        g_stat_layout_site[kLaySiteUpload].fetch_add(1, std::memory_order_relaxed);
    }
    cb->upload_image = VK_NULL_HANDLE;
    cb->upload_n = 0;
}

void flush_compute_writes_locked(CypMTLCommandBuffer* cb) {
    upload_run_close_locked(cb);
    if (!cb || (!cb->compute_finish_pending && !cb->xfer_pending)) return;
    const bool compute = cb->compute_finish_pending, xfer = cb->xfer_pending;
    cb->compute_finish_pending = false;
    cb->xfer_pending = false;
    cb->xfer_n = 0;
    if (cb->cmd == VK_NULL_HANDLE) return;
    if (!xfer) {
        cenc_finish_dispatch(cb->cmd);
        return;
    }
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | (compute ? VK_ACCESS_SHADER_WRITE_BIT : 0);
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | (compute ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT : 0),
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
    count_barrier(kBarComputeFinish);
}

// Before a blit-encoder buffer copy / fill that reads GPU addresses [rd_b, rd_e) and writes [wr_b, wr_e) (empty
// range: begin == end). Metal orders the commands of a blit encoder; Vulkan transfers may overlap unless a barrier
// separates them, which is only needed when this copy reads what an earlier one of the run wrote, or writes what an
// earlier one read or wrote. The first copy of a run waits for all earlier work (everything -> transfer); the
// barrier that makes the run's writes visible to later non-transfer work is recorded by flush_compute_writes_locked.
// Callers that record other transfer work (image copies, mipmaps) flush first. Caller holds g_vk_cmd_mtx.
void xfer_begin_locked(CypMTLCommandBuffer* cb, uint64_t rd_b, uint64_t rd_e, uint64_t wr_b, uint64_t wr_e) {
    constexpr uint8_t kSlots = static_cast<uint8_t>(sizeof(cb->xfer_ranges) / sizeof(cb->xfer_ranges[0]));
    sync_test::full_barrier(cb->cmd, sync_test::kBlit);
    if (!cb->xfer_pending) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        count_barrier(kBarXferIn);
        cb->xfer_pending = true;
        cb->xfer_n = 0;
    } else {
        bool hazard = cb->xfer_n + 2 > kSlots;
        for (uint8_t i = 0; i < cb->xfer_n && !hazard; ++i) {
            const auto& r = cb->xfer_ranges[i];
            if (wr_b < wr_e && wr_b < r.end && r.begin < wr_e) hazard = true;               // WAW / WAR
            if (r.write && rd_b < rd_e && rd_b < r.end && r.begin < rd_e) hazard = true;  // RAW
        }
        if (hazard) {
            VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
            mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                                 nullptr, 0, nullptr);
            count_barrier(kBarXferBetween);
            cb->xfer_n = 0;
        } else {
            g_xfer_barriers_skipped.fetch_add(1, std::memory_order_relaxed);
        }
    }
    if (rd_b < rd_e) cb->xfer_ranges[cb->xfer_n++] = {rd_b, rd_e, false};
    if (wr_b < wr_e) cb->xfer_ranges[cb->xfer_n++] = {wr_b, wr_e, true};
}

// GPU address range of `size` bytes at `off` in a buffer; unknown address -> the whole address space (conflicts with
// everything).
void xfer_range(const vk::VkAllocatedBuffer& b, uint64_t off, uint64_t size, uint64_t& begin, uint64_t& end) {
    if (b.device_address == 0) {
        begin = 0;
        end = ~0ULL;
        return;
    }
    begin = b.device_address + off;
    end = begin + size;
}

std::atomic<uint64_t> g_dispatch_log_count{0};

// Frame probe: descriptor-table textures of the first draws of every probed pass (fullscreen passes have one
// draw: these lines show what an upscale / post / swapchain pass reads).
void probe_log_draw(CypMTLRenderCommandEncoder* enc, const char* what) {
    if (enc && enc->active_pso && enc->probe_pass && enc->probe_draws < 2 && frame_probe::active() &&
        (enc->is_swapchain_pass || (enc->probe_tex[0] && enc->probe_tex[0]->vk_img.width >= 480))) {
        ++enc->probe_draws;
        CYP_LOGI(kTag, "PROBEBIND f=%llu pass#%u %s %u %s+%s%s fs textures:%s | vs textures:%s",
                 static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)), enc->probe_pass, what,
                 enc->probe_draws, trace_fn_tag(enc->active_pso->vertex_fn).c_str(),
                 trace_fn_tag(enc->active_pso->fragment_fn).c_str(), enc->is_swapchain_pass ? " (swapchain pass)" : "",
                 frame_probe::bound_textures(enc->fs_args).c_str(), frame_probe::bound_textures(enc->vs_args).c_str());
    }
}

// Movie diagnostics: uploads of Bink-plane-sized regions (1920x1080/1088 luma, 960x540/544 chroma) with a digest of
// their first rows, to tell "never uploaded" from "uploaded but black/constant" from "uploaded but not drawn".
void log_video_sized_upload(const char* how, const CypMTLTexture* t, uint64_t w, uint64_t h, const uint8_t* src,
                            uint64_t bpr) {
    const bool luma = w == 1920 && (h == 1080 || h == 1088);
    const bool chroma = w == 960 && (h == 540 || h == 544);
    if (!luma && !chroma) return;
    static std::atomic<uint32_t> s_n{0};
    const uint32_t n = s_n.fetch_add(1, std::memory_order_relaxed);
    if (n >= 24 && n % 300 != 0) return;
    uint32_t dig = 2166136261u;
    uint32_t nonzero = 0;
    if (src && bpr) {
        for (uint64_t r = 0; r < 4; ++r) {
            const uint64_t row = (h / 2 + r) * bpr;  // middle rows: the top of a movie frame is often black
            for (uint64_t x = 0; x < std::min<uint64_t>(bpr, w); x += 3) {
                dig = (dig ^ src[row + x]) * 16777619u;
                nonzero += src[row + x] != 0;
            }
        }
    }
    CYP_LOGI(kTag, "VIDEO upload #%u frame=%llu %s -> tex id=0x%llx %s %llux%llu bpr=%llu mid-row digest=%08x nonzero=%u",
             n, static_cast<unsigned long long>(g_present_count.load()), how, static_cast<unsigned long long>(t->gpu_id),
             mtl_pixel_format_name(t->mtl_pixel_format), static_cast<unsigned long long>(w),
             static_cast<unsigned long long>(h), static_cast<unsigned long long>(bpr), dig, nonzero);
}

// Ends the current primary VkCommandBuffer on `cb` (must be outside a render pass, caller holds
// g_vk_cmd_mtx) and starts a fresh one so cb_commit can submit heavy compute dispatches as separate
// queue submissions without tripping Adreno's per-IB 2s hangcheck (TDR).
// Runs under RecGuard(cb) (shared mode): the fresh buffer comes from cb's own pool.
void split_cmd_buf_after_heavy_compute_locked(CypMTLCommandBuffer* cb) {
    if (!cb || cb->cmd == VK_NULL_HANDLE || !g_vk || g_vk->device() == VK_NULL_HANDLE || cb->pool == VK_NULL_HANDLE) {
        return;
    }
    VkCommandBuffer fresh = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = cb->pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(g_vk->device(), &cbai, &fresh) != VK_SUCCESS || fresh == VK_NULL_HANDLE) {
        return;
    }
    upload_run_close_locked(cb);  // an uploaded image returns to its home layout inside the chunk that moved it
    vkEndCommandBuffer(cb->cmd);
    {
        std::lock_guard hlock(g_cmd_handles_mtx);
        g_cmd_handles[cb].prior_cmds.push_back(cb->cmd);
    }
    cb->cmd = fresh;
    cb->raster_owner = nullptr;
    cb->graphics_desc_bound = false;
    cb->compute_desc_bound = false;
    cb->cur_prim_topology = -1;
    cb->cur_prim_restart = -1;
    cb->compute_finish_pending = false;  // the full barrier below orders the ended chunk before everything
    cb->xfer_pending = false;
    cb->xfer_n = 0;

    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cb->cmd, &bi);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
    vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb,
                         0, nullptr, 0, nullptr);
    count_barrier(kBarCbStart);
}

// Inspects cs:53f4e96f7f11's scene-light constant buffer (top_ab slot 0 entry 6, +16 = numLights).
// Returns false if numLights is corrupted (>= 0x80000000), which would wrap `tid + 64 < numLights`.
bool check_surfel_gi_dispatch(const CypMTLComputeCommandEncoder* enc, uint32_t gx, uint32_t gy, uint32_t gz) {
    if (!enc || !enc->active_pso || !enc->active_pso->fn) return true;
    static constexpr uint8_t kSurfelGiHash6[6] = {0x53, 0xf4, 0xe9, 0x6f, 0x7f, 0x11};
    if (std::memcmp(enc->active_pso->fn->meta.hash.data(), kSurfelGiHash6, sizeof(kSurfelGiHash6)) != 0) return true;
    const uint64_t top = enc->cs_args.buffers[2];
    uint64_t cb_table = 0, cbuf7 = 0, words12_16 = 0;
    const bool ok = top && read_gpu_qword(top, cb_table) && cb_table &&
                    read_gpu_qword(cb_table + 6 * 24, cbuf7) && cbuf7 &&
                    read_gpu_qword(cbuf7 + 12, words12_16);
    const uint32_t probe_off = static_cast<uint32_t>(words12_16 & 0xFFFFFFFFu);
    const uint32_t num_lights = static_cast<uint32_t>(words12_16 >> 32);
    static std::atomic<uint32_t> s_logs{0};
    if (!ok || num_lights > 16384u ||
        (g_debug_opts.perf_diagnostics && s_logs.fetch_add(1, std::memory_order_relaxed) < 8)) {
        CYP_LOGI(kTag, "53F4DIAG frame=%llu groups=%ux%ux%u ok=%d cbuf=0x%llx probeOff=%u numLights=%u (0x%x)",
                 static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)),
                 gx, gy, gz, ok ? 1 : 0, static_cast<unsigned long long>(cbuf7), probe_off, num_lights, num_lights);
    }
    if (top) {
        uint64_t t24 = 0, tex_id = ~0ULL;
        if (read_gpu_qword(top + 24, t24) && t24 && read_gpu_qword(t24 + 10 * 24 + 8, tex_id)) {
            g_53f4_last_tex_id.store(tex_id, std::memory_order_relaxed);
        }
    }
    // 53F4SLOT: verbose slot/buffer dump only when diagnostics are enabled.
    static std::atomic<uint32_t> s_slot_logs{0};
    if (g_debug_opts.perf_diagnostics && top && s_slot_logs.fetch_add(1, std::memory_order_relaxed) < 24) {
        auto q = [](uint64_t a) {
            uint64_t v = 0;
            return (a && read_gpu_qword(a, v)) ? v : ~0ULL;
        };
        const uint64_t t24 = q(top + 24), t56 = q(top + 56), t8 = q(top + 8), t40 = q(top + 40);
        const uint64_t tex_id = t24 != ~0ULL ? q(t24 + 10 * 24 + 8) : ~0ULL;
        const uint64_t smp_id = t56 != ~0ULL ? q(t56 + 1 * 24) : ~0ULL;
        g_53f4_last_tex_id.store(tex_id, std::memory_order_relaxed);
        SlotDiag sd{};
        SamplerDiag smd{};
        bool have_sd = false, have_smd = false;
        {
            std::lock_guard lock(g_bindless_mtx);
            if (tex_id != ~0ULL) {
                if (const SlotDiag* d = slot_diag_locked(tex_id)) {
                    sd = *d;
                    have_sd = true;
                }
            }
            if (smp_id != ~0ULL) {
                if (const SamplerDiag* d = sampler_diag_locked(smp_id)) {
                    smd = *d;
                    have_smd = true;
                }
            }
        }
        static const char* kState[] = {"never-registered", "live", "RELEASED-by-game", "reset-to-fallback"};
        CYP_LOGI(kTag,
                 "53F4SLOT frame=%llu shadow tex id=0x%llx slot=%lld %s gen=%u vk_fmt=%u mtl_fmt=%u type=%u %ux%u "
                 "layers=%u mips=%u depth_view=%u live@%llu released@%llu | sampler id=0x%llx used=%u cmp_twin=%u "
                 "compareFn=%u addr=%u/%u/%u border=%u filter=%u/%u/%u aniso=%u",
                 static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)),
                 static_cast<unsigned long long>(tex_id),
                 tex_id != ~0ULL ? static_cast<long long>(tex_id) - 0x10000001LL : -1LL,
                 have_sd ? kState[sd.state & 3] : "OUT-OF-TABLE", sd.generation, sd.vk_fmt, sd.mtl_fmt, sd.tex_type,
                 sd.w, sd.h, sd.layers, sd.mips, sd.depth_view, static_cast<unsigned long long>(sd.live_frame),
                 static_cast<unsigned long long>(sd.released_frame), static_cast<unsigned long long>(smp_id),
                 have_smd ? smd.used : 0, smd.cmp_twin, smd.compare_fn, smd.s_addr, smd.t_addr, smd.r_addr, smd.border,
                 smd.min_filter, smd.mag_filter, smd.mip_filter, smd.aniso);
        auto desc_buf = [&](uint64_t table, uint32_t entry) {
            const uint64_t a = table != ~0ULL ? q(table + entry * 24) : ~0ULL;
            char b[48];
            std::snprintf(b, sizeof(b), "0x%llx=", static_cast<unsigned long long>(a));
            return std::string(b) + (a == ~0ULL ? std::string("unreadable") : a == 0 ? std::string("null")
                                                                              : describe_gpu_address(a));
        };
        CYP_LOGI(kTag, "53F4SLOT   buffers: t8[1]=%s t8[3]=%s t8[4]=%s t40[0]=%s t40[2]=%s",
                 desc_buf(t8, 1).c_str(), desc_buf(t8, 3).c_str(), desc_buf(t8, 4).c_str(), desc_buf(t40, 0).c_str(),
                 desc_buf(t40, 2).c_str());
    }
    if (ok && num_lights >= 0x80000000u) {
        CYP_LOGE(kTag, "cs:53f4e96f7f11 has corrupted numLights=%u (0x%x) at 0x%llx+16; skipping dispatch to avoid GPU hang",
                 num_lights, num_lights, static_cast<unsigned long long>(cbuf7));
        return false;
    }
    return true;
}

// dispatchThreadgroups:threadsPerThreadgroup:
void cenc_dispatch(CypMTLComputeCommandEncoder* enc, objc::SEL, MTLSize groups, MTLSize tg) {
    uint32_t gx = static_cast<uint32_t>(std::max<uint64_t>(1, groups.width));
    uint32_t gy = static_cast<uint32_t>(std::max<uint64_t>(1, groups.height));
    uint32_t gz = static_cast<uint32_t>(std::max<uint64_t>(1, groups.depth));
    if (!check_surfel_gi_dispatch(enc, gx, gy, gz)) return;
    static const uint32_t no_grid[3] = {0, 0, 0};
    PushConstantsData pc{};
    if (!cenc_prepare_dispatch(enc, tg, no_grid, pc)) return;
    cs_tg_stats::count_direct(gx, gy, gz, tg);
    RecGuard rg(enc->cmd_buf);
    vkCmdDispatch(enc->cmd_buf->cmd, gx, gy, gz);
    enc->cmd_buf->compute_finish_pending = true;
    if (g_bc_forensic) flush_compute_writes_locked(enc->cmd_buf);  // forensic breadcrumbs read results right away
    if (bc_wanted(enc->cmd_buf)) {
        breadcrumb(enc->cmd_buf, enc->cmd_buf->cmd, "dispatch " + trace_fn_tag(enc->active_pso->fn) + " groups=" + std::to_string(gx) + "x" +
                                          std::to_string(gy) + "x" + std::to_string(gz) + " tg=" + std::to_string(tg.width) + "x" +
                                          std::to_string(tg.height) + "x" + std::to_string(tg.depth));
    }
    if (static_cast<uint64_t>(gx) * gy * gz >= kHeavyDispatchGroups) {
        ++enc->cmd_buf->heavy_dispatches;  // read by split_heavy_compute_update when the command buffer completes
        if (g_split_heavy_compute.load(std::memory_order_relaxed)) {
            split_cmd_buf_after_heavy_compute_locked(enc->cmd_buf);
            enc->bound_pipeline = VK_NULL_HANDLE;
        }
    }
    if (g_dispatch_log_count.fetch_add(1, std::memory_order_relaxed) < 10) {
        CYP_LOGI(kTag, "Dispatch groups=%ux%ux%u tg=%llux%llux%llu fn=%s", gx, gy, gz,
                 static_cast<unsigned long long>(tg.width), static_cast<unsigned long long>(tg.height),
                 static_cast<unsigned long long>(tg.depth),
                 enc->active_pso->fn ? enc->active_pso->fn->meta.name.c_str() : "?");
    }
}

// dispatchThreads:threadsPerThreadgroup: (non-uniform grid; the shader clips threads >= grid).
void cenc_dispatch_threads(CypMTLComputeCommandEncoder* enc, objc::SEL, MTLSize threads, MTLSize tg) {
    if (threads.width == 0 || threads.height == 0 || threads.depth == 0) return;
    const uint32_t grid[3] = {static_cast<uint32_t>(threads.width), static_cast<uint32_t>(threads.height),
                              static_cast<uint32_t>(threads.depth)};
    PushConstantsData pc{};
    if (!cenc_prepare_dispatch(enc, tg, grid, pc)) return;
    auto groups_for = [](uint64_t n, uint64_t t) {
        t = std::max<uint64_t>(1, t);
        return static_cast<uint32_t>(std::max<uint64_t>(1, (n + t - 1) / t));
    };
    uint32_t gx = groups_for(threads.width, tg.width);
    uint32_t gy = groups_for(threads.height, tg.height);
    uint32_t gz = groups_for(threads.depth, tg.depth);
    cs_tg_stats::count_direct(gx, gy, gz, tg);
    RecGuard rg(enc->cmd_buf);
    vkCmdDispatch(enc->cmd_buf->cmd, gx, gy, gz);
    enc->cmd_buf->compute_finish_pending = true;
    if (g_bc_forensic) flush_compute_writes_locked(enc->cmd_buf);
    if (bc_wanted(enc->cmd_buf)) {
        breadcrumb(enc->cmd_buf, enc->cmd_buf->cmd, "dispatchThreads " + trace_fn_tag(enc->active_pso->fn) + " grid=" + std::to_string(grid[0]) +
                                          "x" + std::to_string(grid[1]) + "x" + std::to_string(grid[2]) + " groups=" +
                                          std::to_string(gx) + "x" + std::to_string(gy) + "x" + std::to_string(gz) +
                                          " tg=" + std::to_string(tg.width) + "x" + std::to_string(tg.height) + "x" +
                                          std::to_string(tg.depth));
    }
    if (static_cast<uint64_t>(gx) * gy * gz >= kHeavyDispatchGroups) {
        ++enc->cmd_buf->heavy_dispatches;  // read by split_heavy_compute_update when the command buffer completes
        if (g_split_heavy_compute.load(std::memory_order_relaxed)) {
            split_cmd_buf_after_heavy_compute_locked(enc->cmd_buf);
            enc->bound_pipeline = VK_NULL_HANDLE;
        }
    }
    if (g_dispatch_log_count.fetch_add(1, std::memory_order_relaxed) < 10) {
        CYP_LOGI(kTag, "DispatchThreads %ux%ux%u -> groups=%ux%ux%u tg=%llux%llux%llu fn=%s", grid[0], grid[1], grid[2],
                 gx, gy, gz, static_cast<unsigned long long>(tg.width), static_cast<unsigned long long>(tg.height),
                 static_cast<unsigned long long>(tg.depth),
                 enc->active_pso->fn ? enc->active_pso->fn->meta.name.c_str() : "?");
    }
}
void cenc_end_encoding(CypMTLComputeCommandEncoder* enc, objc::SEL) {
    if (!enc || !enc->cmd_buf) return;
    if (enc->probe_ndisp == 0) {  // only this command buffer: recording mode
        RecGuard rg(enc->cmd_buf);
        flush_compute_writes_locked(enc->cmd_buf);
        return;
    }
    std::lock_guard lock(g_vk_cmd_mtx);  // frame probe snapshot: shared probe state
    flush_compute_writes_locked(enc->cmd_buf);
    frame_probe::after_compute(enc->cmd_buf, enc->probe_cs, enc->probe_tags, enc->probe_ndisp);
    enc->probe_ndisp = 0;
    enc->probe_cs = 0;
    enc->probe_tags[0] = '\0';
}

// Present brightness probe (performance diagnostics): metal_runtime_flash_probe.inl
#include "metal_runtime_flash_probe.inl"

void cb_present_drawable(CypMTLCommandBuffer* cb, objc::SEL, CypCAMetalDrawable* drw) {
    if (!cb || !drw) return;
    std::lock_guard lock(g_vk_cmd_mtx);
    if (cb->pending_present && cb->pending_present != drw) g_stat_present_replaced.fetch_add(1, std::memory_order_relaxed);
    cb->pending_present = drw;
    cb_queue_present(cb, drw);
    CypMTLTexture* tex = drw->texture;
    if (drw->composite) {
        // The composite copy (recorded at commit) is this drawable's only swapchain write.
        if (!drw->acquire_taken && drw->acquire_sem != VK_NULL_HANDLE) {
            if (cb->acquire_sem == VK_NULL_HANDLE) {
                cb->acquire_sem = drw->acquire_sem;
                drw->acquire_taken = true;
            } else {
                CYP_LOGW(kTag, "presentDrawable: cmdbuf %p already waits on another acquire semaphore (image %u)",
                         static_cast<void*>(cb), drw->image_index);
            }
        }
        return;
    }
    // Only take the acquire semaphore if no earlier command buffer already waited on it.
    if (tex && tex->pending_acquire_sem != VK_NULL_HANDLE) {
        if (cb->acquire_sem == VK_NULL_HANDLE) {
            cb->acquire_sem = tex->pending_acquire_sem;
            tex->pending_acquire_sem = VK_NULL_HANDLE;
        } else if (cb->acquire_sem != tex->pending_acquire_sem) {
            CYP_LOGW(kTag, "presentDrawable: cmdbuf %p already waits on another acquire semaphore (image %u)",
                     static_cast<void*>(cb), drw->image_index);
        }
    }
}
// Present of a committed command buffer, run after g_vk_cmd_mtx is released (vkQueuePresentKHR can block in the
// Android BufferQueue, and the frame pacing / statistics logging that follows reads /proc).
// The drawable's fields are copied under the lock: the completion thread may release the drawable meanwhile.
struct PendingPresent {
    bool active = false;
    uint32_t image_index = 0;
    uint64_t swap_gen = 0;
    VkSemaphore wait_sem = VK_NULL_HANDLE;  // render_done_sem: destroyed only after the present call (see below)
    uint64_t submit_seq = 0;
    // Frame generation: swapchain images with the generated frames, presented before the frame itself.
    uint32_t gen_count = 0;
    uint32_t gen_image[fg_present::kMaxGen]{};
    VkSemaphore gen_sem[fg_present::kMaxGen]{};
};
void present_after_commit(const PendingPresent& pp);

// Low latency without frame generation (0.1.169; since 0.1.198 a launcher / in-game setting, set_low_latency, off by
// default - up to 0.1.197 on unless the marker file cyport_no_low_latency existed). in_flight keeps the game at most one frame ahead of the GPU, yet log 125839
// (no frame generation, GPU-bound, 45 ms per frame) had every frame committed 50 ms before it was on screen while the
// committing thread waited only 7-10 ms for the frame before: the work of frame N queued behind frame N-1 while N was
// still being recorded, so each frame started - and read its input - about a GPU frame before the GPU could begin it.
// Now the committing thread, after that wait, sleeps so that the first command buffer of the next frame reaches the
// GPU about kMarginNs before the GPU runs out of work. The delay is learned frame by frame:
// queue = (GPU finished frame N-1) - (first command buffer of frame N submitted); positive: that work waited, the next
// frame may start later; negative: the GPU sat idle, start sooner.
// 0.1.173: the queue of the FIRST command buffer is not enough. Log 154338 (0.1.172, no frame generation, CPU-bound
// under the perf trace): GPU busy 57 %, yet the delay grew to 21 ms on average (max 38) and fps fell from ~20 to
// 15-17: the game committed a small command buffer at the start of each frame, which did wait behind the frame
// before, but the bulk of the frame came much later and the GPU then idled. Now the GPU idle time between the ends
// of two frames (wall time minus GPU busy time, smoothed) is measured as well; once it exceeds kStarveNs per frame
// the delay is cut by that much instead of being raised: the delay can only stay where the GPU never runs dry.
namespace low_latency {
constexpr int64_t kStarveNs = 2'000'000;
constexpr int64_t kMarginNs = 3'000'000;
constexpr int64_t kMaxDelayNs = 50'000'000;
constexpr int64_t kGapNs = 250'000'000;
std::atomic<bool> g_on{false};

// The first command buffer committed after a present, keyed by that present's submission (written under the recording
// lock, read by the committing thread of the next present).
std::atomic<uint64_t> g_await_after{0};
struct FirstSubmit {
    std::atomic<uint64_t> after{0};
    std::atomic<int64_t> ns{0};
};
FirstSubmit g_first[4];

// Called in cb_commit_locked for every command buffer.
void note_commit(uint64_t seq, int64_t submit_ns, bool presents) {
    if (presents) {
        g_await_after.store(seq, std::memory_order_relaxed);
        return;
    }
    uint64_t after = g_await_after.load(std::memory_order_relaxed);
    if (after == 0 || !g_await_after.compare_exchange_strong(after, 0, std::memory_order_relaxed)) return;
    FirstSubmit& f = g_first[after % 4];
    f.ns.store(submit_ns, std::memory_order_relaxed);
    f.after.store(after, std::memory_order_release);
}

std::mutex g_mtx;
int64_t g_delay_ns CYP_GUARDED_BY(g_mtx) = 0;
int64_t g_last_ns CYP_GUARDED_BY(g_mtx) = 0;
// GPU idle per frame: the previous frame's GPU end and the busy counter at that call, and the smoothed idle time.
int64_t g_done_last CYP_GUARDED_BY(g_mtx) = 0, g_busy_last CYP_GUARDED_BY(g_mtx) = 0;
int64_t g_starve_ema CYP_GUARDED_BY(g_mtx) = 0;
// Statistics for the "Present" log line.
uint64_t g_frames CYP_GUARDED_BY(g_mtx) = 0, g_measured CYP_GUARDED_BY(g_mtx) = 0, g_idle CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_starved CYP_GUARDED_BY(g_mtx) = 0;
double g_sleep_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_sleep_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_queue_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_idle_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_starve_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0;

// How long the committing thread of an ordinary present should sleep before the game starts its next frame.
// `prev_present_seq`: the submission of the frame before (already finished on the GPU when this is called).
int64_t frame_start_delay(uint64_t prev_present_seq) {
    if (!g_on.load(std::memory_order_relaxed)) return 0;
    const int64_t now = mono_now_ns();
    int64_t first = 0;
    if (prev_present_seq != 0) {
        const FirstSubmit& f = g_first[prev_present_seq % 4];
        if (f.after.load(std::memory_order_acquire) == prev_present_seq) first = f.ns.load(std::memory_order_relaxed);
    }
    const int64_t done_prev = prev_present_seq ? gpu_done_ns(prev_present_seq) : 0;
    const int64_t busy = static_cast<int64_t>(g_stat_gpu_busy_ns.load(std::memory_order_relaxed));
    std::lock_guard lk(g_mtx);
    if (g_last_ns == 0 || now - g_last_ns > kGapNs) {  // first frame, loading, background: start from no delay
        g_last_ns = now;
        g_delay_ns = 0;
        g_done_last = done_prev;
        g_busy_last = busy;
        g_starve_ema = 0;
        return 0;
    }
    g_last_ns = now;
    ++g_frames;
    if (done_prev != 0 && g_done_last != 0 && done_prev > g_done_last) {
        // Between the GPU ends of two frames: whatever of that span the GPU was not busy, it waited for us.
        const int64_t idle = std::max<int64_t>(0, (done_prev - g_done_last) - (busy - g_busy_last));
        g_starve_ema = (3 * g_starve_ema + idle) / 4;
        g_starve_sum_ms += static_cast<double>(idle) / 1e6;
    }
    if (done_prev != 0) {
        g_done_last = done_prev;
        g_busy_last = busy;
    }
    if (g_starve_ema > kStarveNs) {
        // The GPU runs dry: the frame is limited by the CPU (or by this delay). Start sooner.
        g_delay_ns = std::max<int64_t>(0, g_delay_ns - g_starve_ema);
        ++g_starved;
    } else if (first != 0 && done_prev != 0) {
        const int64_t queue = done_prev - first;
        g_delay_ns = std::clamp<int64_t>(g_delay_ns + (queue - kMarginNs) / 2, 0, kMaxDelayNs);
        ++g_measured;
        g_queue_sum_ms += static_cast<double>(std::max<int64_t>(queue, 0)) / 1e6;
        if (queue < 0) {
            ++g_idle;
            g_idle_sum_ms += static_cast<double>(-queue) / 1e6;
        }
    }
    const double ms = static_cast<double>(g_delay_ns) / 1e6;
    g_sleep_sum_ms += ms;
    g_sleep_max_ms = std::max(g_sleep_max_ms, ms);
    return g_delay_ns;
}

// Appends this window's numbers to the "Present" log line and starts a new window.
std::string take_stats() {
    std::lock_guard lk(g_mtx);
    char buf[448];
    if (!g_on.load(std::memory_order_relaxed)) {
        std::snprintf(buf, sizeof(buf), " | low latency off");
    } else {
        const double n = g_frames ? static_cast<double>(g_frames) : 1.0;
        const double m = g_measured ? static_cast<double>(g_measured) : 1.0;
        std::snprintf(buf, sizeof(buf),
                      " | low latency: next frame started later by avg %.1f max %.1f ms, its first GPU work queued "
                      "behind the frame before avg %.1f ms, GPU idle waiting for it in %llu of %llu frames (avg %.1f ms); "
                      "GPU idle between frame ends avg %.1f ms, %llu of %llu frames with the GPU running dry (delay cut)",
                      g_sleep_sum_ms / n, g_sleep_max_ms, g_queue_sum_ms / m, static_cast<unsigned long long>(g_idle),
                      static_cast<unsigned long long>(g_measured), g_idle ? g_idle_sum_ms / static_cast<double>(g_idle) : 0.0,
                      g_starve_sum_ms / n, static_cast<unsigned long long>(g_starved),
                      static_cast<unsigned long long>(g_frames));
    }
    g_frames = g_measured = g_idle = g_starved = 0;
    g_sleep_sum_ms = g_sleep_max_ms = g_queue_sum_ms = g_idle_sum_ms = g_starve_sum_ms = 0.0;
    return buf;
}
}  // namespace low_latency

void cb_commit_locked(CypMTLCommandBuffer* cb, PendingPresent& pp, fg_present::Frame& fg_frame);

void cb_commit(CypMTLCommandBuffer* cb, objc::SEL) {
    if (!cb || !g_vk || cb->committed) return;
    cb->committed = true;
    cb->commit_call_ns = mono_now_ns();
    cb->commit_tid = static_cast<int32_t>(gettid());
    cb->lock_wait_at_commit_ns = stage0::rec_lock_wait_ns();
    cb->presents = cb->pending_present != nullptr;
    PendingPresent pp;
    // Frame generation: what the engine plans for this frame and a swapchain image per generated frame. Before the
    // recording lock, because the wait for an image can take a display refresh.
    fg_present::Frame fg_frame;
    fg_present::plan(cb, fg_frame);
    cb->commit_unlocked_ns = mono_now_ns();
    {
        std::lock_guard lock(g_vk_cmd_mtx);
        cb_commit_locked(cb, pp, fg_frame);
    }
    if (pp.active) present_after_commit(pp);
}

void cb_commit_locked(CypMTLCommandBuffer* cb, PendingPresent& pp, fg_present::Frame& fg_frame) {
    cb->submit_seq = ++g_next_submit_seq;
    g_last_submitted_seq.store(cb->submit_seq, std::memory_order_relaxed);
    ev_order::on_commit(cb, cb->submit_seq);
    cb->submit_ns = mono_now_ns();
    low_latency::note_commit(cb->submit_seq, cb->submit_ns, cb->pending_present != nullptr);
    frame_probe::on_commit(cb);
    cb->status.store(2, std::memory_order_release);  // MTLCommandBufferStatusCommitted
    if (cb->cmd == VK_NULL_HANDLE) {
        enqueue_completion(cb, VK_NULL_HANDLE);
        return;
    }
    flush_compute_writes_locked(cb);  // host reads / later command buffers see the last dispatches

    const char* present_sync = "none";
    if (cb->pending_present && cb->pending_present->composite) {
        // Generated frames first (they lie before this frame in time), then the frame itself.
        fg_present::record(cb, cb->pending_present, fg_frame);
        record_drawable_composite(cb, cb->pending_present);
        cb->swapchain_transitioned = true;
        present_sync = fg_frame.count ? "composite copy + generated frames" : "composite copy";
    } else if (cb->pending_present && cb->pending_present->texture &&
        !cb->swapchain_transitioned &&
        cb->pending_present->texture->vk_img.image != VK_NULL_HANDLE) {
        CypMTLTexture* ptex = cb->pending_present->texture;
        VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        bar.image = ptex->vk_img.image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bar.dstAccessMask = 0;
        VkPipelineStageFlags src_stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
        if (ptex->vk_img.current_layout == VK_IMAGE_LAYOUT_PRESENT_SRC_KHR) {
            // Rendered by an earlier command buffer: keep the contents (no UNDEFINED transition) and
            // make this submission's semaphore signal wait for those color writes.
            bar.oldLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            bar.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            bar.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            src_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            present_sync = "cross-cmdbuf";
        } else {
            // Nothing ever rendered into this drawable: only a layout transition is needed.
            bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            bar.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            bar.srcAccessMask = 0;
            present_sync = "undefined->present (drawable never rendered)";
            ptex->vk_img.current_layout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        }
        vkCmdPipelineBarrier(cb->cmd, src_stage, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &bar);
        cb->swapchain_transitioned = true;
    } else if (cb->pending_present) {
        present_sync = "same-cmdbuf render pass";
    }
    if (cb->pending_present || cb->swap_passes > 0) {
        static std::atomic<uint32_t> s_commit_logs{0};
        if (s_commit_logs.fetch_add(1, std::memory_order_relaxed) < 12) {
            CYP_LOGI(kTag, "Commit cmdbuf=%p swap_passes=%u present=%d image=%d acquire_wait=%d sync=%s",
                     static_cast<void*>(cb), cb->swap_passes, cb->pending_present ? 1 : 0,
                     cb->pending_present ? static_cast<int>(cb->pending_present->image_index) : -1,
                     cb->acquire_sem != VK_NULL_HANDLE ? 1 : 0, present_sync);
        }
    }
    if (cb->pending_present) flash_probe::record_locked(cb, present_sync);

    vkEndCommandBuffer(cb->cmd);
    flush_init_locked();  // texture init/uploads recorded since the last commit go first in queue order
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    bool acquire_pending = (cb->acquire_sem != VK_NULL_HANDLE);
    trace_submit(cb, g_present_count.load(std::memory_order_relaxed));
    gpu_timing_note_submit(cb->submit_seq);
    VkResult sub_res = VK_SUCCESS;
    const int64_t qlock_t0 = mono_now_ns();
    std::unique_lock qlock(g_vk->queue_mutex());  // the submits below; released before the failure handling
    if (const uint64_t qw = static_cast<uint64_t>(mono_now_ns() - qlock_t0); qw > 50'000) {
        g_stat_qlock_waits.fetch_add(1, std::memory_order_relaxed);
        g_stat_qlock_wait_ns.fetch_add(qw, std::memory_order_relaxed);
        uint64_t mx = g_stat_qlock_wait_max_ns.load(std::memory_order_relaxed);
        while (qw > mx && !g_stat_qlock_wait_max_ns.compare_exchange_weak(mx, qw, std::memory_order_relaxed)) {
        }
    }
    if (auto it = g_cmd_handles.find(cb); it != g_cmd_handles.end() && !it->second.prior_cmds.empty()) {
        for (VkCommandBuffer pcmd : it->second.prior_cmds) {
            VkSubmitInfo psi{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            if (acquire_pending) {
                psi.waitSemaphoreCount = 1;
                psi.pWaitSemaphores = &cb->acquire_sem;
                psi.pWaitDstStageMask = &wait_stage;
                acquire_pending = false;
            }
            psi.commandBufferCount = 1;
            psi.pCommandBuffers = &pcmd;
            sub_res = vkQueueSubmit(g_vk->graphics_queue(), 1, &psi, VK_NULL_HANDLE);
            if (sub_res != VK_SUCCESS) break;
        }
    }
    if (sub_res == VK_SUCCESS) {
        // Waits: this frame's swapchain image (unless an earlier chunk already waited) and the images of the
        // generated frames; signals: one semaphore per present (a present consumes the one it waits on).
        VkSemaphore wait_sems[1 + fg_present::kMaxGen];
        VkPipelineStageFlags wait_stages[1 + fg_present::kMaxGen];
        uint32_t n_wait = 0;
        if (acquire_pending) {
            wait_sems[n_wait] = cb->acquire_sem;
            wait_stages[n_wait++] = wait_stage;
        }
        VkSemaphore signal_sems[1 + fg_present::kMaxGen];
        uint32_t n_signal = 0;
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb->cmd;
        if (cb->pending_present) {
            if (cb->render_done_sem == VK_NULL_HANDLE) {
                VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
                vkCreateSemaphore(g_vk->device(), &smci, nullptr, &cb->render_done_sem);
            }
            signal_sems[n_signal++] = cb->render_done_sem;
        }
        for (uint32_t g = 0; g < fg_frame.count; ++g) {
            wait_sems[n_wait] = fg_frame.acquire_sem[g];
            wait_stages[n_wait++] = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            vkCreateSemaphore(g_vk->device(), &smci, nullptr, &fg_frame.done_sem[g]);
            signal_sems[n_signal++] = fg_frame.done_sem[g];
        }
        si.waitSemaphoreCount = n_wait;
        si.pWaitSemaphores = n_wait ? wait_sems : nullptr;
        si.pWaitDstStageMask = n_wait ? wait_stages : nullptr;
        si.signalSemaphoreCount = n_signal;
        si.pSignalSemaphores = n_signal ? signal_sems : nullptr;
        sub_res = vkQueueSubmit(g_vk->graphics_queue(), 1, &si, cb->fence);
    }
    qlock.unlock();
    cb->queued_ns = mono_now_ns();
    if (sub_res != VK_SUCCESS) {
        static std::atomic<uint64_t> s_submit_fail{0};
        uint64_t nfail = s_submit_fail.fetch_add(1, std::memory_order_relaxed) + 1;
        if (nfail == 1) {
            CYP_LOGE(kTag, "vkQueueSubmit failed: %d%s at frame %llu (pipelines created=%llu). A GPU fault in an "
                     "EARLIER submission is the usual cause; nothing will render from here on.",
                     static_cast<int>(sub_res), sub_res == VK_ERROR_DEVICE_LOST ? " (DEVICE_LOST)" : "",
                     static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(g_pipelines_created.load(std::memory_order_relaxed)));
            dump_recent_submits();
            dump_breadcrumbs();
            if (sub_res == VK_ERROR_DEVICE_LOST && g_vk) {
                g_gpu_device_lost.store(true, std::memory_order_relaxed);
                const std::vector<uint64_t> fault_addrs = g_vk->log_device_fault();
                std::vector<uint64_t> wild;
                for (uint64_t a : fault_addrs) {
                    if (!describe_fault_address(a) && a >= 0x100000) wild.push_back(a);
                }
                scan_buffers_for_fault_pointers(std::move(wild));
                // A lost device never recovers here, and the Adreno driver crashes (SIGSEGV inside
                // vulkan.adreno.so) a few seconds later when the game keeps using it. End the run cleanly
                // instead: the log is complete and the faulting shader is already disabled for the next launch.
                CYP_LOGE(kTag, "GPU device lost: ending the run now (exit code 75). Start the game again; the "
                         "shader blamed above runs as a stub from the next launch.");
                // Without breadcrumbs nothing above names the faulting unit: ask the next run to record them
                // (cp2077_runner.cpp reads and removes this file, which sits next to the logs).
                if (!g_bc_forensic) {
                    std::string dir;
                    {
                        std::lock_guard dlock(g_dump_mtx);
                        dir = g_debug_opts.dump_dir;
                    }
                    const size_t slash = dir.rfind('/');
                    if (slash != std::string::npos && slash > 0) {
                        const std::string once = dir.substr(0, slash) + "/cyport_breadcrumbs_next_run";
                        if (FILE* f = std::fopen(once.c_str(), "w")) {
                            std::fclose(f);
                            CYP_LOGW(kTag, "The next launch records forensic GPU breadcrumbs (one run): repeat the "
                                     "same steps and its log names the faulting pass or dispatch");
                        }
                    }
                }
                flush_log();
                const int log_fd = get_log_file_fd();
                if (log_fd >= 0) ::fsync(log_fd);
                // Keep the pipelines compiled in this run (vkGetPipelineCacheData is host-side and still valid on
                // a lost device). Done after the log fsync: a driver crash here must not cost the log.
                bool idle = false;
                if (!g_debug_opts.pipeline_cache_path.empty() && g_cache_save_busy.compare_exchange_strong(idle, true)) {
                    g_vk->save_pipeline_cache(g_debug_opts.pipeline_cache_path);
                    flush_log();
                    if (log_fd >= 0) ::fsync(log_fd);
                }
                _exit(75);
            }
        } else if ((nfail & (nfail - 1)) == 0) {
            CYP_LOGW(kTag, "vkQueueSubmit failed: %d (x%llu)", static_cast<int>(sub_res),
                     static_cast<unsigned long long>(nfail));
        }
    }
    if (cb->pending_present) {
        pp.active = true;
        pp.image_index = cb->pending_present->image_index;
        pp.swap_gen = cb->pending_present->swap_gen;
        pp.wait_sem = cb->render_done_sem;
        pp.submit_seq = cb->submit_seq;
        // A failed submit signals nothing: its generated frames are not presented (the device is lost anyway).
        if (sub_res == VK_SUCCESS) {
            pp.gen_count = fg_frame.count;
            for (uint32_t g = 0; g < fg_frame.count; ++g) {
                pp.gen_image[g] = fg_frame.image_index[g];
                pp.gen_sem[g] = fg_frame.done_sem[g];
            }
        }
    }
    for (uint32_t g = 0; g < fg_frame.count; ++g) {
        // The acquire semaphores of the generated frames go with this submission; their render-done semaphores
        // are retired after their presents (present_after_commit), or here when nothing will present them.
        RetiredCmdBatch sems;
        sems.acquire_sem = fg_frame.acquire_sem[g];
        if (pp.gen_count == 0) sems.render_done_sem = fg_frame.done_sem[g];
        sems.seq = cb->submit_seq;
        g_retired_cmds.push_back(std::move(sems));
    }
    // A failed submit never signals the fence: complete the command buffer without waiting on it.
    enqueue_completion(cb, sub_res == VK_SUCCESS ? cb->fence : VK_NULL_HANDLE);
    RetiredCmdBatch retired;
    retired.cmd = cb->cmd;
    retired.acquire_sem = cb->acquire_sem;
    // The present's wait semaphore is retired by present_after_commit once vkQueuePresentKHR was called: the fence
    // can signal (and reap_completed_cmds_locked run on another thread) before that.
    retired.render_done_sem = pp.active ? VK_NULL_HANDLE : cb->render_done_sem;
    retired.fence = cb->fence;
    retired.seq = cb->submit_seq;
    if (auto it = g_cmd_handles.find(cb); it != g_cmd_handles.end()) {
        retired.rps = std::move(it->second.rps);
        retired.fbs = std::move(it->second.fbs);
        retired.pool = it->second.pool;
        retired.prior_cmds = std::move(it->second.prior_cmds);
        retired.secondaries = std::move(it->second.secondaries);
        g_cmd_handles.erase(it);
    }
    cb->cmd = VK_NULL_HANDLE;
    cb->pool = VK_NULL_HANDLE;  // owned by the retired batch now
    cb->acquire_sem = VK_NULL_HANDLE;
    cb->render_done_sem = VK_NULL_HANDLE;
    cb->fence = VK_NULL_HANDLE;
    g_retired_cmds.push_back(std::move(retired));
    reap_completed_cmds_locked();
    reap_released_resources();
}

// One vkQueuePresentKHR: swapchain image `image_index` (acquired from swapchain generation `swap_gen`) after
// `wait_sem`, which is then retired with submission `submit_seq`. No lock held by the caller.
//
// `gpu_done`: submission `submit_seq` is known to have completed, so the present waits on no semaphore. On Turnip a
// present with wait semaphores makes the driver submit once more and export a sync fd for the compositor
// (vk_common_QueueSignalReleaseImageANDROID in Mesa's vk_android.c); without any it returns at once with fence -1.
// The pacer of the game's frame generation measured 8-11 ms on average inside that call (0.1.155, log 005644) with
// the GPU work of the frame already finished, all of it holding the queue lock. The semaphore, signalled and never
// waited, is still retired: it is destroyed (never reused) once the submission completed.
bool present_image_now(uint32_t image_index, uint64_t swap_gen, VkSemaphore wait_sem, uint64_t submit_seq,
                       bool gpu_done = false) {
    bool ok = false;
    {
        std::lock_guard slock(g_swapchain_op_mtx);  // against an acquire on another thread (frame generation)
        std::lock_guard qlock(g_vk->queue_mutex());
        if (swap_gen == g_swapchain_gen.load(std::memory_order_relaxed)) {
            ok = g_vk->present(image_index, gpu_done ? VK_NULL_HANDLE : wait_sem);
        } else {
            static std::atomic<uint32_t> s_stale{0};
            if (s_stale.fetch_add(1, std::memory_order_relaxed) < 8) {
                CYP_LOGW(kTag, "Present skipped: drawable image %u was acquired from a swapchain replaced since",
                         image_index);
            }
        }
    }
    if (wait_sem != VK_NULL_HANDLE) {
        RetiredCmdBatch sem_only;
        sem_only.render_done_sem = wait_sem;
        sem_only.seq = submit_seq;
        std::lock_guard lock(g_vk_cmd_mtx);
        g_retired_cmds.push_back(std::move(sem_only));
    }
    return ok;
}

// Pacing of the game's own frame generation (game_fg above). Every present goes through the pacer thread, which
// first waits (no lock held) until the GPU finished the presenting command buffer, then until half a game frame period
// has passed since the previous present went out, and only then calls vkQueuePresentKHR. The slot counts from the
// previous present's real time rather than from the commit: Turnip's vkQueuePresentKHR waits for the GPU (holding
// the queue lock meanwhile), so a frame the GPU finished late used to leave late and its pair partner on time, and
// the two then reached the display close together (0.1.154: pacer up to 33 ms behind, 3-6% of the intervals under a
// quarter of the frame period). A present does not wait when two more queued frames are finished on the GPU too:
// then the pacer is behind (the measured period is too long), and waiting would only add latency. Since the frame is finished by then, the present
// waits on no semaphore (present_image_now, gpu_done): with one, Turnip's present itself took 8-11 ms (0.1.155).
namespace game_fg_pacing {

constexpr int64_t kGpuWaitMaxNs = 100'000'000;  // a GPU that takes longer (device lost, loading) is not waited for

std::mutex g_mtx;
int64_t g_last_present_ns CYP_GUARDED_BY(g_mtx) = 0;  // when the previous game-fg present went out
// Statistics for the "Game frame generation pacing" line, filled by the pacer thread.
int64_t g_win_start_ns CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_presents CYP_GUARDED_BY(g_mtx) = 0, g_intervals CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_bunched CYP_GUARDED_BY(g_mtx) = 0, g_backlog CYP_GUARDED_BY(g_mtx) = 0, g_slot_waits CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_gpu_timeouts CYP_GUARDED_BY(g_mtx) = 0;
double g_interval_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_interval_min_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_interval_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_gpu_wait_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_gpu_wait_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_slot_wait_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_slot_wait_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_call_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_call_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_latency_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_latency_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
int64_t g_step_ns CYP_GUARDED_BY(g_mtx) = 0;

// Blocks until submission `seq` completed on the GPU or `max_ns` passed. Returns false on the timeout.
bool wait_gpu(uint64_t seq, int64_t max_ns) {
    if (g_completed_seq.load(std::memory_order_acquire) >= seq) return true;
    std::unique_lock lock(g_cq_mtx);
    return g_done_cv.wait_for(lock, std::chrono::nanoseconds(max_ns),
                              [seq] { return g_completed_seq.load(std::memory_order_acquire) >= seq; });
}

uint64_t g_shortened CYP_GUARDED_BY(g_mtx) = 0;
// Intervals split by the present that ends them (generated / real frame of the pair), and how many of all intervals
// lie outside 0.6-1.4 steps: the evenness the eye sees while the camera turns.
double g_iv_sum_ms[2] CYP_GUARDED_BY(g_mtx) = {0.0, 0.0}, g_iv_min_ms[2] CYP_GUARDED_BY(g_mtx) = {0.0, 0.0};
double g_iv_max_ms[2] CYP_GUARDED_BY(g_mtx) = {0.0, 0.0};
uint64_t g_iv_n[2] CYP_GUARDED_BY(g_mtx) = {0, 0};
uint64_t g_uneven CYP_GUARDED_BY(g_mtx) = 0;

// When a present whose frame was ready at `ready` may go out: `step` after the previous one, or at once.
// `shortened`: the step was cut to catch up (counted for the log).
int64_t slot(int64_t ready, int64_t step, bool backlog, bool shortened, int64_t nominal) {
    std::lock_guard lk(g_mtx);
    g_step_ns = nominal;  // the frame's step (not the shortened or 3/4 hold): what the interval statistics compare with
    if (backlog) ++g_backlog;
    if (shortened) ++g_shortened;
    if (backlog || step <= 0 || g_last_present_ns == 0 || ready - g_last_present_ns > game_fg::kActiveWindowNs) {
        return ready;
    }
    return std::max(ready, g_last_present_ns + step);
}

// One game-fg present: committed at `commit`, GPU done after `gpu_ns` of waiting, slot waited `slot_ns`, the present
// call made at `at` took `call_ns`.
void note_present(int64_t commit, int64_t gpu_ns, bool gpu_timeout, int64_t slot_ns, int64_t at, int64_t call_ns,
                  bool gen) {
    std::lock_guard lk(g_mtx);
    if (g_win_start_ns == 0) g_win_start_ns = at;
    ++g_presents;
    if (gpu_timeout) ++g_gpu_timeouts;
    if (slot_ns > 0) ++g_slot_waits;
    auto acc = [](double& sum, double& mx, int64_t ns) {
        const double ms = static_cast<double>(ns) / 1e6;
        sum += ms;
        mx = std::max(mx, ms);
    };
    acc(g_gpu_wait_sum_ms, g_gpu_wait_max_ms, gpu_ns);
    acc(g_slot_wait_sum_ms, g_slot_wait_max_ms, slot_ns);
    acc(g_call_sum_ms, g_call_max_ms, call_ns);
    acc(g_latency_sum_ms, g_latency_max_ms, at + call_ns - commit);
    if (g_last_present_ns != 0 && at - g_last_present_ns < game_fg::kActiveWindowNs) {
        const double ms = static_cast<double>(at - g_last_present_ns) / 1e6;
        g_interval_sum_ms += ms;
        g_interval_min_ms = g_intervals ? std::min(g_interval_min_ms, ms) : ms;
        g_interval_max_ms = std::max(g_interval_max_ms, ms);
        ++g_intervals;
        // Two presents closer than half a step reach the display on consecutive refreshes: what pacing is against.
        if (g_step_ns > 0 && at - g_last_present_ns < g_step_ns / 2) ++g_bunched;
        const int k = gen ? 0 : 1;
        g_iv_sum_ms[k] += ms;
        g_iv_min_ms[k] = g_iv_n[k] ? std::min(g_iv_min_ms[k], ms) : ms;
        g_iv_max_ms[k] = std::max(g_iv_max_ms[k], ms);
        ++g_iv_n[k];
        const double step_ms = static_cast<double>(g_step_ns) / 1e6;
        if (step_ms > 0.0 && (ms < 0.6 * step_ms || ms > 1.4 * step_ms)) ++g_uneven;
    }
    g_last_present_ns = at;
    if (at - g_win_start_ns < 10'000'000'000LL) return;
    const double win_s = static_cast<double>(at - g_win_start_ns) / 1e9;
    const double n = static_cast<double>(std::max<uint64_t>(1, g_presents));
    const int64_t dt_n = game_fg::g_dt_count.exchange(0, std::memory_order_relaxed);
    const int64_t dt_sum = game_fg::g_dt_sum_ns.exchange(0, std::memory_order_relaxed);
    const double dt_avg_ms = dt_n > 0 ? static_cast<double>(dt_sum) / static_cast<double>(dt_n) / 1e6 : 0.0;
    CYP_LOGI(kTag, "Game frame generation pacing %.1fs: %llu presents (%.1f per s), game frame %.1f ms, step %.1f ms | "
             "interval avg %.1f min %.1f max %.1f ms, closer than half a step %llu | wait for the GPU avg %.1f max %.1f "
             "ms (%llu over %.0f ms), for the slot avg %.1f max %.1f ms (%llu waited) | present call avg %.2f max %.1f ms "
             "| commit to present avg %.1f max %.1f ms | step shortened to catch up %llu, sent at once (two game frames "
             "behind) %llu | before the generated frame avg %.1f min %.1f max %.1f ms, before the real one avg %.1f min "
             "%.1f max %.1f ms, outside 0.6-1.4 steps %llu of %llu | game time step avg %.1f ms | presents beyond the pair %llu, "
             "encodes without a present %llu",
             win_s, static_cast<unsigned long long>(g_presents), static_cast<double>(g_presents) / win_s,
             static_cast<double>(game_fg::period_ns()) / 1e6, static_cast<double>(g_step_ns) / 1e6,
             g_intervals ? g_interval_sum_ms / static_cast<double>(g_intervals) : 0.0, g_interval_min_ms,
             g_interval_max_ms, static_cast<unsigned long long>(g_bunched), g_gpu_wait_sum_ms / n, g_gpu_wait_max_ms,
             static_cast<unsigned long long>(g_gpu_timeouts), static_cast<double>(kGpuWaitMaxNs) / 1e6,
             g_slot_wait_sum_ms / n, g_slot_wait_max_ms, static_cast<unsigned long long>(g_slot_waits),
             g_call_sum_ms / n, g_call_max_ms, g_latency_sum_ms / n, g_latency_max_ms,
             static_cast<unsigned long long>(g_shortened), static_cast<unsigned long long>(g_backlog),
             g_iv_n[0] ? g_iv_sum_ms[0] / static_cast<double>(g_iv_n[0]) : 0.0, g_iv_min_ms[0], g_iv_max_ms[0],
             g_iv_n[1] ? g_iv_sum_ms[1] / static_cast<double>(g_iv_n[1]) : 0.0, g_iv_min_ms[1], g_iv_max_ms[1],
             static_cast<unsigned long long>(g_uneven), static_cast<unsigned long long>(g_intervals), dt_avg_ms,
             static_cast<unsigned long long>(game_fg::g_extra_presents.exchange(0, std::memory_order_relaxed)),
             static_cast<unsigned long long>(game_fg::g_unpresented.exchange(0, std::memory_order_relaxed)));
    g_win_start_ns = at;
    for (int k = 0; k < 2; ++k) {
        g_iv_sum_ms[k] = g_iv_min_ms[k] = g_iv_max_ms[k] = 0.0;
        g_iv_n[k] = 0;
    }
    g_uneven = 0;
    g_presents = g_intervals = g_bunched = g_backlog = g_slot_waits = g_gpu_timeouts = g_shortened = 0;
    g_interval_sum_ms = g_interval_min_ms = g_interval_max_ms = 0.0;
    g_gpu_wait_sum_ms = g_gpu_wait_max_ms = g_slot_wait_sum_ms = g_slot_wait_max_ms = 0.0;
    g_call_sum_ms = g_call_max_ms = g_latency_sum_ms = g_latency_max_ms = 0.0;
}

}  // namespace game_fg_pacing

// Every ordinary present (no frame generation) since 0.1.161: the pacer thread waits, holding no lock, until the GPU
// finished the frame, then presents it without a semaphore; the committing thread meanwhile waits only until the GPU
// finished the frame before (in_flight), so the game records frame N+1 while the GPU renders frame N.
// History: until 0.1.156 the commit called vkQueuePresentKHR right away with the render-done semaphore, and Turnip's
// present then submitted once more behind all the queued GPU work while holding the queue lock that every commit needs
// (audit 3, B1: commits waited 2-5 ms a frame for it, up to 50 ms at once). 0.1.158 handed the present to the pacer
// with no wait at all: the game ran 3-4 frames ahead (input lag). 0.1.159-0.1.160 waited for the frame's own GPU
// work: CPU and GPU took turns, the GPU was busy 56-86% instead of 97-100% and the world ran at 9-11 fps instead of
// 15-20 (log 012555). "Present 10s" log line.
namespace plain_present_stats {

std::mutex g_mtx;
int64_t g_win_start_ns CYP_GUARDED_BY(g_mtx) = 0;
uint64_t g_presents CYP_GUARDED_BY(g_mtx) = 0, g_gpu_timeouts CYP_GUARDED_BY(g_mtx) = 0;
double g_gpu_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_gpu_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_call_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_call_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
double g_lat_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_lat_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;
uint64_t g_waits CYP_GUARDED_BY(g_mtx) = 0;
double g_wait_sum_ms CYP_GUARDED_BY(g_mtx) = 0.0, g_wait_max_ms CYP_GUARDED_BY(g_mtx) = 0.0;

// The committing thread waited `ns` for the previous frame's GPU work.
void note_wait(int64_t ns) {
    std::lock_guard lk(g_mtx);
    const double ms = static_cast<double>(ns) / 1e6;
    ++g_waits;
    g_wait_sum_ms += ms;
    g_wait_max_ms = std::max(g_wait_max_ms, ms);
}

void note(int64_t commit, int64_t gpu_ns, bool gpu_timeout, int64_t at, int64_t call_ns) {
    std::lock_guard lk(g_mtx);
    if (g_win_start_ns == 0) g_win_start_ns = at;
    ++g_presents;
    if (gpu_timeout) ++g_gpu_timeouts;
    auto acc = [](double& sum, double& mx, int64_t ns) {
        const double ms = static_cast<double>(ns) / 1e6;
        sum += ms;
        mx = std::max(mx, ms);
    };
    acc(g_gpu_sum_ms, g_gpu_max_ms, gpu_ns);
    acc(g_call_sum_ms, g_call_max_ms, call_ns);
    acc(g_lat_sum_ms, g_lat_max_ms, at + call_ns - commit);
    if (at - g_win_start_ns < 10'000'000'000LL) return;
    const double n = static_cast<double>(g_presents);
    CYP_LOGI(kTag, "Present %.1fs: %llu presents after the GPU finished, without a semaphore | wait for the GPU (from commit) avg %.1f "
             "max %.1f ms (%llu over %.0f ms, presented with the semaphore) | present call avg %.2f max %.1f ms | "
             "commit to present avg %.1f max %.1f ms | the game waited for the frame before avg %.1f max %.1f ms%s",
             static_cast<double>(at - g_win_start_ns) / 1e9, static_cast<unsigned long long>(g_presents),
             g_gpu_sum_ms / n, g_gpu_max_ms, static_cast<unsigned long long>(g_gpu_timeouts),
             static_cast<double>(game_fg_pacing::kGpuWaitMaxNs) / 1e6, g_call_sum_ms / n, g_call_max_ms,
             g_lat_sum_ms / n, g_lat_max_ms, g_waits ? g_wait_sum_ms / static_cast<double>(g_waits) : 0.0,
             g_wait_max_ms, low_latency::take_stats().c_str());
    g_win_start_ns = at;
    g_presents = g_gpu_timeouts = g_waits = 0;
    g_gpu_sum_ms = g_gpu_max_ms = g_call_sum_ms = g_call_max_ms = g_lat_sum_ms = g_lat_max_ms = 0.0;
    g_wait_sum_ms = g_wait_max_ms = 0.0;
}

}  // namespace plain_present_stats

// The present thread. Frame generation pacing: the generated frame lies between the previous game frame and this
// one, so it is shown first and the real frame a fraction of the frame period later; presenting both at once would put
// them on consecutive refreshes (8 ms apart on a 120 Hz panel) followed by a long hold, which looks worse than no
// generation. The swapchain is FIFO and the committing thread must not sleep, so the delayed presents are handed to
// one thread that sleeps until each is due. flush() (before the next frame's presents) keeps presents in order.
// The game's own frame generation goes through it too (game_fg_pacing).
namespace fg_pacer {

struct Item {
    uint32_t image_index = 0;
    uint64_t swap_gen = 0;
    VkSemaphore wait_sem = VK_NULL_HANDLE;
    uint64_t submit_seq = 0;
    int64_t due_ns = 0;  // mono_now_ns() time; for game_fg the commit time
    bool game_fg = false;   // a present of the game's own frame generation (game_fg_pacing)
    bool plain = false;     // an ordinary present: as soon as the GPU finished it, without a semaphore
    bool fg_gen = false;    // game_fg: the generated frame of the pair (the game presents it before the real one)
    int64_t step_ns = 0;    // game_fg: half the game's time step of the frame at commit
    uint64_t frame = 0;     // game_fg: the game frame (game_fg::current_frame) whose pair this present belongs to
};
// Checked by -Wthread-safety (core/thread_annotations.hpp): every access below must hold g_mtx. The predicates of
// the condition-variable waits run with it held, which a lambda cannot declare.
std::mutex g_mtx;
std::condition_variable g_cv, g_idle_cv;
std::deque<Item> g_items CYP_GUARDED_BY(g_mtx);
bool g_started CYP_GUARDED_BY(g_mtx) = false;
bool g_flush CYP_GUARDED_BY(g_mtx) = false;
bool g_busy CYP_GUARDED_BY(g_mtx) = false;

// Returns, for the real frame of a pair, its time on the game's clock (game_fg::real_target; 0 = none): the anchor
// the generated frame after it is placed from. `anchor_ns` (generated frame): that time, 0 = none.
CYP_NO_THREAD_SAFETY_ANALYSIS int64_t present_paced(UniqueLock& lk, const Item& it, int64_t step_ns, bool real_of_pair,
                                                    int64_t anchor_ns = 0);

void thread_main() {
    pthread_setname_np(pthread_self(), "cyp-fg-pacer");
    UniqueLock lk(g_mtx);
    for (;;) {
        g_cv.wait(lk.std_lock(), []() CYP_NO_THREAD_SAFETY_ANALYSIS { return !g_items.empty(); });
        const int64_t due = g_items.front().due_ns;
        const int64_t now = mono_now_ns();
        if (!g_flush && due > now) {
            g_cv.wait_for(lk.std_lock(), std::chrono::nanoseconds(due - now),
                          []() CYP_NO_THREAD_SAFETY_ANALYSIS { return g_flush; });
        }
        const Item it = g_items.front();
        g_items.pop_front();
        g_busy = true;
        lk.unlock();
        if (it.plain) {
            const bool gpu_ok = game_fg_pacing::wait_gpu(it.submit_seq, game_fg_pacing::kGpuWaitMaxNs);
            const int64_t at = mono_now_ns();
            present_image_now(it.image_index, it.swap_gen, it.wait_sem, it.submit_seq, /*gpu_done=*/gpu_ok);
            plain_present_stats::note(it.due_ns, at - it.due_ns, !gpu_ok, at, mono_now_ns() - at);
        } else if (!it.game_fg) {
            present_image_now(it.image_index, it.swap_gen, it.wait_sem, it.submit_seq);
        } else {
            // Extrapolation (game_fg::g_extrapolate): the game presents the generated frame first, but its picture
            // lies half a frame after the real one, so the real frame goes out first - as soon as the GPU finished
            // it - and the generated one a step later. The generated present waits here for its partner, which the
            // game's present thread commits right after it.
            Item real{};
            bool have_real = false;
            if (it.fg_gen && game_fg::g_extrapolate.load(std::memory_order_relaxed)) {
                lk.lock();
                g_cv.wait_for(lk.std_lock(), std::chrono::milliseconds(200),
                              []() CYP_NO_THREAD_SAFETY_ANALYSIS { return g_flush || !g_items.empty(); });
                if (!g_items.empty() && g_items.front().game_fg && !g_items.front().fg_gen) {
                    real = g_items.front();
                    g_items.pop_front();
                    have_real = true;
                }
                lk.unlock();
            }
            int64_t anchor = 0;
            if (have_real) {
                // The real frame: not sooner than 3/4 of a step after the previous present (a shorter hold keeps the
                // latency of the game frame; none at all would put two presents on consecutive refreshes).
                // Shown at the game's clock (game_fg::real_target) the hold is one refresh, so the two presents never
                // share one.
                const int64_t vsync = framegen::display_period_ns();
                anchor = present_paced(lk, real,
                                       game_fg::g_timed.load(std::memory_order_relaxed)
                                           ? std::min(vsync, real.step_ns * 3 / 4)
                                           : real.step_ns * 3 / 4,
                                       /*real_of_pair=*/true);
            }
            present_paced(lk, it, it.step_ns, /*real_of_pair=*/false, anchor);
        }
        lk.lock();
        g_busy = false;
        if (g_items.empty()) {
            g_flush = false;
            g_idle_cv.notify_all();
        }
    }
}

// One game-fg present (called unlocked, returns unlocked): the frame must be finished on the GPU first (then
// vkQueuePresentKHR does not wait for it with the queue lock held), and then go out no sooner than `step_ns` after
// the previous present.
CYP_NO_THREAD_SAFETY_ANALYSIS int64_t present_paced(UniqueLock& lk, const Item& it, int64_t step_ns, bool real_of_pair,
                                                    int64_t anchor_ns) {
    int64_t clock_at = 0;
    {
        {
            const int64_t t0 = mono_now_ns();
            const bool gpu_ok = game_fg_pacing::wait_gpu(it.submit_seq, game_fg_pacing::kGpuWaitMaxNs);
            const int64_t ready = mono_now_ns();
            lk.lock();
            // Behind = more presents queued and already finished on the GPU. A queued frame still being rendered is
            // the normal state when the GPU is the bottleneck (the CPU commits a frame ahead), and the pair partner
            // of this present finishes right after it (its command buffer only composites): neither is a backlog.
            // 0.1.156 counted any two queued presents as one and sent 80% of them at once. A game frame behind (the
            // next pair finished too) shortens the step, so the pacer catches up over a few presents; until 0.1.160
            // that sent the present at once, and two frames reached the display together (37 of 298 in log 012555,
            // seen as the picture "tearing" while the camera turned). Two game frames behind still sends at once.
            const uint64_t done_seq = g_completed_seq.load(std::memory_order_acquire);
            const bool backlog = g_flush || (g_items.size() >= 4 && done_seq >= g_items[3].submit_seq);
            // Real frames shown at the game's clock (game_fg::real_target) are held on purpose, so the next pair is
            // often finished meanwhile: that is not being behind, and shortening the step then put the generated
            // frame a refresh early while its picture was warped for the full step (log 083204: 13-101 shortened
            // steps per 10 s, intervals of 8.4 ms). The clock's latency window does the catching up there.
            const bool timed = game_fg::g_timed.load(std::memory_order_relaxed) &&
                               game_fg::g_extrapolate.load(std::memory_order_relaxed);
            const bool behind = !backlog && !timed && g_items.size() >= 2 && done_seq >= g_items[1].submit_seq;
            int64_t step = behind ? step_ns * 3 / 5 : step_ns;
            // The generated frame of a timed pair (0.1.182): `step` after the real frame's time on the game's clock,
            // not after the moment the real frame went out. The real frame is often shown late against its clock
            // time (it waited for the GPU or for its one-refresh hold), and the generated frame then moved with it -
            // to one refresh before the next real frame, which keeps to the clock (log 194215: "before the real one
            // min 8.4 ms" at a 16.7-25 ms step). From the clock both stay apart by about half the game frame. It
            // still goes out at least one refresh after the real frame.
            const bool anchored = !real_of_pair && anchor_ns > 0 && !backlog;
            if (anchored) step = std::min(step, framegen::display_period_ns());
            int64_t target = game_fg_pacing::slot(ready, step, backlog, behind, it.step_ns);
            if (anchored) target = std::max(target, anchor_ns + step_ns);
            if (real_of_pair && !backlog) {
                // The latency is taken from when the GPU finished the frame, not from when this thread got to it:
                // 0.1.165-0.1.166 used the latter, so a held frame made the next one look late, the window grew on
                // itself (log 084144: 114-127 ms, the game waiting 15-97 ms for a swapchain image, GPU 51-76% busy).
                const int64_t gpu_at = gpu_done_ns(it.submit_seq);
                const int64_t done_at = gpu_at > 0 && gpu_at <= ready ? gpu_at : ready;
                clock_at = game_fg::real_target(it.frame, done_at);
                target = std::max(target, clock_at);
            }
            if (target > ready) {
                g_cv.wait_for(lk.std_lock(), std::chrono::nanoseconds(target - ready),
                              []() CYP_NO_THREAD_SAFETY_ANALYSIS { return g_flush; });
            }
            lk.unlock();
            const int64_t at = mono_now_ns();
            present_image_now(it.image_index, it.swap_gen, it.wait_sem, it.submit_seq, /*gpu_done=*/gpu_ok);
            const int64_t done = mono_now_ns();
            game_fg_pacing::note_present(it.due_ns, ready - t0, !gpu_ok, at - ready, at, done - at, it.fg_gen);
            if (it.frame) game_fg::note_shown(it.frame, it.fg_gen, at);
        }
    }
    return clock_at;
}

void enqueue(const Item& it) {
    std::lock_guard lk(g_mtx);
    if (!g_started) {
        g_started = true;
        std::thread(thread_main).detach();
    }
    g_items.push_back(it);
    g_cv.notify_all();
}

// Presents everything still waiting, now, and returns when it is out.
void flush() {
    UniqueLock lk(g_mtx);
    if (!g_started || (g_items.empty() && !g_busy)) return;
    g_flush = true;
    g_cv.notify_all();
    g_idle_cv.wait(lk.std_lock(), []() CYP_NO_THREAD_SAFETY_ANALYSIS { return g_items.empty() && !g_busy; });
    g_flush = false;
}

}  // namespace fg_pacer

// How far the game may run ahead of the GPU: the committing thread of a present waits until the GPU finished the
// present `back` presents before it (one frame: the CPU records frame N+1 while the GPU renders frame N). Without a
// limit the game ran 3-4 frames ahead (0.1.158, input lag); waiting for the frame's own work made CPU and GPU take
// turns (0.1.159-0.1.160, 9-11 fps where 15-20 were usual).
namespace in_flight {

std::mutex g_mtx;
uint64_t g_recent[2] CYP_GUARDED_BY(g_mtx) = {0, 0};  // submissions of the last two presents, newest first

// Records the submission of this present; returns the one to wait for (0 = none yet).
uint64_t push(uint64_t seq, int back) {
    std::lock_guard lk(g_mtx);
    const uint64_t r = back <= 1 ? g_recent[0] : g_recent[1];
    g_recent[1] = g_recent[0];
    g_recent[0] = seq;
    return r;
}

// Blocks (no lock held) until submission `seq` completed; returns how long it waited.
int64_t wait(uint64_t seq) {
    if (seq == 0) return 0;
    const int64_t t0 = mono_now_ns();
    game_fg_pacing::wait_gpu(seq, game_fg_pacing::kGpuWaitMaxNs);
    const int64_t t1 = mono_now_ns();
    stage0::note_pace(stage0::kPaceInFlight, t0, t1);
    return t1 - t0;
}

}  // namespace in_flight

void present_after_commit(const PendingPresent& pp) {
    bool ok = false;
    const int64_t commit_ns = mono_now_ns();
    if (pp.gen_count == 0 && game_fg::active(commit_ns)) {
        // The game's own frame generation: in order through the pacer, which shows it once the GPU finished it and
        // half the game's time step after the previous present (game_fg_pacing).
        fg_pacer::Item it{pp.image_index, pp.swap_gen, pp.wait_sem, pp.submit_seq, commit_ns};
        it.game_fg = true;
        game_fg::g_gen_pending.store(false, std::memory_order_relaxed);
        const int pair_pos = game_fg::g_pair_pos.fetch_add(1, std::memory_order_relaxed);
        it.fg_gen = pair_pos == 0;
        it.step_ns = game_fg::present_step_ns();
        it.frame = pair_pos <= 1 ? game_fg::current_frame() : 0;  // an extra present is shown on its own
        if (pair_pos > 1) game_fg::g_extra_presents.fetch_add(1, std::memory_order_relaxed);
        fg_pacer::enqueue(it);
        ok = true;  // the result comes later, on the pacer thread
        // One game frame in flight: two presents per game frame, so the one two presents back (in_flight).
        in_flight::wait(in_flight::push(pp.submit_seq, 2));
        static std::atomic<uint64_t> s_paced{0};
        const uint64_t n = s_paced.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 1) {
            CYP_LOGI(kTag, "Game frame generation: presents are paced from now on, half a game frame apart (game frame "
                     "%.1f ms so far)", static_cast<double>(game_fg::period_ns()) / 1e6);
        }
    } else if (pp.gen_count == 0) {
        // Ordinary present (plain_present_stats): the pacer thread presents it, in order after anything still queued
        // there, as soon as the GPU finished it, without a semaphore; this thread waits for the frame before
        // (in_flight), so the game stays at most one frame ahead of the GPU.
        fg_pacer::Item it{pp.image_index, pp.swap_gen, pp.wait_sem, pp.submit_seq, commit_ns};
        it.plain = true;
        fg_pacer::enqueue(it);
        ok = true;  // the result comes later, on the pacer thread
        const uint64_t prev = in_flight::push(pp.submit_seq, 1);
        plain_present_stats::note_wait(in_flight::wait(prev));
        // ... and starts its next frame no earlier than the GPU can begin it (low_latency).
        const int64_t delay = low_latency::frame_start_delay(prev);
        if (delay > 0) {
            const int64_t t0 = mono_now_ns();
            std::this_thread::sleep_for(std::chrono::nanoseconds(delay));
            stage0::note_pace(stage0::kPaceLowLatency, t0, mono_now_ns());
        }
    } else {
        fg_pacer::flush();
        in_flight::push(pp.submit_seq, 1);
        // The game's frame period as measured (smoothed; a gap over 250 ms starts it again): the generated frames
        // and the real one are spread evenly over it.
        static std::mutex s_period_mtx;
        static int64_t s_last_ns = 0;
        static double s_period_ns = 0.0;
        int64_t step_ns = 0;
        double period_ns = 0.0;
        const int64_t now = mono_now_ns();
        {
            std::lock_guard plock(s_period_mtx);
            if (s_last_ns != 0) {
                const double dt = static_cast<double>(now - s_last_ns);
                if (dt > 250e6) {
                    s_period_ns = 0.0;
                } else if (dt > 2e6) {
                    s_period_ns = s_period_ns > 0.0 ? s_period_ns + (dt - s_period_ns) * 0.1 : dt;
                }
            }
            s_last_ns = now;
            period_ns = s_period_ns;
            step_ns = static_cast<int64_t>(period_ns / static_cast<double>(pp.gen_count + 1));
        }
        // `ok` (the "Present #N ok=" log line) is the first generated frame's result: the frame itself goes out later.
        ok = present_image_now(pp.gen_image[0], pp.swap_gen, pp.gen_sem[0], pp.submit_seq);
        for (uint32_t g = 1; g < pp.gen_count; ++g) {
            fg_pacer::enqueue({pp.gen_image[g], pp.swap_gen, pp.gen_sem[g], pp.submit_seq, now + step_ns * g});
        }
        fg_pacer::enqueue({pp.image_index, pp.swap_gen, pp.wait_sem, pp.submit_seq, now + step_ns * pp.gen_count});
        static std::atomic<uint64_t> s_fg_frames{0};
        const uint64_t n = s_fg_frames.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n == 1 || n % 600 == 0) {
            const framegen::Stats fs = framegen::stats();
            CYP_LOGI(kTag, "Frame generation: %u generated frame(s) per game frame, game frame %.1f ms, presents %.1f ms "
                     "apart; totals: %llu generated on %llu game frames, %llu left out (no swapchain image in time)",
                     pp.gen_count, period_ns / 1e6, static_cast<double>(step_ns) / 1e6,
                     static_cast<unsigned long long>(fs.generated), static_cast<unsigned long long>(fs.game_frames),
                     static_cast<unsigned long long>(fs.left_out));
        }
    }
    {
        // The statistics below keep function statics (fps window, log_frame_pacing's snapshot) that g_vk_cmd_mtx used
        // to serialise; presents from two threads at once are rare, but must not tear them.
        static std::mutex s_present_stats_mtx;
        std::lock_guard slock(s_present_stats_mtx);
        uint64_t fnum = g_present_count.fetch_add(1, std::memory_order_relaxed) + 1;
        frame_probe::on_present(fnum, g_total_draw_count.load(std::memory_order_relaxed));
        flash_probe::process();
        static std::atomic<int64_t> last_fps_ns{0};
        static uint64_t last_frames = 0;
        static uint64_t last_draws = 0;
        int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                             std::chrono::steady_clock::now().time_since_epoch())
                             .count();
        int64_t prev_ns = last_fps_ns.load(std::memory_order_relaxed);
        if (prev_ns == 0) {
            last_fps_ns.store(now_ns, std::memory_order_relaxed);
        } else if (now_ns - prev_ns >= 500000000LL) {
            double dt = static_cast<double>(now_ns - prev_ns) * 1e-9;
            uint64_t cur_d = g_total_draw_count.load(std::memory_order_relaxed);
            uint32_t fps10 = static_cast<uint32_t>(std::round(((fnum - last_frames) / dt) * 10.0));
            uint32_t dps = static_cast<uint32_t>(std::round((cur_d - last_draws) / dt));
            g_fps_x10.store(fps10, std::memory_order_relaxed);
            g_draws_per_sec.store(dps, std::memory_order_relaxed);
            last_frames = fnum;
            last_draws = cur_d;
            last_fps_ns.store(now_ns, std::memory_order_relaxed);
        }
        g_last_present_ns.store(now_ns, std::memory_order_relaxed);
        alloc_log::on_present(fnum, vk::VkContext::now_ns());
        vk::perf_hint::on_present(now_ns, g_stat_gpu_busy_ns.load(std::memory_order_relaxed));
        maybe_save_pipeline_cache();
        log_frame_pacing(fnum, g_total_draw_count.load(std::memory_order_relaxed));
        skin_stats::maybe_log(now_ns, fnum);
        lrz_stats::maybe_log(now_ns, fnum);
        cs_tg_stats::maybe_log(now_ns, fnum);
        if (!ok || fnum <= 5 || (fnum % 120) == 0) {
            CYP_LOGI(kTag, "Present frame #%llu (idx=%u, ok=%d, fps=%.1f, total_draws=%llu, swap_draws=%llu)",
                     static_cast<unsigned long long>(fnum),
                     pp.image_index, ok ? 1 : 0,
                     static_cast<double>(g_fps_x10.load(std::memory_order_relaxed)) / 10.0,
                     static_cast<unsigned long long>(g_total_draw_count.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(g_swap_draw_count.load(std::memory_order_relaxed)));
            // Shader translation summary, only when new functions were translated since the last one.
            uint64_t shader_total = shader_translation_total();
            if (g_last_logged_shader_total.exchange(shader_total, std::memory_order_relaxed) != shader_total) {
                log_shader_translation_stats();
            }
        }
    }
}
}  // namespace

void surface_lost() {
    g_surface_lost.store(true, std::memory_order_release);
    CYP_LOGI(kTag, "Android surface destroyed: presenting paused");
}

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

void on_app_background() {
    save_pipeline_cache_now(/*force=*/true, /*wait=*/false);
}

void shutdown_flush() {
    CYP_LOGI(kTag, "Shutdown requested: saving the pipeline cache and flushing the log");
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

void set_debug_options(const MetalDebugOptions& opts) {
    {
        std::lock_guard lock(g_dump_mtx);
        g_debug_opts = opts;
        g_bc_forensic = opts.gpu_breadcrumbs;
        g_perf_diag = opts.perf_diagnostics;
        g_dump_dir_ready = false;
        g_dump_dir_failed = false;
    }
    g_present_mode.store(opts.output_upscaler <= 2 ? opts.output_upscaler : 0, std::memory_order_relaxed);
    game_fg::g_timed.store(opts.mtlfx_fg_timed, std::memory_order_relaxed);
    fg_eco::g_on.store(opts.mtlfx_fg_eco, std::memory_order_relaxed);
    heapmem::g_on.store(opts.heap_placement, std::memory_order_relaxed);
    heapmem::g_alias.store(opts.heap_placement && opts.heap_aliasing, std::memory_order_relaxed);
    texmem::g_on.store(opts.texture_pool, std::memory_order_relaxed);
    g_force_shader_quirks.store(opts.force_shader_quirks, std::memory_order_relaxed);
    sync_test::g_sites.store(opts.sync_test_sites, std::memory_order_relaxed);
    sync_test::g_serial.store(opts.sync_test_serial, std::memory_order_relaxed);
    g_depth_clamp_allowed.store(opts.depth_clamp, std::memory_order_relaxed);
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
             "perf_diagnostics=%d output_upscaler=%u (%s)",
             opts.dump_dir.c_str(), opts.dump_all_fallback_air ? 1 : 0, opts.swap_fullscreen_debug_vs ? 1 : 0,
             opts.perf_diagnostics ? 1 : 0, opts.output_upscaler,
             opts.output_upscaler == 1 ? "FSR 1" : opts.output_upscaler == 2 ? "SGSR 1" : "bilinear blit");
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

void set_game_fg(uint32_t engine, bool extrapolate) {
    if (engine >= game_fg::kEngines) engine = game_fg::kEngineAuto;
    const uint32_t pe = game_fg::g_engine.exchange(engine, std::memory_order_relaxed);
    const bool px = game_fg::g_user_extrapolate.exchange(extrapolate, std::memory_order_relaxed);
    if (pe == engine && px == extrapolate) return;
    static const char* const kNames[game_fg::kEngines] = {"MetalFX (motion vectors, else camera)", "camera reprojection",
                                                          "motion vectors", "LSFG on the frame without the interface"};
    CYP_LOGI(kTag, "Game frame generation: generator %s -> %s, %s -> %s", kNames[pe], kNames[engine],
             px ? "extrapolation" : "interpolation", extrapolate ? "extrapolation" : "interpolation");
}

void set_present_upscaler(uint32_t mode) {
    if (mode > 2) mode = 0;
    const uint32_t prev = g_present_mode.exchange(mode, std::memory_order_relaxed);
    if (prev == mode) return;
    static const char* const kNames[3] = {"bilinear blit", "FSR 1", "SGSR 1"};
    const bool composite = g_present_src_dst.load(std::memory_order_relaxed) != 0;
    CYP_LOGI(kTag, "Present upscaler changed while running: %s -> %s%s", kNames[prev], kNames[mode],
             composite ? "" : " (no effect: the game draws straight into the swapchain, launched without an upscaler)");
}

void set_present_sharpness(uint32_t mode, float amount) {
    if (!(amount >= 0.0f)) amount = 0.0f;  // also catches NaN
    if (amount > 1.0f) amount = 1.0f;
    if (mode == 1) {
        g_present_sharp_fsr.store(amount, std::memory_order_relaxed);
    } else if (mode == 2) {
        g_present_sharp_sgsr.store(amount, std::memory_order_relaxed);
    } else {
        CYP_LOGW(kTag, "set_present_sharpness: unknown upscaler %u (amount %.2f ignored)", mode,
                 static_cast<double>(amount));
    }
}

void get_present_upscale_state(PresentUpscaleState& out) {
    const uint64_t v = g_present_src_dst.load(std::memory_order_relaxed);
    out.mode = g_present_mode.load(std::memory_order_relaxed);
    out.src_w = static_cast<uint32_t>(v >> 48) & 0xFFFF;
    out.src_h = static_cast<uint32_t>(v >> 32) & 0xFFFF;
    out.dst_w = static_cast<uint32_t>(v >> 16) & 0xFFFF;
    out.dst_h = static_cast<uint32_t>(v) & 0xFFFF;
    out.upscaling = v != 0 && (out.dst_w > out.src_w || out.dst_h > out.src_h);
}

PipelineWarmupResult warm_up_pipelines() { return warm_up_pipelines_impl(); }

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
// MetalFX temporal / spatial scaler: metal_runtime_mtlfx.inl
#include "metal_runtime_mtlfx.inl"

#include "metal_runtime_raytracing.inl"

void register_metalfx_classes(objc::ObjcClass* nsobj) {
    using D = CypMTLFXScalerDescriptor;
    using S = CypMTLFXScaler;
    g_cls_fx_temporal_desc = objc::register_class("MTLFXTemporalScalerDescriptor", nsobj, sizeof(D));
    g_cls_fx_spatial_desc = objc::register_class("MTLFXSpatialScalerDescriptor", nsobj, sizeof(D));
    g_cls_fx_temporal = objc::register_class("CypMTLFXTemporalScaler", nsobj, sizeof(S));
    g_cls_fx_spatial = objc::register_class("CypMTLFXSpatialScaler", nsobj, sizeof(S));

#define CYP_FX_U64(cls, T, getter, setter, field)                                                                    \
    objc::register_method(cls, setter, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL, uint64_t v) { if (d) d->field = v; })); \
    objc::register_method(cls, getter, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL) -> uint64_t { return d ? d->field : 0; }))
#define CYP_FX_BOOL(cls, T, getter, getter2, setter, field)                                                          \
    objc::register_method(cls, setter, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL, bool v) { if (d) d->field = v; })); \
    objc::register_method(cls, getter, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL) -> bool { return d && d->field; })); \
    objc::register_method(cls, getter2, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL) -> bool { return d && d->field; }))
#define CYP_FX_F32(cls, T, getter, setter, field)                                                                    \
    objc::register_method(cls, setter, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL, float v) { if (d) d->field = v; })); \
    objc::register_method(cls, getter, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL) -> float { return d ? d->field : 0.0f; }))
#define CYP_FX_OBJ(cls, T, FT, getter, setter, field)                                                                \
    objc::register_method(cls, setter, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL, FT* v) { if (d) d->field = v; })); \
    objc::register_method(cls, getter, reinterpret_cast<objc::IMP>(+[](T* d, objc::SEL) -> void* { return d ? d->field : nullptr; }))

    for (objc::ObjcClass* cls : {g_cls_fx_temporal_desc, g_cls_fx_spatial_desc}) {
        objc::register_method(cls, "init", default_init_imp<D>());
        CYP_FX_U64(cls, D, "colorTextureFormat", "setColorTextureFormat:", color_fmt);
        CYP_FX_U64(cls, D, "depthTextureFormat", "setDepthTextureFormat:", depth_fmt);
        CYP_FX_U64(cls, D, "motionTextureFormat", "setMotionTextureFormat:", motion_fmt);
        CYP_FX_U64(cls, D, "outputTextureFormat", "setOutputTextureFormat:", output_fmt);
        CYP_FX_U64(cls, D, "reactiveMaskTextureFormat", "setReactiveMaskTextureFormat:", reactive_fmt);
        CYP_FX_U64(cls, D, "inputWidth", "setInputWidth:", in_w);
        CYP_FX_U64(cls, D, "inputHeight", "setInputHeight:", in_h);
        CYP_FX_U64(cls, D, "outputWidth", "setOutputWidth:", out_w);
        CYP_FX_U64(cls, D, "outputHeight", "setOutputHeight:", out_h);
        CYP_FX_U64(cls, D, "colorProcessingMode", "setColorProcessingMode:", color_processing_mode);
        CYP_FX_BOOL(cls, D, "isAutoExposureEnabled", "autoExposureEnabled", "setAutoExposureEnabled:", auto_exposure);
        CYP_FX_BOOL(cls, D, "isInputContentPropertiesEnabled", "inputContentPropertiesEnabled",
                    "setInputContentPropertiesEnabled:", content_props);
        CYP_FX_BOOL(cls, D, "isReactiveMaskTextureEnabled", "reactiveMaskTextureEnabled",
                    "setReactiveMaskTextureEnabled:", reactive_enabled);
        CYP_FX_BOOL(cls, D, "requiresSynchronousInitialization", "requiresSynchronousInitialization",
                    "setRequiresSynchronousInitialization:", sync_init);
        CYP_FX_F32(cls, D, "inputContentMinScale", "setInputContentMinScale:", min_scale);
        CYP_FX_F32(cls, D, "inputContentMaxScale", "setInputContentMaxScale:", max_scale);
        objc::register_class_method(cls, "supportsDevice:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, void*) -> bool { return true; }));
        objc::register_class_method(cls, "supportedInputContentMinScaleForDevice:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, void*) -> float { return 1.0f; }));
        objc::register_class_method(cls, "supportedInputContentMaxScaleForDevice:",
            reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, void*) -> float { return 3.0f; }));
    }

    // -newTemporalScalerWithDevice: / -newSpatialScalerWithDevice: (+ the ...compiler: forms of macOS 26).
    static auto make_scaler = [](D* d, bool temporal) -> void* {
        if (!d) return nullptr;
        S* s = alloc_with_defaults<S>(temporal ? g_cls_fx_temporal : g_cls_fx_spatial);
        if (!s) return nullptr;
        const objc::ObjcObject hdr = *static_cast<objc::ObjcObject*>(&s->desc);
        s->desc = *d;
        *static_cast<objc::ObjcObject*>(&s->desc) = hdr;
        s->temporal = temporal;
        s->reset = true;
        CYP_LOGI(kTag,
                 "MTLFX: new %s scaler in=%llux%llu out=%llux%llu fmt color=%llu depth=%llu motion=%llu out=%llu "
                 "autoExposure=%d contentProps=%d scale=[%.2f,%.2f] reactive=%d",
                 temporal ? "temporal" : "spatial", static_cast<unsigned long long>(d->in_w),
                 static_cast<unsigned long long>(d->in_h), static_cast<unsigned long long>(d->out_w),
                 static_cast<unsigned long long>(d->out_h), static_cast<unsigned long long>(d->color_fmt),
                 static_cast<unsigned long long>(d->depth_fmt), static_cast<unsigned long long>(d->motion_fmt),
                 static_cast<unsigned long long>(d->output_fmt), d->auto_exposure ? 1 : 0, d->content_props ? 1 : 0,
                 d->min_scale, d->max_scale, d->reactive_enabled ? 1 : 0);
        return s;
    };
    objc::register_method(g_cls_fx_temporal_desc, "newTemporalScalerWithDevice:",
        reinterpret_cast<objc::IMP>(+[](D* d, objc::SEL, void*) -> void* { return make_scaler(d, true); }));
    objc::register_method(g_cls_fx_temporal_desc, "newTemporalScalerWithDevice:compiler:",
        reinterpret_cast<objc::IMP>(+[](D* d, objc::SEL, void*, void*) -> void* { return make_scaler(d, true); }));
    objc::register_method(g_cls_fx_spatial_desc, "newSpatialScalerWithDevice:",
        reinterpret_cast<objc::IMP>(+[](D* d, objc::SEL, void*) -> void* { return make_scaler(d, false); }));
    objc::register_method(g_cls_fx_spatial_desc, "newSpatialScalerWithDevice:compiler:",
        reinterpret_cast<objc::IMP>(+[](D* d, objc::SEL, void*, void*) -> void* { return make_scaler(d, false); }));

    for (objc::ObjcClass* cls : {g_cls_fx_temporal, g_cls_fx_spatial}) {
        CYP_FX_OBJ(cls, S, CypMTLTexture, "colorTexture", "setColorTexture:", color);
        CYP_FX_OBJ(cls, S, CypMTLTexture, "depthTexture", "setDepthTexture:", depth);
        CYP_FX_OBJ(cls, S, CypMTLTexture, "motionTexture", "setMotionTexture:", motion);
        CYP_FX_OBJ(cls, S, CypMTLTexture, "outputTexture", "setOutputTexture:", output);
        CYP_FX_OBJ(cls, S, CypMTLTexture, "exposureTexture", "setExposureTexture:", exposure);
        CYP_FX_OBJ(cls, S, CypMTLTexture, "reactiveMaskTexture", "setReactiveMaskTexture:", reactive);
        CYP_FX_OBJ(cls, S, void, "fence", "setFence:", fence);
        CYP_FX_F32(cls, S, "preExposure", "setPreExposure:", pre_exposure);
        CYP_FX_F32(cls, S, "jitterOffsetX", "setJitterOffsetX:", jitter_x);
        CYP_FX_F32(cls, S, "jitterOffsetY", "setJitterOffsetY:", jitter_y);
        CYP_FX_F32(cls, S, "motionVectorScaleX", "setMotionVectorScaleX:", mv_scale_x);
        CYP_FX_F32(cls, S, "motionVectorScaleY", "setMotionVectorScaleY:", mv_scale_y);
        CYP_FX_BOOL(cls, S, "reset", "reset", "setReset:", reset);
        CYP_FX_BOOL(cls, S, "isDepthReversed", "depthReversed", "setDepthReversed:", depth_reversed);
        CYP_FX_U64(cls, S, "inputContentWidth", "setInputContentWidth:", content_w);
        CYP_FX_U64(cls, S, "inputContentHeight", "setInputContentHeight:", content_h);
        objc::register_method(cls, "inputWidth", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.in_w : 0; }));
        objc::register_method(cls, "inputHeight", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.in_h : 0; }));
        objc::register_method(cls, "outputWidth", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.out_w : 0; }));
        objc::register_method(cls, "outputHeight", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.out_h : 0; }));
        objc::register_method(cls, "colorTextureFormat", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.color_fmt : 0; }));
        objc::register_method(cls, "depthTextureFormat", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.depth_fmt : 0; }));
        objc::register_method(cls, "motionTextureFormat", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.motion_fmt : 0; }));
        objc::register_method(cls, "outputTextureFormat", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.output_fmt : 0; }));
        objc::register_method(cls, "inputContentMinScale", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> float { return s ? s->desc.min_scale : 1.0f; }));
        objc::register_method(cls, "inputContentMaxScale", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> float { return s ? s->desc.max_scale : 1.0f; }));
        objc::register_method(cls, "colorProcessingMode", reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL) -> uint64_t { return s ? s->desc.color_processing_mode : 0; }));
        // MTLTextureUsage the textures need: inputs ShaderRead (1), output ShaderRead|ShaderWrite|RenderTarget (7).
        for (const char* sel : {"colorTextureUsage", "depthTextureUsage", "motionTextureUsage", "reactiveTextureUsage",
                                "exposureTextureUsage"}) {
            objc::register_method(cls, sel, reinterpret_cast<objc::IMP>(+[](S*, objc::SEL) -> uint64_t { return 1; }));
        }
        objc::register_method(cls, "outputTextureUsage", reinterpret_cast<objc::IMP>(+[](S*, objc::SEL) -> uint64_t { return 7; }));
        objc::register_method(cls, "encodeToCommandBuffer:",
            reinterpret_cast<objc::IMP>(+[](S* s, objc::SEL, CypMTLCommandBuffer* cb) { if (s) mtlfx::encode(s, cb); }));
    }

    // MTLFXFrameInterpolatorDescriptor / frame interpolator (docs/metalfx_frame_interpolation.md, stage 1).
    using FD = CypMTLFXFrameInterpolatorDescriptor;
    using FI = CypMTLFXFrameInterpolator;
    g_cls_fx_interp_desc = objc::register_class("MTLFXFrameInterpolatorDescriptor", nsobj, sizeof(FD));
    g_cls_fx_interp = objc::register_class("CypMTLFXFrameInterpolator", nsobj, sizeof(FI));
    objc::register_method(g_cls_fx_interp_desc, "init", default_init_imp<FD>());
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "colorTextureFormat", "setColorTextureFormat:", color_fmt);
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "depthTextureFormat", "setDepthTextureFormat:", depth_fmt);
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "motionTextureFormat", "setMotionTextureFormat:", motion_fmt);
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "outputTextureFormat", "setOutputTextureFormat:", output_fmt);
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "uiTextureFormat", "setUITextureFormat:", ui_fmt);
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "inputWidth", "setInputWidth:", in_w);
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "inputHeight", "setInputHeight:", in_h);
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "outputWidth", "setOutputWidth:", out_w);
    CYP_FX_U64(g_cls_fx_interp_desc, FD, "outputHeight", "setOutputHeight:", out_h);
    CYP_FX_OBJ(g_cls_fx_interp_desc, FD, CypMTLFXScaler, "scaler", "setScaler:", scaler);
    objc::register_class_method(g_cls_fx_interp_desc, "supportsDevice:",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, void*) -> bool { return true; }));
    objc::register_class_method(g_cls_fx_interp_desc, "supportsMetal4FX:",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL, void*) -> bool { return false; }));
    static auto make_interpolator = [](FD* d) -> void* {
        if (!d) return nullptr;
        FI* f = alloc_with_defaults<FI>(g_cls_fx_interp);
        if (!f) return nullptr;
        const objc::ObjcObject hdr = *static_cast<objc::ObjcObject*>(&f->desc);
        f->desc = *d;
        *static_cast<objc::ObjcObject*>(&f->desc) = hdr;
        f->reset = true;
        f->id = g_stat_mtlfx_interp_created.fetch_add(1, std::memory_order_relaxed) + 1;
        if (f->id <= 8 || (f->id & (f->id - 1)) == 0) {
            const CypMTLFXScaler* s = d->scaler;
            CYP_LOGI(kTag,
                     "MTLFX: new frame interpolator #%llu in=%llux%llu out=%llux%llu fmt color=%llu depth=%llu motion=%llu "
                     "out=%llu ui=%llu scaler=%s%s",
                     static_cast<unsigned long long>(f->id), static_cast<unsigned long long>(mtlfx::interp_in_w(f)),
                     static_cast<unsigned long long>(mtlfx::interp_in_h(f)),
                     static_cast<unsigned long long>(mtlfx::interp_out_w(f)),
                     static_cast<unsigned long long>(mtlfx::interp_out_h(f)), static_cast<unsigned long long>(d->color_fmt),
                     static_cast<unsigned long long>(d->depth_fmt), static_cast<unsigned long long>(d->motion_fmt),
                     static_cast<unsigned long long>(d->output_fmt), static_cast<unsigned long long>(d->ui_fmt),
                     s ? (s->temporal ? "temporal" : "spatial") : "none",
                     f->id > 8 ? " (re-created again: the game found its sizes or format different)" : "");
        }
        return f;
    };
    objc::register_method(g_cls_fx_interp_desc, "newFrameInterpolatorWithDevice:",
        reinterpret_cast<objc::IMP>(+[](FD* d, objc::SEL, void*) -> void* { return make_interpolator(d); }));
    objc::register_method(g_cls_fx_interp_desc, "newFrameInterpolatorWithDevice:compiler:",
        reinterpret_cast<objc::IMP>(+[](FD* d, objc::SEL, void*, void*) -> void* { return make_interpolator(d); }));

    CYP_FX_OBJ(g_cls_fx_interp, FI, CypMTLTexture, "colorTexture", "setColorTexture:", color);
    CYP_FX_OBJ(g_cls_fx_interp, FI, CypMTLTexture, "prevColorTexture", "setPrevColorTexture:", prev_color);
    CYP_FX_OBJ(g_cls_fx_interp, FI, CypMTLTexture, "depthTexture", "setDepthTexture:", depth);
    CYP_FX_OBJ(g_cls_fx_interp, FI, CypMTLTexture, "motionTexture", "setMotionTexture:", motion);
    CYP_FX_OBJ(g_cls_fx_interp, FI, CypMTLTexture, "outputTexture", "setOutputTexture:", output);
    CYP_FX_OBJ(g_cls_fx_interp, FI, CypMTLTexture, "uiTexture", "setUITexture:", ui);
    CYP_FX_OBJ(g_cls_fx_interp, FI, void, "fence", "setFence:", fence);
    CYP_FX_F32(g_cls_fx_interp, FI, "deltaTime", "setDeltaTime:", delta_time);
    CYP_FX_F32(g_cls_fx_interp, FI, "nearPlane", "setNearPlane:", near_plane);
    CYP_FX_F32(g_cls_fx_interp, FI, "farPlane", "setFarPlane:", far_plane);
    CYP_FX_F32(g_cls_fx_interp, FI, "fieldOfView", "setFieldOfView:", fov);
    CYP_FX_F32(g_cls_fx_interp, FI, "aspectRatio", "setAspectRatio:", aspect);
    CYP_FX_F32(g_cls_fx_interp, FI, "motionVectorScaleX", "setMotionVectorScaleX:", mv_scale_x);
    CYP_FX_F32(g_cls_fx_interp, FI, "motionVectorScaleY", "setMotionVectorScaleY:", mv_scale_y);
    CYP_FX_F32(g_cls_fx_interp, FI, "jitterOffsetX", "setJitterOffsetX:", jitter_x);
    CYP_FX_F32(g_cls_fx_interp, FI, "jitterOffsetY", "setJitterOffsetY:", jitter_y);
    CYP_FX_BOOL(g_cls_fx_interp, FI, "shouldResetHistory", "shouldResetHistory", "setShouldResetHistory:", reset);
    CYP_FX_BOOL(g_cls_fx_interp, FI, "isDepthReversed", "depthReversed", "setDepthReversed:", depth_reversed);
    CYP_FX_BOOL(g_cls_fx_interp, FI, "isUITextureComposited", "uiTextureComposited", "setIsUITextureComposited:",
                ui_composited);
    // simd_float4x4 arguments: a homogeneous aggregate of four float4 columns, passed in v0..v3.
    typedef float cyp_float4 __attribute__((ext_vector_type(4)));
    struct CypFloat4x4 {
        cyp_float4 c[4];
    };
    objc::register_method(g_cls_fx_interp, "setWorldToViewMatrix:",
        reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL, CypFloat4x4 m) {
            if (!f) return;
            std::memcpy(f->world_to_view, &m, sizeof(f->world_to_view));
            f->has_world_to_view = true;
        }));
    objc::register_method(g_cls_fx_interp, "setViewToClipMatrix:",
        reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL, CypFloat4x4 m) {
            if (!f) return;
            std::memcpy(f->view_to_clip, &m, sizeof(f->view_to_clip));
            f->has_view_to_clip = true;
        }));
    objc::register_method(g_cls_fx_interp, "inputWidth", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? mtlfx::interp_in_w(f) : 0; }));
    objc::register_method(g_cls_fx_interp, "inputHeight", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? mtlfx::interp_in_h(f) : 0; }));
    objc::register_method(g_cls_fx_interp, "outputWidth", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? mtlfx::interp_out_w(f) : 0; }));
    objc::register_method(g_cls_fx_interp, "outputHeight", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? mtlfx::interp_out_h(f) : 0; }));
    objc::register_method(g_cls_fx_interp, "colorTextureFormat", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? f->desc.color_fmt : 0; }));
    objc::register_method(g_cls_fx_interp, "depthTextureFormat", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? f->desc.depth_fmt : 0; }));
    objc::register_method(g_cls_fx_interp, "motionTextureFormat", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? f->desc.motion_fmt : 0; }));
    objc::register_method(g_cls_fx_interp, "outputTextureFormat", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? f->desc.output_fmt : 0; }));
    objc::register_method(g_cls_fx_interp, "uiTextureFormat", reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL) -> uint64_t { return f ? f->desc.ui_fmt : 0; }));
    for (const char* sel : {"colorTextureUsage", "prevColorTextureUsage", "depthTextureUsage", "motionTextureUsage",
                            "uiTextureUsage"}) {
        objc::register_method(g_cls_fx_interp, sel, reinterpret_cast<objc::IMP>(+[](FI*, objc::SEL) -> uint64_t { return 1; }));
    }
    objc::register_method(g_cls_fx_interp, "outputTextureUsage", reinterpret_cast<objc::IMP>(+[](FI*, objc::SEL) -> uint64_t { return 7; }));
    objc::register_method(g_cls_fx_interp, "encodeToCommandBuffer:",
        reinterpret_cast<objc::IMP>(+[](FI* f, objc::SEL, CypMTLCommandBuffer* cb) { if (f) mtlfx::interpolate_encode(f, cb); }));
#undef CYP_FX_U64
#undef CYP_FX_BOOL
#undef CYP_FX_F32
#undef CYP_FX_OBJ
}

void storage_write_selftest() {
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return;
    // glslc -O of: layout(local_size_x=4, local_size_y=4) in; layout(binding=0) uniform writeonly image2DArray img;
    // void main() { imageStore(img, ivec3(gl_GlobalInvocationID.xy, 0), vec4(0.5, 0.25, 0.125, 1.0)); }
    static const uint32_t kSpv[] = {
        0x07230203, 0x00010300, 0x000d000a, 0x00000023, 0x00000000, 0x00020011, 0x00000001, 0x00020011,
        0x00000038, 0x0006000b, 0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e,
        0x00000000, 0x00000001, 0x0006000f, 0x00000005, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000e,
        0x00060010, 0x00000004, 0x00000011, 0x00000004, 0x00000004, 0x00000001, 0x00040047, 0x00000009,
        0x00000022, 0x00000000, 0x00040047, 0x00000009, 0x00000021, 0x00000000, 0x00030047, 0x00000009,
        0x00000019, 0x00040047, 0x0000000e, 0x0000000b, 0x0000001c, 0x00040047, 0x00000022, 0x0000000b,
        0x00000019, 0x00020013, 0x00000002, 0x00030021, 0x00000003, 0x00000002, 0x00030016, 0x00000006,
        0x00000020, 0x00090019, 0x00000007, 0x00000006, 0x00000001, 0x00000000, 0x00000001, 0x00000000,
        0x00000002, 0x00000000, 0x00040020, 0x00000008, 0x00000000, 0x00000007, 0x0004003b, 0x00000008,
        0x00000009, 0x00000000, 0x00040015, 0x0000000b, 0x00000020, 0x00000000, 0x00040017, 0x0000000c,
        0x0000000b, 0x00000003, 0x00040020, 0x0000000d, 0x00000001, 0x0000000c, 0x0004003b, 0x0000000d,
        0x0000000e, 0x00000001, 0x00040017, 0x0000000f, 0x0000000b, 0x00000002, 0x00040015, 0x00000012,
        0x00000020, 0x00000001, 0x00040017, 0x00000013, 0x00000012, 0x00000002, 0x0004002b, 0x00000012,
        0x00000015, 0x00000000, 0x00040017, 0x00000016, 0x00000012, 0x00000003, 0x00040017, 0x0000001a,
        0x00000006, 0x00000004, 0x0004002b, 0x00000006, 0x0000001b, 0x3f000000, 0x0004002b, 0x00000006,
        0x0000001c, 0x3e800000, 0x0004002b, 0x00000006, 0x0000001d, 0x3e000000, 0x0004002b, 0x00000006,
        0x0000001e, 0x3f800000, 0x0007002c, 0x0000001a, 0x0000001f, 0x0000001b, 0x0000001c, 0x0000001d,
        0x0000001e, 0x0004002b, 0x0000000b, 0x00000020, 0x00000004, 0x0004002b, 0x0000000b, 0x00000021,
        0x00000001, 0x0006002c, 0x0000000c, 0x00000022, 0x00000020, 0x00000020, 0x00000021, 0x00050036,
        0x00000002, 0x00000004, 0x00000000, 0x00000003, 0x000200f8, 0x00000005, 0x0004003d, 0x00000007,
        0x0000000a, 0x00000009, 0x0004003d, 0x0000000c, 0x00000010, 0x0000000e, 0x0007004f, 0x0000000f,
        0x00000011, 0x00000010, 0x00000010, 0x00000000, 0x00000001, 0x0004007c, 0x00000013, 0x00000014,
        0x00000011, 0x00050051, 0x00000012, 0x00000017, 0x00000014, 0x00000000, 0x00050051, 0x00000012,
        0x00000018, 0x00000014, 0x00000001, 0x00060050, 0x00000016, 0x00000019, 0x00000017, 0x00000018,
        0x00000015, 0x00040063, 0x0000000a, 0x00000019, 0x0000001f, 0x000100fd, 0x00010038};
    VkDevice dev = g_vk->device();
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sizeof(kSpv);
    smci.pCode = kSpv;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.bindingCount = 1;
    dlci.pBindings = &b;
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &smci, nullptr, &sm) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &dsl) != VK_SUCCESS) {
        CYP_LOGW(kTag, "STORAGE SELFTEST: shader module / set layout creation failed");
        return;
    }
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm,
                  "main", nullptr};
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 8};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = 8;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &ps;
    if (vkCreatePipelineLayout(dev, &plci, nullptr, &pl) == VK_SUCCESS &&
        (cpci.layout = pl, vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe)) == VK_SUCCESS &&
        vkCreateDescriptorPool(dev, &dpci, nullptr, &pool) == VK_SUCCESS) {
        constexpr uint32_t kDim = 64;
        const VkFormat formats[] = {VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_R16G16B16A16_SFLOAT,
                                    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_A2B10G10R10_UNORM_PACK32};
        for (VkFormat f : formats) {
            if (!format_supports_storage(f)) {
                CYP_LOGI(kTag, "STORAGE SELFTEST VkFormat %d: no STORAGE_IMAGE support, skipped", static_cast<int>(f));
                continue;
            }
            vk::VkAllocatedImage img{};
            vk::VkAllocatedBuffer rb{};
            const VkImageUsageFlags u = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                        VK_IMAGE_USAGE_STORAGE_BIT;
            if (!g_vk->create_image(kDim, kDim, 1, 1, f, u, VK_IMAGE_ASPECT_COLOR_BIT, img) ||
                !g_vk->create_buffer(4 * 16, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, rb) ||
                !rb.mapped) {
                CYP_LOGW(kTag, "STORAGE SELFTEST VkFormat %d: image/buffer creation failed", static_cast<int>(f));
                if (img.image) g_vk->destroy_image(img);
                if (rb.buffer) g_vk->destroy_buffer(rb);
                continue;
            }
            std::memset(rb.mapped, 0xCD, 4 * 16);
            VkImageView sv = create_2d_array_view(img.image, f, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
            VkDescriptorSet set = VK_NULL_HANDLE;
            VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
            dsai.descriptorPool = pool;
            dsai.descriptorSetCount = 1;
            dsai.pSetLayouts = &dsl;
            if (sv != VK_NULL_HANDLE && vkAllocateDescriptorSets(dev, &dsai, &set) == VK_SUCCESS) {
                VkDescriptorImageInfo dii{VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
                VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
                w.dstSet = set;
                w.descriptorCount = 1;
                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                w.pImageInfo = &dii;
                vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
                VkCommandBuffer cmd = g_vk->begin_one_time_commands();
                cmd_transition_image(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, VK_IMAGE_LAYOUT_UNDEFINED,
                                     VK_IMAGE_LAYOUT_GENERAL);
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, nullptr);
                vkCmdDispatch(cmd, kDim / 4, kDim / 4, 1);
                VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                ib.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                ib.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
                ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                ib.image = img.image;
                ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &ib);
                VkBufferImageCopy regions[4];
                const int32_t xy[4][2] = {{0, 0}, {kDim - 1, 0}, {kDim / 2, kDim / 2}, {kDim - 1, kDim - 1}};
                for (int i = 0; i < 4; ++i) {
                    regions[i] = {};
                    regions[i].bufferOffset = 16u * i;
                    regions[i].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    regions[i].imageOffset = {xy[i][0], xy[i][1], 0};
                    regions[i].imageExtent = {1, 1, 1};
                }
                vkCmdCopyImageToBuffer(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb.buffer, 4, regions);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0,
                                     nullptr, 0, nullptr);
                g_vk->end_one_time_commands(cmd);
                std::string res;
                bool ok = true;
                for (int i = 0; i < 4; ++i) {
                    float v[4] = {0, 0, 0, 0};
                    const uint8_t* p = static_cast<const uint8_t*>(rb.mapped) + 16 * i;
                    const uint32_t nch = frame_probe::decode(f, p, v);
                    char t[96];
                    std::snprintf(t, sizeof(t), " (%.4g %.4g %.4g %.4g)", v[0], v[1], v[2], v[3]);
                    res += t;
                    const float want[4] = {0.5f, 0.25f, 0.125f, 1.0f};
                    for (uint32_t c = 0; c < nch && c < 4; ++c) {
                        if (std::fabs(v[c] - want[c]) > 0.01f) ok = false;
                    }
                }
                if (ok) {
                    CYP_LOGI(kTag, "STORAGE SELFTEST VkFormat %d: OK%s", static_cast<int>(f), res.c_str());
                } else {
                    CYP_LOGE(kTag, "STORAGE SELFTEST VkFormat %d: FAILED, wrote (0.5 0.25 0.125 1), read back%s",
                             static_cast<int>(f), res.c_str());
                }
            } else {
                CYP_LOGW(kTag, "STORAGE SELFTEST VkFormat %d: storage view / descriptor set unavailable",
                         static_cast<int>(f));
            }
            if (sv != VK_NULL_HANDLE) vkDestroyImageView(dev, sv, nullptr);
            g_vk->destroy_image(img);
            g_vk->destroy_buffer(rb);
        }
    } else {
        CYP_LOGW(kTag, "STORAGE SELFTEST: pipeline creation failed");
    }
    if (pool) vkDestroyDescriptorPool(dev, pool, nullptr);
    if (pipe) vkDestroyPipeline(dev, pipe, nullptr);
    if (pl) vkDestroyPipelineLayout(dev, pl, nullptr);
    vkDestroyDescriptorSetLayout(dev, dsl, nullptr);
    vkDestroyShaderModule(dev, sm, nullptr);
}

// One VkPipelineCache file per driver build: <dir>/vk_pipeline_cache[_ir3-x].<pipelineCacheUUID>.bin. A single file
// shared by the stock driver and the Turnip builds was rejected (header mismatch) and then overwritten every time the
// driver changed, so each switch cost a cold 37 s warm-up (logs 182639, 185457). Caches of other drivers are kept,
// the least recently written beyond kKeepOtherDrivers are deleted (each holds up to ~150 MB).
void key_pipeline_cache_by_driver() {
    std::string& p = g_debug_opts.pipeline_cache_path;
    if (p.empty() || !g_vk || g_vk->physical_device() == VK_NULL_HANDLE) return;
    namespace fs = std::filesystem;
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(g_vk->physical_device(), &props);
    char uuid[2 * VK_UUID_SIZE + 1] = {};
    for (uint32_t i = 0; i < VK_UUID_SIZE; ++i) {
        std::snprintf(uuid + 2 * i, 3, "%02x", static_cast<unsigned>(props.pipelineCacheUUID[i]));
    }
    const fs::path orig(p);
    const std::string base = orig.stem().string();  // vk_pipeline_cache or vk_pipeline_cache_ir3-<flag>
    const fs::path dir = orig.parent_path();
    p = (dir / (base + "." + uuid + orig.extension().string())).string();
    CYP_LOGI(kTag, "Pipeline cache file for this driver (%s, driverVersion 0x%x, pipelineCacheUUID %s): %s",
             props.deviceName, props.driverVersion, uuid, p.c_str());

    constexpr size_t kKeepOtherDrivers = 2;
    std::vector<std::pair<fs::file_time_type, fs::path>> others;
    std::error_code ec;
    for (const auto& ent : fs::directory_iterator(dir, ec)) {
        const std::string n = ent.path().filename().string();
        if (ent.path().extension() != ".bin" || n.rfind("vk_pipeline_cache", 0) != 0 || ent.path() == fs::path(p)) continue;
        std::error_code tec;
        others.emplace_back(fs::last_write_time(ent.path(), tec), ent.path());
    }
    std::sort(others.begin(), others.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = kKeepOtherDrivers; i < others.size(); ++i) {
        std::error_code rec;
        const auto sz = fs::file_size(others[i].second, rec);
        fs::remove(others[i].second, rec);
        fs::path warmed = others[i].second;
        fs::remove(warmed.replace_extension(".warmed.txt"), rec);
        CYP_LOGI(kTag, "Pipeline cache of another driver removed (keeping the %zu newest): %s (%llu KiB)",
                 kKeepOtherDrivers, others[i].second.string().c_str(),
                 static_cast<unsigned long long>(sz == static_cast<std::uintmax_t>(-1) ? 0 : sz / 1024));
    }
}

void register_metal_framework(loader::SymbolResolver& resolver, vk::VkContext* vk_ctx) {
    g_vk = vk_ctx;
    if (g_vk && g_debug_opts.perf_diagnostics) install_vk_call_accounting();
    log_format_capabilities();
    storage_write_selftest();
    key_pipeline_cache_by_driver();
    if (g_vk && !g_debug_opts.pipeline_cache_path.empty()) {
        g_pipeline_cache_loaded.store(g_vk->load_pipeline_cache(g_debug_opts.pipeline_cache_path));
        if (g_perf_diag && g_vk->supports_executable_stats()) load_hot_pipelines();
    }
    objc::ObjcClass* nsobj = objc::lookup_class("NSObject");

    g_cls_device = objc::register_class("CypMTLDevice", nsobj, sizeof(CypMTLDevice));
    objc::register_method(g_cls_device, "name", reinterpret_cast<objc::IMP>(&dev_name));
    objc::register_method(g_cls_device, "registryID", reinterpret_cast<objc::IMP>(&dev_registry_id));
    objc::register_method(g_cls_device, "newCommandQueue", reinterpret_cast<objc::IMP>(&dev_new_command_queue));
    objc::register_method(g_cls_device, "newCommandQueueWithMaxCommandBufferCount:", reinterpret_cast<objc::IMP>(&dev_new_command_queue_max));
    objc::register_method(g_cls_device, "supportsFamily:", reinterpret_cast<objc::IMP>(&dev_supports_family));
    objc::register_method(g_cls_device, "supportsFeatureSet:", reinterpret_cast<objc::IMP>(&dev_supports_feature_set));
    objc::register_method(g_cls_device, "recommendedMaxWorkingSetSize", reinterpret_cast<objc::IMP>(&dev_max_working_set));
    objc::register_method(g_cls_device, "currentAllocatedSize", reinterpret_cast<objc::IMP>(&dev_cur_alloc));
    objc::register_method(g_cls_device, "maxBufferLength", reinterpret_cast<objc::IMP>(&dev_max_buf_len));
    objc::register_method(g_cls_device, "maxThreadgroupMemoryLength", reinterpret_cast<objc::IMP>(&dev_max_tg_mem));
    objc::register_method(g_cls_device, "maxThreadsPerThreadgroup", reinterpret_cast<objc::IMP>(&dev_max_threads_tg));
    objc::register_method(g_cls_device, "hasUnifiedMemory", reinterpret_cast<objc::IMP>(&dev_has_unified_memory));
    objc::register_method(g_cls_device, "isUnifiedMemory", reinterpret_cast<objc::IMP>(&dev_has_unified_memory));
    objc::register_method(g_cls_device, "isLowPower", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "isHeadless", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "isRemovable", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "argumentBuffersSupport", reinterpret_cast<objc::IMP>(&dev_arg_buf_tier));
    objc::register_method(g_cls_device, "maxArgumentBufferSamplerCount", reinterpret_cast<objc::IMP>(&dev_max_arg_samplers));
    objc::register_method(g_cls_device, "readWriteTextureSupport", reinterpret_cast<objc::IMP>(&dev_rw_tex_tier));
    objc::register_method(g_cls_device, "areProgrammableSamplePositionsSupported", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "areRasterOrderGroupsSupported", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "isDepth24Stencil8PixelFormatSupported", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "areBarycentricCoordsSupported", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "supportsShaderBarycentricCoordinates", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "isBCTextureCompressionSupported", reinterpret_cast<objc::IMP>(&dev_ret_true));
    objc::register_method(g_cls_device, "supportsBCTextureCompression", reinterpret_cast<objc::IMP>(&dev_ret_true));
    objc::register_method(g_cls_device, "supports32BitFloatFiltering", reinterpret_cast<objc::IMP>(&dev_ret_true));
    objc::register_method(g_cls_device, "supports32BitMSAA", reinterpret_cast<objc::IMP>(&dev_ret_true));
    objc::register_method(g_cls_device, "supportsPullModelInterpolation", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "supportsQueryTextureLOD", reinterpret_cast<objc::IMP>(&dev_ret_true));
    objc::register_method(g_cls_device, "supportsRaytracing", reinterpret_cast<objc::IMP>(&dev_supports_raytracing));
    objc::register_method(g_cls_device, "supportsDynamicLibraries", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "supportsRenderDynamicLibraries", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "supportsFunctionPointers", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "supportsPrimitiveMotionBlur", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "supportsCounterSampling:", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "supportsVertexAmplificationCount:", reinterpret_cast<objc::IMP>(&dev_ret_false));
    objc::register_method(g_cls_device, "supportsTextureSampleCount:", reinterpret_cast<objc::IMP>(&dev_supports_sample_count));
    objc::register_method(g_cls_device, "minimumLinearTextureAlignmentForPixelFormat:", reinterpret_cast<objc::IMP>(&dev_min_align));
    objc::register_method(g_cls_device, "minimumTextureBufferAlignmentForPixelFormat:", reinterpret_cast<objc::IMP>(&dev_min_align));
    objc::register_method(g_cls_device, "newBufferWithLength:options:", reinterpret_cast<objc::IMP>(&dev_new_buffer_len));
    objc::register_method(g_cls_device, "newBufferWithBytes:length:options:", reinterpret_cast<objc::IMP>(&dev_new_buffer_bytes));
    objc::register_method(g_cls_device, "heapBufferSizeAndAlignWithLength:options:", reinterpret_cast<objc::IMP>(&dev_heap_size_and_align));
    objc::register_method(g_cls_device, "heapTextureSizeAndAlignWithDescriptor:", reinterpret_cast<objc::IMP>(&dev_heap_tex_size_and_align));
    objc::register_method(g_cls_device, "newFence", reinterpret_cast<objc::IMP>(&dev_new_opaque_obj));
    objc::register_method(g_cls_device, "newEvent", reinterpret_cast<objc::IMP>(&dev_new_opaque_obj));
    objc::register_method(g_cls_device, "newTextureWithDescriptor:", reinterpret_cast<objc::IMP>(&dev_new_texture));
    objc::register_method(g_cls_device, "newDefaultLibrary", reinterpret_cast<objc::IMP>(&dev_new_default_library));
    objc::register_method(g_cls_device, "newDefaultLibraryWithBundle:error:", reinterpret_cast<objc::IMP>(&dev_new_default_library_bundle));
    objc::register_method(g_cls_device, "newLibraryWithData:error:", reinterpret_cast<objc::IMP>(&dev_new_library_with_data));
    objc::register_method(g_cls_device, "newLibraryWithFile:error:", reinterpret_cast<objc::IMP>(&dev_new_library_with_file));
    objc::register_method(g_cls_device, "newLibraryWithURL:error:", reinterpret_cast<objc::IMP>(&dev_new_library_with_url));
    objc::register_method(g_cls_device, "newLibraryWithSource:options:error:", reinterpret_cast<objc::IMP>(&dev_new_library_with_source));
    struct ExtraMetalTypes {
        struct HeapDesc : objc::ObjcObject {
            uint64_t type = 0;
            uint64_t size = 0;
            uint64_t resource_options = 0;
            uint64_t sparse_page_size = 0;
        };
        struct Heap : objc::ObjcObject {
            CypMTLDevice* device = nullptr;
            uint64_t type = 0;
            uint64_t size = 0;
            uint64_t used_size = 0;
            uint64_t storage_mode = 0;
            std::string label;
        };
        struct SamplerDesc : objc::ObjcObject {
            uint64_t min_filter = 0;
            uint64_t mag_filter = 0;
            uint64_t mip_filter = 0;
            uint64_t max_anisotropy = 1;
            uint64_t s_addr = 0;
            uint64_t t_addr = 0;
            uint64_t r_addr = 0;
            uint64_t border_color = 0;
            bool norm_coords = true;
            float lod_min = 0.0f;
            float lod_max = 1000.0f;
            float lod_bias = 0.0f;
            bool lod_avg = false;
            uint64_t compare_fn = 0;
            uint64_t reduction_mode = 0;
            bool support_arg_buf = false;
            std::string label;
        };
        struct SamplerState : objc::ObjcObject {
            CypMTLDevice* device = nullptr;
            uint64_t gpu_id = 0x20000001ULL;
            VkSampler vk_sampler = VK_NULL_HANDLE;
            VkSampler vk_sampler_cmp = VK_NULL_HANDLE;  // compareEnable twin for sample_compare (binding 7)
        };
        struct SharedEvent : objc::ObjcObject {
            CypMTLDevice* device = nullptr;
            std::atomic<uint64_t> signaled_value{0};
        };
        struct BlitEncoder : objc::ObjcObject {
            CypMTLCommandBuffer* cmd_buf = nullptr;
        };
        struct StencilDesc : objc::ObjcObject {
            uint64_t stencil_cmp = 7;
            uint64_t stencil_fail = 0;
            uint64_t depth_fail = 0;
            uint64_t pass_op = 0;
            uint32_t read_mask = 0xFFFFFFFFu;
            uint32_t write_mask = 0xFFFFFFFFu;
        };
        struct DepthStencilDesc : objc::ObjcObject {
            uint64_t depth_cmp = 7;  // MTLCompareFunctionAlways
            bool depth_write = false;
            StencilDesc* front = nullptr;
            StencilDesc* back = nullptr;
            std::string label;
        };
        struct DepthStencilState : objc::ObjcObject {
            CypMTLDevice* device = nullptr;
            std::string label;
            DepthStencilValues vals;
        };
        // frontFaceStencil / backFaceStencil: the descriptor owns its stencil descriptors (Metal copies on set;
        // metal-cpp code also mutates the object the getter returns).
        static StencilDesc* ds_desc_face(DepthStencilDesc* d, bool back) {
            StencilDesc*& f = back ? d->back : d->front;
            if (!f) f = alloc_with_defaults<StencilDesc>(cls_stencil_desc());
            return f;
        }
        static void ds_desc_set_face(DepthStencilDesc* d, bool back, const StencilDesc* src) {
            StencilDesc* f = ds_desc_face(d, back);
            if (f == src) return;
            const StencilDesc defaults{};
            const StencilDesc& s = src ? *src : defaults;
            f->stencil_cmp = s.stencil_cmp;
            f->stencil_fail = s.stencil_fail;
            f->depth_fail = s.depth_fail;
            f->pass_op = s.pass_op;
            f->read_mask = s.read_mask;
            f->write_mask = s.write_mask;
        }
        static StencilFace stencil_face_of(const StencilDesc* s) {
            StencilFace f;
            if (!s) return f;
            f.cmp = static_cast<uint32_t>(s->stencil_cmp & 7);
            f.fail = static_cast<uint32_t>(s->stencil_fail & 7);
            f.depth_fail = static_cast<uint32_t>(s->depth_fail & 7);
            f.pass = static_cast<uint32_t>(s->pass_op & 7);
            f.read_mask = s->read_mask;
            f.write_mask = s->write_mask;
            return f;
        }
        struct ComputePipelineDesc : objc::ObjcObject {
            CypMTLFunction* compute_fn = nullptr;
            bool thread_group_size_is_multiple = false;
            uint64_t max_total_threads = 1024;
            std::string label;
            objc::ObjcObject* linked = nullptr;  // retained MTLLinkedFunctions (ray tracing kernels)
        };
        static void cpd_dtor(objc::ObjcObject* o) {
            auto* d = static_cast<ComputePipelineDesc*>(o);
            hold_function(d->compute_fn, nullptr);
            if (d->linked) objc::release_object(d->linked);
            d->linked = nullptr;
        }

        static objc::ObjcClass*& cls_heap_desc() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_heap() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_sampler_desc() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_sampler() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_shared_event() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_blit_enc() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_stencil_desc() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_ds_desc() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_ds_state() { static objc::ObjcClass* p = nullptr; return p; }
        static objc::ObjcClass*& cls_compute_desc() { static objc::ObjcClass* p = nullptr; return p; }
        static std::atomic<uint64_t>& next_sampler_id() { static std::atomic<uint64_t> n{0x20000002ULL}; return n; }

        static void* hd_copy(HeapDesc* s, objc::SEL, void*) {
            auto* d = static_cast<HeapDesc*>(objc::alloc_object(cls_heap_desc(), sizeof(HeapDesc)));
            if (s) {
                d->type = s->type;
                d->size = s->size;
                d->resource_options = s->resource_options;
                d->sparse_page_size = s->sparse_page_size;
            }
            return d;
        }
        static void* dev_new_heap(CypMTLDevice* dev, objc::SEL, HeapDesc* hd) {
            auto* h = static_cast<Heap*>(objc::alloc_object(cls_heap(), sizeof(Heap)));
            new (&h->label) std::string();
            h->device = dev;
            if (hd) {
                h->type = hd->type;
                h->size = hd->size;
                h->storage_mode = (hd->resource_options >> 4) & 0xFULL;
            }
            CYP_LOGI(kTag, "newHeapWithDescriptor(size=%llu, type=%llu) -> %p",
                     static_cast<unsigned long long>(h->size),
                     static_cast<unsigned long long>(h->type),
                     static_cast<void*>(h));
            stage0::heap_created(h, h->size);
            heapmem::heap_created(h, h->type, h->size, h->storage_mode);
            objc::set_object_dtor(h, +[](objc::ObjcObject* o) {
                stage0::heap_gone(o);
                heapmem::heap_gone(o);
            });
            return h;
        }
        // The device makes the resource; heapmem::Scope makes create_buffer / create_image place it in the heap.
        static void* heap_new_buf(Heap* h, objc::SEL, uint64_t len, uint64_t opts) {
            if (!h || !h->device) return nullptr;
            h->used_size += len;
            heapmem::Scope in_heap(h);
            void* b = reinterpret_cast<void* (*)(void*, objc::SEL, uint64_t, uint64_t)>(objc::cyp_objc_msgSend)(
                h->device, objc::register_selector("newBufferWithLength:options:"), len, opts);
            stage0::heap_resource(h, b, len);
            if (b) {
                heapmem::Desc d;
                d.kind = 'B';
                d.usage = opts;
                heapmem::note_desc(heapmem::handle_of(static_cast<CypMTLBuffer*>(b)->vk_buf.buffer), d);
            }
            return b;
        }
        static void* heap_new_buf_off(Heap* h, objc::SEL, uint64_t len, uint64_t opts, uint64_t /*off*/) {
            return heap_new_buf(h, nullptr, len, opts);
        }
        static void* heap_new_tex(Heap* h, objc::SEL, void* td) {
            if (!h || !h->device) return nullptr;
            heapmem::Scope in_heap(h);
            auto* t = static_cast<CypMTLTexture*>(reinterpret_cast<void* (*)(void*, objc::SEL, void*)>(
                objc::cyp_objc_msgSend)(h->device, objc::register_selector("newTextureWithDescriptor:"), td));
            if (t) {
                stage0::heap_resource(h, t, t->vk_img.alloc_bytes);
                heapmem::Desc d;
                d.kind = 'T';
                d.fmt = t->mtl_pixel_format;
                d.usage = t->usage;
                d.w = static_cast<uint32_t>(t->width);
                d.h = static_cast<uint32_t>(t->height);
                d.mips = static_cast<uint32_t>(t->mipmap_level_count);
                d.layers = static_cast<uint32_t>(t->array_length);
                heapmem::note_desc(heapmem::handle_of(t->vk_img.image), d);
            }
            return t;
        }
        static void* heap_new_tex_off(Heap* h, objc::SEL, void* td, uint64_t /*off*/) {
            return heap_new_tex(h, nullptr, td);
        }
        // MTLSamplerAddressMode: ClampToEdge 0, MirrorClampToEdge 1, Repeat 2, MirrorRepeat 3, ClampToZero 4,
        // ClampToBorderColor 5.
        static VkSamplerAddressMode mtl_addr_to_vk(uint64_t m) {
            switch (m) {
                case 0: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                case 1:
                    if (g_vk && g_vk->sampler_mirror_clamp_enabled()) return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
                    {
                        static std::atomic<bool> s_warned{false};
                        if (!s_warned.exchange(true)) {
                            CYP_LOGW(kTag, "sampler MirrorClampToEdge without samplerMirrorClampToEdge: using ClampToEdge");
                        }
                    }
                    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                case 2: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
                case 3: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
                case 4:
                case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
                default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
            }
        }
        static VkCompareOp mtl_cmp_to_vk(uint64_t c) {
            switch (c) {
                case 0: return VK_COMPARE_OP_NEVER;
                case 1: return VK_COMPARE_OP_LESS;
                case 2: return VK_COMPARE_OP_EQUAL;
                case 3: return VK_COMPARE_OP_LESS_OR_EQUAL;
                case 4: return VK_COMPARE_OP_GREATER;
                case 5: return VK_COMPARE_OP_NOT_EQUAL;
                case 6: return VK_COMPARE_OP_GREATER_OR_EQUAL;
                case 7: return VK_COMPARE_OP_ALWAYS;
                default: return VK_COMPARE_OP_NEVER;
            }
        }
        static void* dev_new_sampler(CypMTLDevice* dev, objc::SEL, SamplerDesc* sd) {
            auto* s = static_cast<SamplerState*>(objc::alloc_object(cls_sampler(), sizeof(SamplerState)));
            s->device = dev;
            if (g_vk && g_vk->device() != VK_NULL_HANDLE) {
                VkDevice vk_dev = g_vk->device();
                VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
                const VkCompareOp cmp_op = sd ? mtl_cmp_to_vk(sd->compare_fn) : VK_COMPARE_OP_LESS_OR_EQUAL;
                if (sd) {
                    sci.minFilter = (sd->min_filter == 0) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
                    sci.magFilter = (sd->mag_filter == 0) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
                    sci.mipmapMode = (sd->mip_filter == 2) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
                    sci.addressModeU = mtl_addr_to_vk(sd->s_addr);
                    sci.addressModeV = mtl_addr_to_vk(sd->t_addr);
                    sci.addressModeW = mtl_addr_to_vk(sd->r_addr);
                    sci.mipLodBias = sd->lod_bias;
                    const bool aniso = sd->norm_coords && sd->max_anisotropy > 1 && g_vk->sampler_anisotropy_enabled();
                    sci.anisotropyEnable = aniso ? VK_TRUE : VK_FALSE;
                    sci.maxAnisotropy = aniso ? std::min(static_cast<float>(sd->max_anisotropy), g_vk->max_sampler_anisotropy())
                                              : 1.0f;
                    // MTLSamplerBorderColor TransparentBlack 0 / OpaqueBlack 1 / OpaqueWhite 2 applies to
                    // ClampToBorderColor; ClampToZero always reads transparent black. Without this every border
                    // sampler (shadow/projector lookups outside their atlas tile) read transparent black.
                    sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
                    const bool uses_border = sd->s_addr == 5 || sd->t_addr == 5 || sd->r_addr == 5;
                    if (uses_border && sd->border_color == 1) sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
                    if (uses_border && sd->border_color == 2) sci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
                    if ((sd->s_addr == 4 || sd->t_addr == 4 || sd->r_addr == 4) && uses_border && sd->border_color != 0) {
                        // One VkSampler has one border color: ClampToZero on one axis and an opaque
                        // ClampToBorderColor on another cannot both hold.
                        CYP_LOGW(kTag, "sampler mixes ClampToZero and ClampToBorderColor(%llu): border color applies to both",
                                 static_cast<unsigned long long>(sd->border_color));
                    }
                    // Plain sampling ignores compareFunction in Metal; in Vulkan a compareEnable sampler used by a
                    // non-Dref instruction is undefined. The compare variant is built separately below.
                    sci.compareEnable = VK_FALSE;
                    sci.compareOp = VK_COMPARE_OP_NEVER;
                    // MTLSamplerMipFilterNotMipmapped (0) samples level 0 only.
                    sci.minLod = (sd->mip_filter == 0) ? 0.0f : sd->lod_min;
                    sci.maxLod = (sd->mip_filter == 0) ? 0.0f : std::max(sd->lod_min, sd->lod_max);
                    if (!sd->norm_coords) {
                        // Vulkan unnormalizedCoordinates constraints (VUID-01072..01077).
                        sci.unnormalizedCoordinates = VK_TRUE;
                        sci.magFilter = sci.minFilter;
                        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
                        sci.minLod = 0.0f;
                        sci.maxLod = 0.0f;
                        sci.mipLodBias = 0.0f;
                        auto clamp_uv = [](VkSamplerAddressMode m) {
                            return (m == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER)
                                       ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER
                                       : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                        };
                        sci.addressModeU = clamp_uv(sci.addressModeU);
                        sci.addressModeV = clamp_uv(sci.addressModeV);
                    }
                } else {
                    sci.minFilter = VK_FILTER_LINEAR;
                    sci.magFilter = VK_FILTER_LINEAR;
                    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
                    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
                    sci.maxLod = 16.0f;
                }

                // Deduplicate canonical (gpu_id, vk_sampler, vk_sampler_cmp) across identical descriptors:
                // the game creates thousands of MTLSamplerState objects for ~53 distinct configurations, which
                // otherwise overflowed kMaxBindlessSamplers (1024) and aliased onto unrelated slots via `& 1023`.
                struct SamplerKey {
                    uint32_t min_f, mag_f, mip_m, addr_u, addr_v, addr_w, border, aniso_en, unnorm, cmp_op;
                    uint32_t max_aniso_bits, min_lod_bits, max_lod_bits, mip_bias_bits;
                    bool operator==(const SamplerKey&) const = default;
                };
                struct SamplerKeyHash {
                    size_t operator()(const SamplerKey& k) const noexcept {
                        const auto* w = reinterpret_cast<const uint32_t*>(&k);
                        uint64_t h = 0xcbf29ce484222325ULL;
                        for (size_t i = 0; i < sizeof(SamplerKey) / sizeof(uint32_t); ++i) {
                            h ^= w[i];
                            h *= 0x100000001b3ULL;
                        }
                        return static_cast<size_t>(h);
                    }
                };
                struct CachedSampler {
                    uint64_t gpu_id = 0;
                    VkSampler vk_sampler = VK_NULL_HANDLE;
                    VkSampler vk_sampler_cmp = VK_NULL_HANDLE;
                };
                auto fbits = [](float v) {
                    if (v == 0.0f) v = 0.0f;  // canonicalize -0.0f
                    uint32_t b = 0;
                    std::memcpy(&b, &v, sizeof(b));
                    return b;
                };
                SamplerKey skey{
                    static_cast<uint32_t>(sci.minFilter),       static_cast<uint32_t>(sci.magFilter),
                    static_cast<uint32_t>(sci.mipmapMode),      static_cast<uint32_t>(sci.addressModeU),
                    static_cast<uint32_t>(sci.addressModeV),    static_cast<uint32_t>(sci.addressModeW),
                    static_cast<uint32_t>(sci.borderColor),     static_cast<uint32_t>(sci.anisotropyEnable),
                    static_cast<uint32_t>(sci.unnormalizedCoordinates), static_cast<uint32_t>(cmp_op),
                    fbits(sci.maxAnisotropy),                   fbits(sci.minLod),
                    fbits(sci.maxLod),                          fbits(sci.mipLodBias),
                };

                static std::mutex s_cache_mtx;
                static VkDevice s_cached_dev = VK_NULL_HANDLE;
                static std::unordered_map<SamplerKey, CachedSampler, SamplerKeyHash> s_cache;
                {
                    std::lock_guard clk(s_cache_mtx);
                    if (s_cached_dev != vk_dev) {
                        s_cached_dev = vk_dev;
                        s_cache.clear();
                        next_sampler_id().store(0x20000002ULL, std::memory_order_relaxed);
                        g_stat_samplers_unique.store(0, std::memory_order_relaxed);
                        g_stat_samplers_reused.store(0, std::memory_order_relaxed);
                    }
                    auto it = s_cache.find(skey);
                    if (it != s_cache.end()) {
                        s->gpu_id = it->second.gpu_id;
                        s->vk_sampler = it->second.vk_sampler;
                        s->vk_sampler_cmp = it->second.vk_sampler_cmp;
                        g_stat_samplers_reused.fetch_add(1, std::memory_order_relaxed);
                        return s;
                    }
                }

                s->gpu_id = next_sampler_id().fetch_add(1, std::memory_order_relaxed);
                if (vkCreateSampler(vk_dev, &sci, nullptr, &s->vk_sampler) == VK_SUCCESS &&
                    s->vk_sampler != VK_NULL_HANDLE) {
                    // Metal applies the sampler's compareFunction only in sample_compare; Vulkan needs a sampler
                    // with compareEnable for Dref instructions (and forbids it for plain sampling), so every
                    // normalized MTLSamplerState gets a compare twin. compareFunction Never stays NEVER.
                    if (!sci.unnormalizedCoordinates) {
                        VkSamplerCreateInfo cmp = sci;
                        cmp.compareEnable = VK_TRUE;
                        cmp.compareOp = cmp_op;
                        if (vkCreateSampler(vk_dev, &cmp, nullptr, &s->vk_sampler_cmp) != VK_SUCCESS) {
                            s->vk_sampler_cmp = VK_NULL_HANDLE;
                            CYP_LOGW(kTag, "compare twin of sampler id=0x%llx failed; sample_compare uses the fallback",
                                     static_cast<unsigned long long>(s->gpu_id));
                        }
                    }
                    register_bindless_sampler_id(s->gpu_id, s->vk_sampler, s->vk_sampler_cmp);
                    {
                        std::lock_guard clk(s_cache_mtx);
                        if (s_cached_dev == vk_dev) {
                            s_cache.emplace(skey, CachedSampler{s->gpu_id, s->vk_sampler, s->vk_sampler_cmp});
                        }
                    }
                    g_stat_samplers_unique.fetch_add(1, std::memory_order_relaxed);
                    {
                        std::lock_guard dlock(g_bindless_mtx);
                        if (SamplerDiag* d = sampler_diag_locked(s->gpu_id)) {
                            *d = SamplerDiag{};
                            d->used = 1;
                            d->cmp_twin = s->vk_sampler_cmp != VK_NULL_HANDLE;
                            if (sd) {
                                d->compare_fn = static_cast<uint8_t>(sd->compare_fn);
                                d->s_addr = static_cast<uint8_t>(sd->s_addr);
                                d->t_addr = static_cast<uint8_t>(sd->t_addr);
                                d->r_addr = static_cast<uint8_t>(sd->r_addr);
                                d->border = static_cast<uint8_t>(sd->border_color);
                                d->min_filter = static_cast<uint8_t>(sd->min_filter);
                                d->mag_filter = static_cast<uint8_t>(sd->mag_filter);
                                d->mip_filter = static_cast<uint8_t>(sd->mip_filter);
                                d->aniso = static_cast<uint8_t>(std::min<uint64_t>(sd->max_anisotropy, 255));
                            }
                        }
                    }
                    if (sd) {
                        // Every distinct sampler configuration once (filtering / anisotropy / border evidence).
                        static std::mutex s_cfg_mtx;
                        static std::unordered_set<std::string> s_cfgs;
                        char key[192];
                        std::snprintf(key, sizeof(key),
                                      "filter=%llu/%llu/%llu aniso=%llu addr=%llu/%llu/%llu border=%llu lod=[%.2f,%.2f] "
                                      "bias=%.2f cmp=%llu norm=%d",
                                      static_cast<unsigned long long>(sd->min_filter),
                                      static_cast<unsigned long long>(sd->mag_filter),
                                      static_cast<unsigned long long>(sd->mip_filter),
                                      static_cast<unsigned long long>(sd->max_anisotropy),
                                      static_cast<unsigned long long>(sd->s_addr), static_cast<unsigned long long>(sd->t_addr),
                                      static_cast<unsigned long long>(sd->r_addr),
                                      static_cast<unsigned long long>(sd->border_color), sd->lod_min,
                                      std::min(sd->lod_max, 999.0f), sd->lod_bias,
                                      static_cast<unsigned long long>(sd->compare_fn), sd->norm_coords ? 1 : 0);
                        std::lock_guard cl(s_cfg_mtx);
                        if (s_cfgs.size() < 64 && s_cfgs.insert(key).second) {
                            CYP_LOGI(kTag, "Sampler config #%zu: %s (vk aniso=%u/%.0f)", s_cfgs.size(), key,
                                     sci.anisotropyEnable, sci.maxAnisotropy);
                        }
                    }
                    static std::atomic<uint32_t> s_cmp_logs{0};
                    if (sd && sd->compare_fn != 0 && s_cmp_logs.fetch_add(1, std::memory_order_relaxed) < 8) {
                        CYP_LOGI(kTag, "Compare sampler id=0x%llx '%s': compareFunction=%llu filter=%llu/%llu",
                                 static_cast<unsigned long long>(s->gpu_id), sd->label.c_str(),
                                 static_cast<unsigned long long>(sd->compare_fn),
                                 static_cast<unsigned long long>(sd->min_filter),
                                 static_cast<unsigned long long>(sd->mag_filter));
                    }
                }
            }
            return s;
        }
        static void* dev_new_shared_event(CypMTLDevice* dev, objc::SEL) {
            auto* ev = static_cast<SharedEvent*>(objc::alloc_object(cls_shared_event(), sizeof(SharedEvent)));
            ev->device = dev;
            ev->signaled_value.store(0, std::memory_order_relaxed);
            return ev;
        }
        static void* cb_blit_encoder(CypMTLCommandBuffer* cb, objc::SEL) {
            auto* b = static_cast<BlitEncoder*>(objc::alloc_object(cls_blit_enc(), sizeof(BlitEncoder)));
            b->cmd_buf = cb;
            if (cb) {
                RecGuard rg(cb);
                flush_compute_writes_locked(cb);  // a compute encoder that was never ended
                ++cb->enc_since_rp;               // render pass statistics
            }
            return adopt_cb_transient(cb, b);
        }
        static void* dev_new_depth_stencil(CypMTLDevice* dev, objc::SEL, DepthStencilDesc* dsd) {
            auto* s = static_cast<DepthStencilState*>(objc::alloc_object(cls_ds_state(), sizeof(DepthStencilState)));
            new (&s->label) std::string(dsd ? dsd->label : "");
            s->device = dev;
            s->vals = DepthStencilValues{};
            if (dsd) {
                s->vals.depth_cmp = static_cast<uint32_t>(dsd->depth_cmp & 7);
                s->vals.depth_write = dsd->depth_write;
                s->vals.front = stencil_face_of(dsd->front);
                s->vals.back = stencil_face_of(dsd->back);
            }
            return s;
        }
        static void* dev_new_compute_pso_desc(
            CypMTLDevice* dev, objc::SEL, ComputePipelineDesc* cpd, uint64_t /*opts*/, void** /*refl*/, void** err) {
            CypMTLFunction* fn = cpd ? cpd->compute_fn : nullptr;
            // A kernel that traces rays is translated together with the functions its descriptor links.
            void* pso = (fn && fn->rt_kernel) ? rt::new_pipeline_state(dev, fn, cpd->linked, err)
                                              : dev_new_compute_pso(dev, nullptr, fn, err);
            if (!pso) {
                pso = objc::alloc_object(g_cls_compute_pso, sizeof(CypMTLComputePipelineState));
            }
            return pso;
        }
        static void* dev_new_compute_pso_desc_simple(
            CypMTLDevice* dev, objc::SEL sel, ComputePipelineDesc* cpd, void** err) {
            return dev_new_compute_pso_desc(dev, sel, cpd, 0, nullptr, err);
        }
    };

    ExtraMetalTypes::cls_heap_desc() = objc::register_class("MTLHeapDescriptor", nsobj, sizeof(ExtraMetalTypes::HeapDesc));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "init", default_init_imp<ExtraMetalTypes::HeapDesc>());
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "setType:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL, uint64_t v) { if (h) h->type = v; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "type", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL) -> uint64_t { return h ? h->type : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "setSize:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL, uint64_t v) { if (h) h->size = v; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "size", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL) -> uint64_t { return h ? h->size : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "setStorageMode:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL, uint64_t v) { if (h) h->resource_options = (h->resource_options & ~0xF0ULL) | ((v & 0xFULL) << 4); }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "storageMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL) -> uint64_t { return h ? ((h->resource_options >> 4) & 0xFULL) : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "setCpuCacheMode:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL, uint64_t v) { if (h) h->resource_options = (h->resource_options & ~0xFULL) | (v & 0xFULL); }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "cpuCacheMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL) -> uint64_t { return h ? (h->resource_options & 0xFULL) : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "setHazardTrackingMode:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL, uint64_t v) { if (h) h->resource_options = (h->resource_options & ~0x300ULL) | ((v & 0x3ULL) << 8); }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "hazardTrackingMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL) -> uint64_t { return h ? ((h->resource_options >> 8) & 0x3ULL) : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "setResourceOptions:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL, uint64_t v) { if (h) h->resource_options = v; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "resourceOptions", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL) -> uint64_t { return h ? h->resource_options : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "setSparsePageSize:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL, uint64_t v) { if (h) h->sparse_page_size = v; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "sparsePageSize", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::HeapDesc* h, objc::SEL) -> uint64_t { return h ? h->sparse_page_size : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap_desc(), "copyWithZone:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::hd_copy));

    ExtraMetalTypes::cls_heap() = objc::register_class("CypMTLHeap", nsobj, sizeof(ExtraMetalTypes::Heap));
    objc::register_method(ExtraMetalTypes::cls_heap(), "device", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> void* { return h ? h->device : nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "setLabel:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_heap(), "label", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "size", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> uint64_t { return h ? h->size : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "usedSize", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> uint64_t {
        stage0::g_used_calls.fetch_add(1, std::memory_order_relaxed);
        return h ? h->used_size : 0;
    }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "currentAllocatedSize", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> uint64_t { return h ? h->size : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "maxAvailableSizeWithAlignment:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL, uint64_t) -> uint64_t {
        const uint64_t r = (h && h->size > h->used_size) ? (h->size - h->used_size) : 0;
        if (h) stage0::note_max_available(h, h->size, r);
        return r;
    }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "type", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> uint64_t { return h ? h->type : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "storageMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> uint64_t { return h ? h->storage_mode : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "setPurgeableState:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap*, objc::SEL, uint64_t) -> uint64_t { return 2; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "newBufferWithLength:options:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::heap_new_buf));
    objc::register_method(ExtraMetalTypes::cls_heap(), "newBufferWithLength:options:offset:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::heap_new_buf_off));
    objc::register_method(ExtraMetalTypes::cls_heap(), "newTextureWithDescriptor:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::heap_new_tex));
    objc::register_method(ExtraMetalTypes::cls_heap(), "newTextureWithDescriptor:offset:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::heap_new_tex_off));
    ExtraMetalTypes::cls_sampler_desc() = objc::register_class("MTLSamplerDescriptor", nsobj, sizeof(ExtraMetalTypes::SamplerDesc));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "init", default_init_imp<ExtraMetalTypes::SamplerDesc>());
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setMinFilter:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->min_filter = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "minFilter", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->min_filter : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setMagFilter:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->mag_filter = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "magFilter", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->mag_filter : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setMipFilter:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->mip_filter = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "mipFilter", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->mip_filter : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setMaxAnisotropy:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->max_anisotropy = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "maxAnisotropy", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->max_anisotropy : 1; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setSAddressMode:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->s_addr = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "sAddressMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->s_addr : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setTAddressMode:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->t_addr = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "tAddressMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->t_addr : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setRAddressMode:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->r_addr = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "rAddressMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->r_addr : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setBorderColor:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->border_color = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "borderColor", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->border_color : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setNormalizedCoordinates:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, bool v) { if (s) s->norm_coords = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "normalizedCoordinates", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> bool { return s ? s->norm_coords : true; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setLodMinClamp:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, float v) { if (s) s->lod_min = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "lodMinClamp", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> float { return s ? s->lod_min : 0.0f; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setLodMaxClamp:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, float v) { if (s) s->lod_max = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "lodMaxClamp", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> float { return s ? s->lod_max : 1000.0f; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setLodAverage:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, bool v) { if (s) s->lod_avg = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "lodAverage", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> bool { return s ? s->lod_avg : false; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setLodBias:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, float v) { if (s) s->lod_bias = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "lodBias", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> float { return s ? s->lod_bias : 0.0f; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setCompareFunction:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->compare_fn = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "compareFunction", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->compare_fn : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setReductionMode:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, uint64_t v) { if (s) s->reduction_mode = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "reductionMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> uint64_t { return s ? s->reduction_mode : 0; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setSupportArgumentBuffers:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL, bool v) { if (s) s->support_arg_buf = v; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "supportArgumentBuffers", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc* s, objc::SEL) -> bool { return s ? s->support_arg_buf : false; }));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "setLabel:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_sampler_desc(), "label", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerDesc*, objc::SEL) -> void* { return nullptr; }));

    ExtraMetalTypes::cls_sampler() = objc::register_class("CypMTLSamplerState", nsobj, sizeof(ExtraMetalTypes::SamplerState));
    objc::register_method(ExtraMetalTypes::cls_sampler(), "device", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerState* s, objc::SEL) -> void* { return s ? s->device : nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_sampler(), "setLabel:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerState*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_sampler(), "label", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerState*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_sampler(), "gpuResourceID", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SamplerState* s, objc::SEL) -> uint64_t { return s ? s->gpu_id : 0; }));

    objc::register_method(g_cls_device, "newHeapWithDescriptor:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::dev_new_heap));
    objc::register_method(g_cls_device, "newSamplerStateWithDescriptor:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::dev_new_sampler));
    objc::register_method(g_cls_device, "newSharedEvent", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::dev_new_shared_event));

    ExtraMetalTypes::cls_shared_event() = objc::register_class("CypMTLSharedEvent", nsobj, sizeof(ExtraMetalTypes::SharedEvent));
    objc::register_method(ExtraMetalTypes::cls_shared_event(), "device", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SharedEvent* e, objc::SEL) -> void* { return e ? e->device : nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_shared_event(), "signaledValue", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SharedEvent* e, objc::SEL) -> uint64_t { return e ? e->signaled_value.load(std::memory_order_acquire) : 0; }));
    objc::register_method(ExtraMetalTypes::cls_shared_event(), "setSignaledValue:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SharedEvent* e, objc::SEL, uint64_t v) {
        if (!e) return;
        ev_order::on_cpu_signal(e, v);
        set_shared_event_value(e, &e->signaled_value, v);
    }));
    // Listener blocks run on the GPU completion thread (or immediately when the value is already reached);
    // the MTLSharedEventListener's dispatch queue is not used.
    objc::register_method(ExtraMetalTypes::cls_shared_event(), "notifyListener:atValue:block:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SharedEvent* e, objc::SEL, void*, uint64_t v, void* block) {
        if (e) add_event_listener(e, &e->signaled_value, v, block);
    }));
    objc::register_method(ExtraMetalTypes::cls_shared_event(), "waitUntilSignaledValue:timeoutMS:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SharedEvent* e, objc::SEL, uint64_t v, uint64_t ms) -> bool {
        return e && wait_shared_event(&e->signaled_value, v, ms);
    }));
    objc::register_method(ExtraMetalTypes::cls_shared_event(), "newSharedEventHandle", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SharedEvent*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_shared_event(), "setLabel:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SharedEvent*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_shared_event(), "label", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::SharedEvent*, objc::SEL) -> void* { return nullptr; }));

    objc::register_method(g_cls_device, "newRenderPipelineStateWithDescriptor:error:", reinterpret_cast<objc::IMP>(&dev_new_render_pso));
    objc::register_method(g_cls_device, "newComputePipelineStateWithFunction:error:", reinterpret_cast<objc::IMP>(&dev_new_compute_pso));
    objc::register_method(g_cls_device, "newComputePipelineStateWithDescriptor:options:reflection:error:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::dev_new_compute_pso_desc));
    objc::register_method(g_cls_device, "newComputePipelineStateWithDescriptor:error:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::dev_new_compute_pso_desc_simple));
    objc::register_method(g_cls_device, "newDepthStencilStateWithDescriptor:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::dev_new_depth_stencil));

    ExtraMetalTypes::cls_stencil_desc() = objc::register_class("MTLStencilDescriptor", nsobj, sizeof(ExtraMetalTypes::StencilDesc));
    objc::register_method(ExtraMetalTypes::cls_stencil_desc(), "init", default_init_imp<ExtraMetalTypes::StencilDesc>());
    objc::register_method(ExtraMetalTypes::cls_stencil_desc(), "setStencilCompareFunction:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::StencilDesc* s, objc::SEL, uint64_t v) { if (s) s->stencil_cmp = v; }));
    objc::register_method(ExtraMetalTypes::cls_stencil_desc(), "stencilCompareFunction", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::StencilDesc* s, objc::SEL) -> uint64_t { return s ? s->stencil_cmp : 7; }));
    objc::register_method(ExtraMetalTypes::cls_stencil_desc(), "setStencilFailureOperation:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::StencilDesc* s, objc::SEL, uint64_t v) { if (s) s->stencil_fail = v; }));
    objc::register_method(ExtraMetalTypes::cls_stencil_desc(), "setDepthFailureOperation:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::StencilDesc* s, objc::SEL, uint64_t v) { if (s) s->depth_fail = v; }));
    objc::register_method(ExtraMetalTypes::cls_stencil_desc(), "setDepthStencilPassOperation:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::StencilDesc* s, objc::SEL, uint64_t v) { if (s) s->pass_op = v; }));
    objc::register_method(ExtraMetalTypes::cls_stencil_desc(), "setReadMask:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::StencilDesc* s, objc::SEL, uint32_t v) { if (s) s->read_mask = v; }));
    objc::register_method(ExtraMetalTypes::cls_stencil_desc(), "setWriteMask:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::StencilDesc* s, objc::SEL, uint32_t v) { if (s) s->write_mask = v; }));

    ExtraMetalTypes::cls_ds_desc() = objc::register_class("MTLDepthStencilDescriptor", nsobj, sizeof(ExtraMetalTypes::DepthStencilDesc));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "init", default_init_imp<ExtraMetalTypes::DepthStencilDesc>());
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "setDepthCompareFunction:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc* d, objc::SEL, uint64_t v) { if (d) d->depth_cmp = v; }));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "depthCompareFunction", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc* d, objc::SEL) -> uint64_t { return d ? d->depth_cmp : 7; }));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "setDepthWriteEnabled:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc* d, objc::SEL, bool v) { if (d) d->depth_write = v; }));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "isDepthWriteEnabled", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc* d, objc::SEL) -> bool { return d ? d->depth_write : false; }));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "setFrontFaceStencil:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc* d, objc::SEL, ExtraMetalTypes::StencilDesc* s) { if (d) ExtraMetalTypes::ds_desc_set_face(d, false, s); }));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "frontFaceStencil", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc* d, objc::SEL) -> void* { return d ? ExtraMetalTypes::ds_desc_face(d, false) : nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "setBackFaceStencil:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc* d, objc::SEL, ExtraMetalTypes::StencilDesc* s) { if (d) ExtraMetalTypes::ds_desc_set_face(d, true, s); }));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "backFaceStencil", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc* d, objc::SEL) -> void* { return d ? ExtraMetalTypes::ds_desc_face(d, true) : nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_ds_desc(), "setLabel:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilDesc*, objc::SEL, void*) {}));

    ExtraMetalTypes::cls_ds_state() = objc::register_class("CypMTLDepthStencilState", nsobj, sizeof(ExtraMetalTypes::DepthStencilState));
    objc::register_method(ExtraMetalTypes::cls_ds_state(), "device", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilState* s, objc::SEL) -> void* { return s ? s->device : nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_ds_state(), "label", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::DepthStencilState*, objc::SEL) -> void* { return nullptr; }));

    ExtraMetalTypes::cls_compute_desc() = objc::register_class("MTLComputePipelineDescriptor", nsobj, sizeof(ExtraMetalTypes::ComputePipelineDesc));
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "init", default_init_imp<ExtraMetalTypes::ComputePipelineDesc>());
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "setComputeFunction:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc* d, objc::SEL, CypMTLFunction* fn) {
        if (!d) return;
        hold_function(d->compute_fn, fn);  // strong reference, as in Metal
        objc::set_object_dtor(d, &ExtraMetalTypes::cpd_dtor);
    }));
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "setLinkedFunctions:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc* d, objc::SEL, objc::ObjcObject* l) {
        if (!d || d->linked == l) return;
        if (l) objc::retain_object(l);
        if (d->linked) objc::release_object(d->linked);
        d->linked = l;
        objc::set_object_dtor(d, &ExtraMetalTypes::cpd_dtor);
    }));
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "linkedFunctions", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc* d, objc::SEL) -> void* { return d ? d->linked : nullptr; }));
    // The depth of calls through function pointers: the translator inlines them, there is no stack to size.
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "setMaxCallStackDepth:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc*, objc::SEL, uint64_t) {}));
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "computeFunction", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc* d, objc::SEL) -> void* { return d ? d->compute_fn : nullptr; }));
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "setThreadGroupSizeIsMultipleOfThreadExecutionWidth:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc* d, objc::SEL, bool v) { if (d) d->thread_group_size_is_multiple = v; }));
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "setMaxTotalThreadsPerThreadgroup:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc* d, objc::SEL, uint64_t v) { if (d) d->max_total_threads = v; }));
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "setLabel:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_compute_desc(), "reset", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::ComputePipelineDesc* d, objc::SEL) { if (d) { ExtraMetalTypes::cpd_dtor(d); d->thread_group_size_is_multiple = false; d->max_total_threads = 1024; } }));

    g_cls_buffer = objc::register_class("CypMTLBuffer", nsobj, sizeof(CypMTLBuffer));
    objc::register_method(g_cls_buffer, "contents", reinterpret_cast<objc::IMP>(&buf_contents));
    objc::register_method(g_cls_buffer, "length", reinterpret_cast<objc::IMP>(&buf_length));
    objc::register_method(g_cls_buffer, "allocatedSize", reinterpret_cast<objc::IMP>(&buf_length));
    // makeAliasable / isAliasable: the range of a buffer placed in a heap goes back to the heap (heapmem).
    objc::register_method(g_cls_buffer, "makeAliasable", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL) {
        stage0::make_aliasable(b);
        if (b) heapmem::make_aliasable(heapmem::handle_of(b->vk_buf.buffer));
    }));
    objc::register_method(g_cls_buffer, "isAliasable", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL) -> bool {
        return b && heapmem::is_aliasable(heapmem::handle_of(b->vk_buf.buffer));
    }));
    objc::register_method(g_cls_buffer, "gpuAddress", reinterpret_cast<objc::IMP>(&buf_gpu_address));
    objc::register_method(g_cls_buffer, "didModifyRange:", reinterpret_cast<objc::IMP>(&buf_did_modify));
    objc::register_method(g_cls_buffer, "device", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL) -> void* { return b ? b->device : nullptr; }));
    objc::register_method(g_cls_buffer, "storageMode", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL) -> uint64_t { return b ? ((b->options >> 4) & 0xFULL) : 0; }));
    objc::register_method(g_cls_buffer, "cpuCacheMode", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL) -> uint64_t { return b ? (b->options & 0xFULL) : 0; }));
    objc::register_method(g_cls_buffer, "hazardTrackingMode", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL) -> uint64_t { return b ? ((b->options >> 8) & 0x3ULL) : 0; }));
    objc::register_method(g_cls_buffer, "resourceOptions", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL) -> uint64_t { return b ? b->options : 0; }));
    // The label only feeds the GPU-fault report (which buffer holds a faulting address / bad pointer).
    objc::register_method(g_cls_buffer, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL, void* ns) {
        if (!b || !ns || !b->vk_buf.device_address) return;
        const auto* s = static_cast<const char*>(objc::cyp_objc_msgSend(ns, objc::register_selector("UTF8String")));
        if (!s || !*s) return;
        std::lock_guard lock(g_buf_range_mtx);
        auto it = g_buf_ranges.find(b->vk_buf.device_address);
        if (it != g_buf_ranges.end()) {
            it->second.label = "MTLBuffer '" + std::string(s, strnlen(s, 96)) + "' (len=" + std::to_string(it->second.size) + ")";
        }
    }));
    objc::register_method(g_cls_buffer, "label", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(g_cls_buffer, "setPurgeableState:", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer*, objc::SEL, uint64_t) -> uint64_t { return 2; }));
    objc::register_method(g_cls_buffer, "newTextureWithDescriptor:offset:bytesPerRow:", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL, CypMTLTextureDescriptor* td, uint64_t off, uint64_t bpr) -> void* {
        // Texture buffers alias the buffer memory; other (linear 2D) textures still get their own image.
        if (td && td->texture_type != 9) {
            static std::atomic<uint32_t> s_log{0};
            if (s_log.fetch_add(1, std::memory_order_relaxed) < 40) {
                CYP_LOGW(kTag, "MTLBuffer(len=%llu) newTextureWithDescriptor: linear type=%llu %s %llux%llu at +0x%llx "
                         "bytesPerRow=%llu usage=0x%llx: NOT aliased (own image; later buffer writes are not seen)",
                         static_cast<unsigned long long>(b ? b->vk_buf.size : 0),
                         static_cast<unsigned long long>(td->texture_type), mtl_pixel_format_name(td->pixel_format),
                         static_cast<unsigned long long>(td->width), static_cast<unsigned long long>(td->height),
                         static_cast<unsigned long long>(off), static_cast<unsigned long long>(bpr),
                         static_cast<unsigned long long>(td->usage));
            }
        }
        t_tbuf_backing = b;
        t_tbuf_backing_off = off;
        void* t = dev_new_texture(b ? b->device : g_default_device, nullptr, td);
        t_tbuf_backing = nullptr;
        t_tbuf_backing_off = 0;
        return t;
    }));

    register_metalfx_classes(nsobj);

    g_cls_tex_desc = objc::register_class("MTLTextureDescriptor", nsobj, sizeof(CypMTLTextureDescriptor));
    objc::register_method(g_cls_tex_desc, "init", default_init_imp<CypMTLTextureDescriptor>());
    // +0 convenience constructors: the caller's autorelease pool owns the descriptor.
    objc::register_class_method(g_cls_tex_desc, "texture2DDescriptorWithPixelFormat:width:height:mipmapped:",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL s, uint64_t fmt, uint64_t w, uint64_t h, bool m) -> void* {
            return objc::autorelease_object(static_cast<objc::ObjcObject*>(texdesc_2d(c, s, fmt, w, h, m)));
        }));
    objc::register_class_method(g_cls_tex_desc, "textureCubeDescriptorWithPixelFormat:size:mipmapped:",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL s, uint64_t fmt, uint64_t size, bool m) -> void* {
            return objc::autorelease_object(static_cast<objc::ObjcObject*>(texdesc_cube(c, s, fmt, size, m)));
        }));
    objc::register_class_method(g_cls_tex_desc, "textureBufferDescriptorWithPixelFormat:width:resourceOptions:usage:",
        reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL s, uint64_t fmt, uint64_t w, uint64_t opts, uint64_t usage) -> void* {
            return objc::autorelease_object(static_cast<objc::ObjcObject*>(texdesc_buf(c, s, fmt, w, opts, usage)));
        }));
    objc::register_method(g_cls_tex_desc, "setTextureType:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->texture_type = v; }));
    objc::register_method(g_cls_tex_desc, "textureType", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->texture_type : 2; }));
    objc::register_method(g_cls_tex_desc, "setPixelFormat:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->pixel_format = v; }));
    objc::register_method(g_cls_tex_desc, "pixelFormat", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->pixel_format : 0; }));
    objc::register_method(g_cls_tex_desc, "setWidth:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->width = v; }));
    objc::register_method(g_cls_tex_desc, "width", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->width : 1; }));
    objc::register_method(g_cls_tex_desc, "setHeight:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->height = v; }));
    objc::register_method(g_cls_tex_desc, "height", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->height : 1; }));
    objc::register_method(g_cls_tex_desc, "setDepth:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->depth = v; }));
    objc::register_method(g_cls_tex_desc, "depth", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->depth : 1; }));
    objc::register_method(g_cls_tex_desc, "setMipmapLevelCount:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->mipmap_level_count = v; }));
    objc::register_method(g_cls_tex_desc, "mipmapLevelCount", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->mipmap_level_count : 1; }));
    objc::register_method(g_cls_tex_desc, "setArrayLength:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->array_length = v; }));
    objc::register_method(g_cls_tex_desc, "arrayLength", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->array_length : 1; }));
    objc::register_method(g_cls_tex_desc, "setSampleCount:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->sample_count = v; }));
    objc::register_method(g_cls_tex_desc, "sampleCount", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->sample_count : 1; }));
    objc::register_method(g_cls_tex_desc, "setCpuCacheMode:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->resource_options = (d->resource_options & ~0xFULL) | (v & 0xFULL); }));
    objc::register_method(g_cls_tex_desc, "cpuCacheMode", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? (d->resource_options & 0xFULL) : 0; }));
    objc::register_method(g_cls_tex_desc, "setStorageMode:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->resource_options = (d->resource_options & ~0xF0ULL) | ((v & 0xFULL) << 4); }));
    objc::register_method(g_cls_tex_desc, "storageMode", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? ((d->resource_options >> 4) & 0xFULL) : 0; }));
    objc::register_method(g_cls_tex_desc, "setHazardTrackingMode:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->resource_options = (d->resource_options & ~0x300ULL) | ((v & 0x3ULL) << 8); }));
    objc::register_method(g_cls_tex_desc, "hazardTrackingMode", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? ((d->resource_options >> 8) & 0x3ULL) : 0; }));
    objc::register_method(g_cls_tex_desc, "setResourceOptions:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, uint64_t v) { if (d) d->resource_options = v; }));
    objc::register_method(g_cls_tex_desc, "resourceOptions", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->resource_options : 0; }));
    objc::register_method(g_cls_tex_desc, "setUsage:", reinterpret_cast<objc::IMP>(&texdesc_set_usage));
    objc::register_method(g_cls_tex_desc, "usage", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> uint64_t { return d ? d->usage : 1; }));
    objc::register_method(g_cls_tex_desc, "setAllowGPUOptimizedContents:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL, bool v) { if (d) d->allow_gpu_opt = v; }));
    objc::register_method(g_cls_tex_desc, "allowGPUOptimizedContents", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* d, objc::SEL) -> bool { return d ? d->allow_gpu_opt : true; }));
    objc::register_method(g_cls_tex_desc, "copyWithZone:", reinterpret_cast<objc::IMP>(+[](CypMTLTextureDescriptor* s, objc::SEL, void*) -> void* {
        auto* d = static_cast<CypMTLTextureDescriptor*>(objc::alloc_object(g_cls_tex_desc, sizeof(CypMTLTextureDescriptor)));
        if (s) { objc::ObjcObject base = *static_cast<objc::ObjcObject*>(d); *d = *s; *static_cast<objc::ObjcObject*>(d) = base; }
        return d;
    }));

    g_cls_texture = objc::register_class("CypMTLTexture", nsobj, sizeof(CypMTLTexture));
    objc::register_method(g_cls_texture, "device", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> void* { return t ? t->device : nullptr; }));
    objc::register_method(g_cls_texture, "width", reinterpret_cast<objc::IMP>(&tex_width));
    objc::register_method(g_cls_texture, "height", reinterpret_cast<objc::IMP>(&tex_height));
    objc::register_method(g_cls_texture, "depth", reinterpret_cast<objc::IMP>(&tex_depth));
    objc::register_method(g_cls_texture, "mipmapLevelCount", reinterpret_cast<objc::IMP>(&tex_mipmap_level_count));
    objc::register_method(g_cls_texture, "arrayLength", reinterpret_cast<objc::IMP>(&tex_array_length));
    objc::register_method(g_cls_texture, "sampleCount", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? t->sample_count : 1; }));
    objc::register_method(g_cls_texture, "textureType", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? t->texture_type : 2; }));
    objc::register_method(g_cls_texture, "usage", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? t->usage : 0; }));
    objc::register_method(g_cls_texture, "storageMode", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? ((t->resource_options >> 4) & 0xFULL) : 0; }));
    objc::register_method(g_cls_texture, "cpuCacheMode", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? (t->resource_options & 0xFULL) : 0; }));
    objc::register_method(g_cls_texture, "hazardTrackingMode", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? ((t->resource_options >> 8) & 0x3ULL) : 0; }));
    objc::register_method(g_cls_texture, "resourceOptions", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? t->resource_options : 0; }));
    objc::register_method(g_cls_texture, "pixelFormat", reinterpret_cast<objc::IMP>(&tex_pixel_format));
    objc::register_method(g_cls_texture, "gpuResourceID", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? t->gpu_id : 0; }));
    objc::register_method(g_cls_texture, "newTextureViewWithPixelFormat:", reinterpret_cast<objc::IMP>(&tex_new_view_fmt));
    objc::register_method(g_cls_texture, "newTextureViewWithPixelFormat:textureType:levels:slices:", reinterpret_cast<objc::IMP>(&tex_new_view));
    static auto upload_tex_region = +[](
        CypMTLTexture* t, MTLRegion region, uint64_t level, uint64_t slice,
        const void* bytes, uint64_t bytes_per_row, uint64_t bytes_per_image) {
        if (t && t->tbuf_host && bytes && t->tbuf_bpp) {
            // Texture buffer: plain copy into the backing memory (1D: origin.x / size.width in elements).
            const uint64_t at = region.origin.x * t->tbuf_bpp;
            const uint64_t n = region.size.width * t->tbuf_bpp;
            if (at < t->tbuf_bytes) std::memcpy(t->tbuf_host + at, bytes, static_cast<size_t>(std::min(n, t->tbuf_bytes - at)));
            return;
        }
        if (t && bytes) {
            log_video_sized_upload(t->vk_img.image == VK_NULL_HANDLE ? "replaceRegion (NO IMAGE)" : "replaceRegion", t,
                                   region.size.width, region.size.height, static_cast<const uint8_t*>(bytes), bytes_per_row);
        }
        if (!t || !bytes || !g_vk || g_vk->device() == VK_NULL_HANDLE ||
            t->vk_img.image == VK_NULL_HANDLE || region.size.width == 0 || region.size.height == 0) {
            return;
        }
        uint32_t blk_bytes = 4, blk_dim = 1;
        vk_format_block_info(t->vk_img.format, blk_bytes, blk_dim);
        uint64_t row_blocks = std::max<uint64_t>(1, (region.size.width + blk_dim - 1) / blk_dim);
        uint64_t col_blocks = std::max<uint64_t>(1, (region.size.height + blk_dim - 1) / blk_dim);
        uint64_t packed_bpr = row_blocks * blk_bytes;
        uint64_t bpr = bytes_per_row ? bytes_per_row : packed_bpr;
        // 3D textures: region.size.depth slices, each bytes_per_image apart.
        const bool is_3d_img = t->vk_img.depth > 1;
        uint64_t depth_n = is_3d_img ? std::max<uint64_t>(1, region.size.depth) : 1;
        uint64_t img_stride = bytes_per_image ? bytes_per_image : (bpr * col_blocks);
        uint64_t copy_bytes = img_stride * (depth_n - 1) + std::min(img_stride, bpr * col_blocks);
        if (copy_bytes == 0) return;

        vk::VkAllocatedBuffer staging{};
        if (!staging_acquire(copy_bytes, staging)) return;
        std::memcpy(staging.mapped, bytes, static_cast<size_t>(copy_bytes));

        VkBufferImageCopy bic{};
        bic.bufferOffset = 0;
        if (bpr >= packed_bpr && (bpr % blk_bytes) == 0) {
            bic.bufferRowLength = static_cast<uint32_t>((bpr / blk_bytes) * blk_dim);
        }
        if (depth_n > 1 && bpr > 0 && (img_stride % bpr) == 0) {
            bic.bufferImageHeight = static_cast<uint32_t>((img_stride / bpr) * blk_dim);
        }
        // Level and slice are relative to `t`, which may be a view (until 0.1.184 they addressed its parent image).
        if (t->view_base_mip || t->view_base_layer) {
            g_stat_tex_copy[kTcUploadViews].fetch_add(1, std::memory_order_relaxed);
        }
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->view_base_mip + static_cast<uint32_t>(level),
                                is_3d_img ? 0u : t->view_base_layer + static_cast<uint32_t>(slice), 1};
        bic.imageOffset = {
            static_cast<int32_t>(region.origin.x), static_cast<int32_t>(region.origin.y),
            is_3d_img ? static_cast<int32_t>(region.origin.z) : 0};
        bic.imageExtent = {
            static_cast<uint32_t>(region.size.width), static_cast<uint32_t>(region.size.height),
            static_cast<uint32_t>(depth_n)};

        {
            // Recorded into the init batch: no vkQueueWaitIdle; the staging buffer is freed once the
            // batch's fence signals.
            std::lock_guard cmd_lock(g_vk_cmd_mtx);
            init_image_upload_locked(t->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, t->vk_img.mip_levels,
                                     t->vk_img.array_layers, t->vk_img.current_layout, tex_home_layout(t),
                                     staging.buffer, bic);
            g_init_staging.push_back(staging);
        }
        t->vk_img.current_layout = tex_home_layout(t);

        uint64_t uc = g_upload_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (uc <= 5) {
            CYP_LOGI(kTag, "Upload #%llu: replaceRegion %llux%llu mip=%llu slice=%llu fmt=%d (%llu bytes)",
                     static_cast<unsigned long long>(uc),
                     static_cast<unsigned long long>(region.size.width),
                     static_cast<unsigned long long>(region.size.height),
                     static_cast<unsigned long long>(level),
                     static_cast<unsigned long long>(slice),
                     static_cast<int>(t->vk_img.format),
                     static_cast<unsigned long long>(copy_bytes));
        }
    };
    objc::register_method(g_cls_texture, "replaceRegion:mipmapLevel:slice:withBytes:bytesPerRow:bytesPerImage:",
        reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL, MTLRegion r, uint64_t lvl, uint64_t sl, const void* bytes, uint64_t bpr, uint64_t bpi) {
            upload_tex_region(t, r, lvl, sl, bytes, bpr, bpi);
        }));
    objc::register_method(g_cls_texture, "replaceRegion:mipmapLevel:withBytes:bytesPerRow:",
        reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL, MTLRegion r, uint64_t lvl, const void* bytes, uint64_t bpr) {
            upload_tex_region(t, r, lvl, 0, bytes, bpr, 0);
        }));
    objc::register_method(g_cls_texture, "getBytes:bytesPerRow:fromRegion:mipmapLevel:", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL, void* out, uint64_t, MTLRegion r, uint64_t) {
        if (t && t->tbuf_host && out && t->tbuf_bpp) {
            const uint64_t at = r.origin.x * t->tbuf_bpp;
            if (at < t->tbuf_bytes) std::memcpy(out, t->tbuf_host + at, static_cast<size_t>(std::min<uint64_t>(r.size.width * t->tbuf_bpp, t->tbuf_bytes - at)));
            return;
        }
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
            CYP_LOGW(kTag, "getBytes: from an image texture is not implemented (output left unchanged)");
        }
    }));
    objc::register_method(g_cls_texture, "getBytes:bytesPerRow:bytesPerImage:fromRegion:mipmapLevel:slice:", reinterpret_cast<objc::IMP>(+[](CypMTLTexture*, objc::SEL, void*, uint64_t, uint64_t, MTLRegion, uint64_t, uint64_t) {}));
    objc::register_method(g_cls_texture, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLTexture*, objc::SEL, void*) {}));
    objc::register_method(g_cls_texture, "label", reinterpret_cast<objc::IMP>(+[](CypMTLTexture*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(g_cls_texture, "setPurgeableState:", reinterpret_cast<objc::IMP>(+[](CypMTLTexture*, objc::SEL, uint64_t) -> uint64_t { return 2; }));
    objc::register_method(g_cls_texture, "allocatedSize", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> uint64_t { return t ? (t->width * t->height * t->depth * 4ULL) : 0; }));
    // The range of a texture placed in a heap goes back to the heap (heapmem); counted for stage0 M4 as well.
    objc::register_method(g_cls_texture, "makeAliasable", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) {
        stage0::make_aliasable(t);
        if (t) heapmem::make_aliasable(heapmem::handle_of(t->vk_img.image));
    }));
    objc::register_method(g_cls_texture, "isAliasable", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL) -> bool {
        return t && heapmem::is_aliasable(heapmem::handle_of(t->vk_img.image));
    }));
    objc::register_method(g_cls_texture, "heap", reinterpret_cast<objc::IMP>(+[](CypMTLTexture*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(g_cls_texture, "heapOffset", reinterpret_cast<objc::IMP>(+[](CypMTLTexture*, objc::SEL) -> uint64_t { return 0; }));

    g_cls_library = objc::register_class("CypMTLLibrary", nsobj, sizeof(CypMTLLibrary));
    objc::register_method(g_cls_library, "newFunctionWithName:", reinterpret_cast<objc::IMP>(&lib_new_function_with_name));
    objc::register_method(g_cls_library, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLLibrary*, objc::SEL, void*) {}));
    objc::register_method(g_cls_library, "device", reinterpret_cast<objc::IMP>(+[](CypMTLLibrary*, objc::SEL) -> void* { return g_default_device; }));

    g_cls_function = objc::register_class("CypMTLFunction", nsobj, sizeof(CypMTLFunction));
    objc::register_method(g_cls_function, "label", reinterpret_cast<objc::IMP>(+[](CypMTLFunction* f, objc::SEL) -> void* {
        if (!f) return nullptr;
        auto* ns_cls = objc::lookup_class("NSString");
        return ns_cls ? objc::cyp_objc_msgSend(ns_cls, objc::register_selector("stringWithUTF8String:"), f->meta.name.c_str()) : nullptr;
    }));
    objc::register_method(g_cls_function, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLFunction*, objc::SEL, void*) {}));
    objc::register_method(g_cls_function, "name", reinterpret_cast<objc::IMP>(+[](CypMTLFunction* f, objc::SEL) -> void* {
        if (!f) return nullptr;
        auto* ns_cls = objc::lookup_class("NSString");
        return ns_cls ? objc::cyp_objc_msgSend(ns_cls, objc::register_selector("stringWithUTF8String:"), f->meta.name.c_str()) : nullptr;
    }));
    objc::register_method(g_cls_function, "functionType", reinterpret_cast<objc::IMP>(+[](CypMTLFunction* f, objc::SEL) -> uint64_t {
        if (!f) return 1;
        if (f->meta.stage == ShaderStage::Vertex) return 1;
        if (f->meta.stage == ShaderStage::Fragment) return 2;
        if (f->meta.stage == ShaderStage::Compute) return 3;
        return 1;
    }));
    objc::register_method(g_cls_function, "functionConstantsDictionary", reinterpret_cast<objc::IMP>(+[](CypMTLFunction*, objc::SEL) -> void* {
        auto* dict_cls = objc::lookup_class("NSDictionary");
        return dict_cls ? objc::cyp_objc_msgSend(dict_cls, objc::register_selector("dictionary")) : nullptr;
    }));

    g_cls_rp_color = objc::register_class("MTLRenderPassColorAttachmentDescriptor", nsobj, sizeof(CypMTLRenderPassColorAttachment));
    objc::register_method(g_cls_rp_color, "setTexture:", reinterpret_cast<objc::IMP>(&rpcolor_set_tex));
    objc::register_method(g_cls_rp_color, "texture", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> void* { return a ? a->texture : nullptr; }));
    objc::register_method(g_cls_rp_color, "setResolveTexture:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL, CypMTLTexture* t) { if (a) a->resolve_texture = t; }));
    objc::register_method(g_cls_rp_color, "resolveTexture", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> void* { return a ? a->resolve_texture : nullptr; }));
    objc::register_method(g_cls_rp_color, "setLevel:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL, uint64_t v) { if (a) a->level = v; }));
    objc::register_method(g_cls_rp_color, "level", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> uint64_t { return a ? a->level : 0; }));
    objc::register_method(g_cls_rp_color, "setSlice:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL, uint64_t v) { if (a) a->slice = v; }));
    objc::register_method(g_cls_rp_color, "slice", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> uint64_t { return a ? a->slice : 0; }));
    objc::register_method(g_cls_rp_color, "setDepthPlane:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL, uint64_t v) { if (a) a->depth_plane = v; }));
    objc::register_method(g_cls_rp_color, "depthPlane", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> uint64_t { return a ? a->depth_plane : 0; }));
    objc::register_method(g_cls_rp_color, "setResolveLevel:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment*, objc::SEL, uint64_t) {}));
    objc::register_method(g_cls_rp_color, "setResolveSlice:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment*, objc::SEL, uint64_t) {}));
    objc::register_method(g_cls_rp_color, "setResolveDepthPlane:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment*, objc::SEL, uint64_t) {}));
    objc::register_method(g_cls_rp_color, "setLoadAction:", reinterpret_cast<objc::IMP>(&rpcolor_set_load));
    objc::register_method(g_cls_rp_color, "loadAction", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> uint64_t { return a ? a->load_action : 2; }));
    objc::register_method(g_cls_rp_color, "setStoreAction:", reinterpret_cast<objc::IMP>(&rpcolor_set_store));
    objc::register_method(g_cls_rp_color, "storeAction", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> uint64_t { return a ? a->store_action : 1; }));
    objc::register_method(g_cls_rp_color, "setClearColor:", reinterpret_cast<objc::IMP>(&rpcolor_set_clear));
    objc::register_method(g_cls_rp_color, "setClearDepth:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL, double d) { if (a) a->clear_depth = d; }));
    objc::register_method(g_cls_rp_color, "clearDepth", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> double { return a ? a->clear_depth : 1.0; }));
    objc::register_method(g_cls_rp_color, "setClearStencil:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL, uint32_t s) { if (a) a->clear_stencil = s; }));
    objc::register_method(g_cls_rp_color, "clearStencil", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassColorAttachment* a, objc::SEL) -> uint32_t { return a ? a->clear_stencil : 0; }));

    g_cls_rp_color_arr = objc::register_class("MTLRenderPassColorAttachmentDescriptorArray", nsobj, sizeof(CypMTLRenderPassColorAttachmentArray));
    objc::register_method(g_cls_rp_color_arr, "objectAtIndexedSubscript:", reinterpret_cast<objc::IMP>(&rpcolor_arr_at));

    g_cls_rp_desc = objc::register_class("MTLRenderPassDescriptor", nsobj, sizeof(CypMTLRenderPassDescriptor));
    objc::register_class_method(g_cls_rp_desc, "renderPassDescriptor", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) -> void* {
        auto* d = static_cast<CypMTLRenderPassDescriptor*>(objc::alloc_object(c, sizeof(CypMTLRenderPassDescriptor)));
        // +0 convenience constructor: the caller's autorelease pool owns it.
        return objc::autorelease_object(static_cast<objc::ObjcObject*>(rpdesc_init(d, nullptr)));
    }));
    objc::register_method(g_cls_rp_desc, "init", reinterpret_cast<objc::IMP>(&rpdesc_init));
    objc::register_method(g_cls_rp_desc, "colorAttachments", reinterpret_cast<objc::IMP>(&rpdesc_color_atts));
    objc::register_method(g_cls_rp_desc, "depthAttachment", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL) -> void* {
        return d ? d->depth_attachment : nullptr;
    }));
    objc::register_method(g_cls_rp_desc, "stencilAttachment", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL) -> void* {
        return d ? d->stencil_attachment : nullptr;
    }));
    // Copy semantics of the Metal properties: the descriptor keeps its own attachment object.
    objc::register_method(g_cls_rp_desc, "setDepthAttachment:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL, CypMTLRenderPassColorAttachment* a) {
        if (d && d->depth_attachment && a && a != d->depth_attachment) rpatt_copy_values(d->depth_attachment, a);
    }));
    objc::register_method(g_cls_rp_desc, "setStencilAttachment:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL, CypMTLRenderPassColorAttachment* a) {
        if (d && d->stencil_attachment && a && a != d->stencil_attachment) rpatt_copy_values(d->stencil_attachment, a);
    }));
    objc::register_method(g_cls_rp_desc, "setRenderTargetWidth:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL, uint64_t v) { if (d) d->rt_width = v; }));
    objc::register_method(g_cls_rp_desc, "setRenderTargetHeight:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL, uint64_t v) { if (d) d->rt_height = v; }));
    objc::register_method(g_cls_rp_desc, "renderTargetWidth", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL) -> uint64_t { return d ? d->rt_width : 0; }));
    objc::register_method(g_cls_rp_desc, "renderTargetHeight", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL) -> uint64_t { return d ? d->rt_height : 0; }));
    objc::register_method(g_cls_rp_desc, "setTileWidth:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL, uint64_t w) { if (d) d->tile_width = w; }));
    objc::register_method(g_cls_rp_desc, "tileWidth", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL) -> uint64_t { return d ? d->tile_width : 0; }));
    objc::register_method(g_cls_rp_desc, "setTileHeight:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL, uint64_t h) { if (d) d->tile_height = h; }));
    objc::register_method(g_cls_rp_desc, "tileHeight", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor* d, objc::SEL) -> uint64_t { return d ? d->tile_height : 0; }));
    objc::register_method(g_cls_rp_desc, "setDefaultRasterSampleCount:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor*, objc::SEL, uint64_t) {}));
    objc::register_method(g_cls_rp_desc, "setRenderTargetArrayLength:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPassDescriptor*, objc::SEL, uint64_t) {}));

    g_cls_pso_color = objc::register_class("MTLRenderPipelineColorAttachmentDescriptor", nsobj, sizeof(CypMTLRenderPipelineColorAttachment));
    objc::register_method(g_cls_pso_color, "setPixelFormat:", reinterpret_cast<objc::IMP>(&psocolor_set_fmt));
    objc::register_method(g_cls_pso_color, "pixelFormat", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> uint64_t { return c ? c->pixel_format : 0; }));
    objc::register_method(g_cls_pso_color, "setBlendingEnabled:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL, bool v) { if (c) c->blending_enabled = v; }));
    objc::register_method(g_cls_pso_color, "isBlendingEnabled", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> bool { return c ? c->blending_enabled : false; }));
    objc::register_method(g_cls_pso_color, "setRgbBlendOperation:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL, uint64_t v) { if (c) c->rgb_blend_op = v; }));
    objc::register_method(g_cls_pso_color, "rgbBlendOperation", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> uint64_t { return c ? c->rgb_blend_op : 0; }));
    objc::register_method(g_cls_pso_color, "setAlphaBlendOperation:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL, uint64_t v) { if (c) c->alpha_blend_op = v; }));
    objc::register_method(g_cls_pso_color, "alphaBlendOperation", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> uint64_t { return c ? c->alpha_blend_op : 0; }));
    objc::register_method(g_cls_pso_color, "setSourceRGBBlendFactor:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL, uint64_t v) { if (c) c->src_rgb = v; }));
    objc::register_method(g_cls_pso_color, "sourceRGBBlendFactor", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> uint64_t { return c ? c->src_rgb : 1; }));
    objc::register_method(g_cls_pso_color, "setDestinationRGBBlendFactor:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL, uint64_t v) { if (c) c->dst_rgb = v; }));
    objc::register_method(g_cls_pso_color, "destinationRGBBlendFactor", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> uint64_t { return c ? c->dst_rgb : 0; }));
    objc::register_method(g_cls_pso_color, "setSourceAlphaBlendFactor:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL, uint64_t v) { if (c) c->src_alpha = v; }));
    objc::register_method(g_cls_pso_color, "sourceAlphaBlendFactor", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> uint64_t { return c ? c->src_alpha : 1; }));
    objc::register_method(g_cls_pso_color, "setDestinationAlphaBlendFactor:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL, uint64_t v) { if (c) c->dst_alpha = v; }));
    objc::register_method(g_cls_pso_color, "destinationAlphaBlendFactor", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> uint64_t { return c ? c->dst_alpha : 0; }));
    objc::register_method(g_cls_pso_color, "setWriteMask:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL, uint64_t v) { if (c) c->write_mask = v; }));
    objc::register_method(g_cls_pso_color, "writeMask", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineColorAttachment* c, objc::SEL) -> uint64_t { return c ? c->write_mask : 0xF; }));

    g_cls_pso_color_arr = objc::register_class("MTLRenderPipelineColorAttachmentDescriptorArray", nsobj, sizeof(CypMTLRenderPipelineColorAttachmentArray));
    objc::register_method(g_cls_pso_color_arr, "objectAtIndexedSubscript:", reinterpret_cast<objc::IMP>(&psocolor_arr_at));

    g_cls_pso_desc = objc::register_class("MTLRenderPipelineDescriptor", nsobj, sizeof(CypMTLRenderPipelineDescriptor));
    objc::register_method(g_cls_pso_desc, "init", reinterpret_cast<objc::IMP>(&psodesc_init));
    objc::register_method(g_cls_pso_desc, "setVertexFunction:", reinterpret_cast<objc::IMP>(&psodesc_set_vs));
    objc::register_method(g_cls_pso_desc, "setFragmentFunction:", reinterpret_cast<objc::IMP>(&psodesc_set_fs));
    objc::register_method(g_cls_pso_desc, "colorAttachments", reinterpret_cast<objc::IMP>(&psodesc_color_atts));
    objc::register_method(g_cls_pso_desc, "setDepthAttachmentPixelFormat:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL, uint64_t v) { if (d) d->depth_pixel_format = v; }));
    objc::register_method(g_cls_pso_desc, "depthAttachmentPixelFormat", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL) -> uint64_t { return d ? d->depth_pixel_format : 0; }));
    objc::register_method(g_cls_pso_desc, "setStencilAttachmentPixelFormat:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL, uint64_t v) { if (d) d->stencil_pixel_format = v; }));
    objc::register_method(g_cls_pso_desc, "stencilAttachmentPixelFormat", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL) -> uint64_t { return d ? d->stencil_pixel_format : 0; }));
    objc::register_method(g_cls_pso_desc, "setSampleCount:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL, uint64_t v) { if (d) d->sample_count = v; }));
    objc::register_method(g_cls_pso_desc, "setRasterSampleCount:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL, uint64_t v) { if (d) d->sample_count = v; }));
    objc::register_method(g_cls_pso_desc, "rasterSampleCount", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL) -> uint64_t { return d ? d->sample_count : 1; }));
    objc::register_method(g_cls_pso_desc, "setRasterizationEnabled:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL, bool v) { if (d) d->rasterization_enabled = v; }));
    objc::register_method(g_cls_pso_desc, "isRasterizationEnabled", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor* d, objc::SEL) -> bool { return d ? d->rasterization_enabled : true; }));
    objc::register_method(g_cls_pso_desc, "setVertexDescriptor:", reinterpret_cast<objc::IMP>(&psodesc_set_vertex_desc));
    objc::register_method(g_cls_pso_desc, "vertexDescriptor", reinterpret_cast<objc::IMP>(&psodesc_vertex_desc));

    // MTLVertexDescriptor family (see CypMTLVertexDescriptor).
    g_cls_vtx_attr = objc::register_class("MTLVertexAttributeDescriptor", nsobj, sizeof(CypMTLVertexAttributeDesc));
    objc::register_method(g_cls_vtx_attr, "init", default_init_imp<CypMTLVertexAttributeDesc>());
    objc::register_method(g_cls_vtx_attr, "setFormat:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexAttributeDesc* a, objc::SEL, uint64_t v) { if (a) a->format = v; }));
    objc::register_method(g_cls_vtx_attr, "format", reinterpret_cast<objc::IMP>(+[](CypMTLVertexAttributeDesc* a, objc::SEL) -> uint64_t { return a ? a->format : 0; }));
    objc::register_method(g_cls_vtx_attr, "setOffset:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexAttributeDesc* a, objc::SEL, uint64_t v) { if (a) a->offset = v; }));
    objc::register_method(g_cls_vtx_attr, "offset", reinterpret_cast<objc::IMP>(+[](CypMTLVertexAttributeDesc* a, objc::SEL) -> uint64_t { return a ? a->offset : 0; }));
    objc::register_method(g_cls_vtx_attr, "setBufferIndex:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexAttributeDesc* a, objc::SEL, uint64_t v) { if (a) a->buffer_index = v; }));
    objc::register_method(g_cls_vtx_attr, "bufferIndex", reinterpret_cast<objc::IMP>(+[](CypMTLVertexAttributeDesc* a, objc::SEL) -> uint64_t { return a ? a->buffer_index : 0; }));

    g_cls_vtx_layout = objc::register_class("MTLVertexBufferLayoutDescriptor", nsobj, sizeof(CypMTLVertexBufferLayoutDesc));
    objc::register_method(g_cls_vtx_layout, "init", default_init_imp<CypMTLVertexBufferLayoutDesc>());
    objc::register_method(g_cls_vtx_layout, "setStride:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexBufferLayoutDesc* l, objc::SEL, uint64_t v) { if (l) l->stride = v; }));
    objc::register_method(g_cls_vtx_layout, "stride", reinterpret_cast<objc::IMP>(+[](CypMTLVertexBufferLayoutDesc* l, objc::SEL) -> uint64_t { return l ? l->stride : 0; }));
    objc::register_method(g_cls_vtx_layout, "setStepFunction:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexBufferLayoutDesc* l, objc::SEL, uint64_t v) { if (l) l->step_function = v; }));
    objc::register_method(g_cls_vtx_layout, "stepFunction", reinterpret_cast<objc::IMP>(+[](CypMTLVertexBufferLayoutDesc* l, objc::SEL) -> uint64_t { return l ? l->step_function : 1; }));
    objc::register_method(g_cls_vtx_layout, "setStepRate:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexBufferLayoutDesc* l, objc::SEL, uint64_t v) { if (l) l->step_rate = v; }));
    objc::register_method(g_cls_vtx_layout, "stepRate", reinterpret_cast<objc::IMP>(+[](CypMTLVertexBufferLayoutDesc* l, objc::SEL) -> uint64_t { return l ? l->step_rate : 1; }));

    g_cls_vtx_attr_arr = objc::register_class("MTLVertexAttributeDescriptorArray", nsobj, sizeof(CypMTLVertexAttributeArray));
    objc::register_method(g_cls_vtx_attr_arr, "objectAtIndexedSubscript:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexAttributeArray* a, objc::SEL, uint64_t i) -> void* {
        if (a && i < kMtlMaxVertexSlots) return a->items[i];
        CYP_LOGW(kTag, "MTLVertexAttributeDescriptorArray[%llu]: index out of range", static_cast<unsigned long long>(i));
        return nullptr;
    }));
    objc::register_method(g_cls_vtx_attr_arr, "setObject:atIndexedSubscript:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexAttributeArray* a, objc::SEL, CypMTLVertexAttributeDesc* v, uint64_t i) {
        if (!a || i >= kMtlMaxVertexSlots || !a->items[i]) return;
        construct_defaults(a->items[i]);
        if (v && v->isa == g_cls_vtx_attr) {  // copied, like Metal
            a->items[i]->format = v->format;
            a->items[i]->offset = v->offset;
            a->items[i]->buffer_index = v->buffer_index;
        }
    }));
    g_cls_vtx_layout_arr = objc::register_class("MTLVertexBufferLayoutDescriptorArray", nsobj, sizeof(CypMTLVertexLayoutArray));
    objc::register_method(g_cls_vtx_layout_arr, "objectAtIndexedSubscript:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexLayoutArray* a, objc::SEL, uint64_t i) -> void* {
        if (a && i < kMtlMaxVertexSlots) return a->items[i];
        CYP_LOGW(kTag, "MTLVertexBufferLayoutDescriptorArray[%llu]: index out of range", static_cast<unsigned long long>(i));
        return nullptr;
    }));
    objc::register_method(g_cls_vtx_layout_arr, "setObject:atIndexedSubscript:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexLayoutArray* a, objc::SEL, CypMTLVertexBufferLayoutDesc* v, uint64_t i) {
        if (!a || i >= kMtlMaxVertexSlots || !a->items[i]) return;
        construct_defaults(a->items[i]);
        if (v && v->isa == g_cls_vtx_layout) {
            a->items[i]->stride = v->stride;
            a->items[i]->step_function = v->step_function;
            a->items[i]->step_rate = v->step_rate;
        }
    }));

    g_cls_vtx_desc = objc::register_class("MTLVertexDescriptor", nsobj, sizeof(CypMTLVertexDescriptor));
    objc::register_method(g_cls_vtx_desc, "init", reinterpret_cast<objc::IMP>(&vtxdesc_init));
    objc::register_class_method(g_cls_vtx_desc, "vertexDescriptor", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass*, objc::SEL) -> void* {
        return objc::autorelease_object(vtxdesc_new());  // +0 convenience constructor
    }));
    objc::register_method(g_cls_vtx_desc, "attributes", reinterpret_cast<objc::IMP>(+[](CypMTLVertexDescriptor* d, objc::SEL) -> void* {
        return d ? vtxdesc_reset_if_empty(d)->attrs : nullptr;
    }));
    objc::register_method(g_cls_vtx_desc, "layouts", reinterpret_cast<objc::IMP>(+[](CypMTLVertexDescriptor* d, objc::SEL) -> void* {
        return d ? vtxdesc_reset_if_empty(d)->layouts : nullptr;
    }));
    objc::register_method(g_cls_vtx_desc, "reset", reinterpret_cast<objc::IMP>(+[](CypMTLVertexDescriptor* d, objc::SEL) { vtxdesc_reset(d); }));
    auto vtxdesc_copy = +[](CypMTLVertexDescriptor* d, objc::SEL) -> void* {
        auto* c = vtxdesc_new();
        vtxdesc_copy_values(c, d);
        return c;
    };
    objc::register_method(g_cls_vtx_desc, "copy", reinterpret_cast<objc::IMP>(vtxdesc_copy));
    objc::register_method(g_cls_vtx_desc, "copyWithZone:", reinterpret_cast<objc::IMP>(+[](CypMTLVertexDescriptor* d, objc::SEL, void*) -> void* {
        auto* c = vtxdesc_new();
        vtxdesc_copy_values(c, d);
        return c;
    }));
    objc::register_method(g_cls_pso_desc, "setAlphaToCoverageEnabled:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor*, objc::SEL, bool) {}));
    objc::register_method(g_cls_pso_desc, "setInputPrimitiveTopology:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor*, objc::SEL, uint64_t) {}));
    objc::register_method(g_cls_pso_desc, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderPipelineDescriptor*, objc::SEL, void*) {}));

    g_cls_pso = objc::register_class("CypMTLRenderPipelineState", nsobj, sizeof(CypMTLRenderPipelineState));
    g_cls_compute_pso = objc::register_class("CypMTLComputePipelineState", nsobj, sizeof(CypMTLComputePipelineState));
    objc::register_method(g_cls_compute_pso, "maxTotalThreadsPerThreadgroup",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputePipelineState*, objc::SEL) -> uint64_t {
            return std::min<uint64_t>(1024, compute_limits().max_invocations);
        }));
    objc::register_method(g_cls_compute_pso, "threadExecutionWidth",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputePipelineState*, objc::SEL) -> uint64_t {
            // The translator models Metal's 32-lane SIMD-group inside the 64/128-lane wave (air_to_spirv.cpp,
            // var_sg_lane), so the SIMD width the shaders see is 32, as on Apple GPUs.
            return 32;
        }));
    objc::register_method(g_cls_compute_pso, "staticThreadgroupMemoryLength",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputePipelineState*, objc::SEL) -> uint64_t { return 0; }));

    g_cls_queue = objc::register_class("CypMTLCommandQueue", nsobj, sizeof(CypMTLCommandQueue));
    objc::register_method(g_cls_queue, "commandBuffer", reinterpret_cast<objc::IMP>(&queue_command_buffer));
    objc::register_method(g_cls_queue, "commandBufferWithDescriptor:", reinterpret_cast<objc::IMP>(+[](CypMTLCommandQueue* q, objc::SEL, void*) -> void* { return queue_command_buffer(q, nullptr); }));
    objc::register_method(g_cls_queue, "commandBufferWithUnretainedReferences", reinterpret_cast<objc::IMP>(&queue_command_buffer));
    objc::register_method(g_cls_queue, "device", reinterpret_cast<objc::IMP>(+[](CypMTLCommandQueue*, objc::SEL) -> void* { return g_default_device; }));
    objc::register_method(g_cls_queue, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLCommandQueue*, objc::SEL, void*) {}));

    g_cls_cmd_buf = objc::register_class("CypMTLCommandBuffer", nsobj, sizeof(CypMTLCommandBuffer));
    // MTLParallelRenderCommandEncoder: the game encodes the sub-encoders concurrently on worker threads, and Metal
    // executes them in creation order. Each sub-encoder records into its own secondary command buffer
    // (RENDER_PASS_CONTINUE inside the root's render pass, begun with SECONDARY_COMMAND_BUFFERS contents); endEncoding
    // executes them in creation order. Recording into one shared VkCommandBuffer interleaved their draws in
    // whatever order the threads took the lock, which reordered blending / depth-equal passes from frame to frame.
    struct ParallelRenderEnc : objc::ObjcObject {
        CypMTLCommandBuffer* cmd_buf = nullptr;
        CypMTLRenderCommandEncoder* root_enc = nullptr;
        std::vector<CypMTLRenderCommandEncoder*>* subs = nullptr;  // creation order (objects are calloc'ed)
    };
    static objc::ObjcClass* cls_parallel_enc = objc::register_class("CypMTLParallelRenderCommandEncoder", nsobj, sizeof(ParallelRenderEnc));
    objc::register_method(cls_parallel_enc, "renderCommandEncoder", reinterpret_cast<objc::IMP>(+[](ParallelRenderEnc* pe, objc::SEL) -> void* {
        if (!pe) return nullptr;
        auto* sub = static_cast<CypMTLRenderCommandEncoder*>(objc::alloc_object(g_cls_render_enc, sizeof(CypMTLRenderCommandEncoder)));
        sub->cmd_buf = pe->cmd_buf;
        sub->rec = nullptr;  // no recording target until its secondary command buffer exists
        sub->parallel_child = true;
        sub->parallel_root = pe->root_enc;
        sub->raster = EncoderRasterState{};  // each sub-encoder starts from the Metal defaults
        sub->vs_args_dirty = true;
        sub->fs_args_dirty = true;
        CypMTLRenderCommandEncoder* root = pe->root_enc;
        if (!root || !root->in_render_pass || !pe->cmd_buf || pe->cmd_buf->cmd == VK_NULL_HANDLE || !pe->subs) {
            return adopt_cb_transient(pe->cmd_buf, sub);  // the root pass was skipped: the sub-encoder records nothing
        }
        sub->is_swapchain_pass = root->is_swapchain_pass;
        sub->active_render_pass = root->active_render_pass;
        sub->active_sig = root->active_sig;
        sub->active_fb = root->active_fb;
        sub->cur_vp = root->cur_vp;
        sub->cur_sc = root->cur_sc;
        // Shared recording mode on pe->cmd_buf: pool list has g_cmd_pool_mtx, g_cmd_handles has g_cmd_handles_mtx,
        // and pe->cmd_buf->rec_mtx serializes pe->subs without stalling sibling recording threads on g_vk_cmd_mtx.
        {
            RecGuard rg(pe->cmd_buf);
            const VkCommandPool sec_pool = cmd_pool_acquire_locked();
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cbai.commandPool = sec_pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            cbai.commandBufferCount = 1;
            VkCommandBuffer sec = VK_NULL_HANDLE;
            if (sec_pool == VK_NULL_HANDLE || vkAllocateCommandBuffers(g_vk->device(), &cbai, &sec) != VK_SUCCESS ||
                sec == VK_NULL_HANDLE) {
                static std::atomic<uint32_t> s_warn{0};
                if (s_warn.fetch_add(1, std::memory_order_relaxed) < 4) {
                    CYP_LOGE(kTag, "Parallel render encoder: secondary command buffer allocation failed, sub-encoder dropped");
                }
                if (sec_pool != VK_NULL_HANDLE) cmd_pool_release_locked(sec_pool, nullptr, 0);
                return adopt_cb_transient(pe->cmd_buf, sub);
            }
            VkCommandBufferInheritanceInfo inh{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
            inh.renderPass = root->active_render_pass;
            inh.subpass = 0;
            inh.framebuffer = root->active_fb;
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT | VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
            bi.pInheritanceInfo = &inh;
            vkBeginCommandBuffer(sec, &bi);
            // Recording state of the secondary: nothing bound yet (raster_owner, descriptor set, topology unknown).
            auto* rec = new CypMTLCommandBuffer();
            rec->cmd = sec;
            rec->pool = sec_pool;
            rec->raster_owner = nullptr;
            rec->graphics_desc_bound = false;
            rec->cur_prim_topology = -1;
            rec->cur_prim_restart = -1;
            sub->rec = rec;
            sub->in_render_pass = true;
            {
                std::lock_guard hlock(g_cmd_handles_mtx);
                g_cmd_handles[pe->cmd_buf].secondaries.push_back({sec_pool, sec});  // freed once the primary completed
            }
            pe->subs->push_back(sub);
        }
        // The parallel encoder reads the sub-encoder again at its own endEncoding, after the worker thread that
        // recorded it may have popped its pool: the command buffer's reference keeps it alive until completion.
        return adopt_cb_transient(pe->cmd_buf, sub);
    }));
    objc::register_method(cls_parallel_enc, "endEncoding", reinterpret_cast<objc::IMP>(+[](ParallelRenderEnc* pe, objc::SEL) {
        if (!pe) return;
        CypMTLRenderCommandEncoder* root = pe->root_enc;
        std::vector<CypMTLRenderCommandEncoder*>* subs = nullptr;
        if (pe->cmd_buf) {
            RecGuard rg(pe->cmd_buf);
            subs = pe->subs;
            pe->subs = nullptr;
        } else {
            subs = pe->subs;
            pe->subs = nullptr;
        }
        if (subs) {
            std::vector<VkCommandBuffer> secs;
            secs.reserve(subs->size());
            for (CypMTLRenderCommandEncoder* sub : *subs) {
                if (root) {
                    root->prof_draws += sub->prof_draws;
                    root->prof_verts += sub->prof_verts;
                    root->skin_verts += sub->skin_verts;
                    root->static_verts += sub->static_verts;
                    root->skin_draws += sub->skin_draws;
                    lrz_stats::merge(root, sub);
                }
                CypMTLCommandBuffer* rec = sub->rec;
                if (!rec) continue;
                {
                    RecGuard srg(rec);
                    if (!rec->committed) {
                        static std::atomic<uint32_t> s_warn{0};
                        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 4) {
                            CYP_LOGW(kTag, "Parallel render encoder ended before its sub-encoder %p: closing it", static_cast<void*>(sub));
                        }
                        vkEndCommandBuffer(rec->cmd);
                        rec->committed = true;
                        sub->in_render_pass = false;
                    }
                    secs.push_back(rec->cmd);
                }
                sub->rec = nullptr;  // the sub-encoder is finished: later calls on it record nothing
                delete rec;
            }
            if (pe->cmd_buf) {
                RecGuard rg(pe->cmd_buf);
                if (!secs.empty() && root && root->in_render_pass && pe->cmd_buf->cmd != VK_NULL_HANDLE) {
                    vkCmdExecuteCommands(pe->cmd_buf->cmd, static_cast<uint32_t>(secs.size()), secs.data());
                }
                // Bound state of a primary command buffer is undefined after vkCmdExecuteCommands.
                pe->cmd_buf->raster_owner = nullptr;
                pe->cmd_buf->graphics_desc_bound = false;
                pe->cmd_buf->compute_desc_bound = false;
                pe->cmd_buf->cur_prim_topology = -1;
                pe->cmd_buf->cur_prim_restart = -1;
            }
            delete subs;
        }
        if (root) enc_end_encoding(root, nullptr);
    }));
    objc::register_method(cls_parallel_enc, "setColorStoreAction:atIndex:",
        reinterpret_cast<objc::IMP>(+[](ParallelRenderEnc*, objc::SEL, uint64_t sa, uint64_t idx) { note_late_store_action("color", sa, idx); }));
    objc::register_method(cls_parallel_enc, "setDepthStoreAction:",
        reinterpret_cast<objc::IMP>(+[](ParallelRenderEnc*, objc::SEL, uint64_t sa) { note_late_store_action("depth", sa, 0); }));
    objc::register_method(cls_parallel_enc, "setStencilStoreAction:",
        reinterpret_cast<objc::IMP>(+[](ParallelRenderEnc*, objc::SEL, uint64_t sa) { note_late_store_action("stencil", sa, 0); }));
    objc::register_method(cls_parallel_enc, "pushDebugGroup:", reinterpret_cast<objc::IMP>(+[](ParallelRenderEnc*, objc::SEL, void*) {}));
    objc::register_method(cls_parallel_enc, "popDebugGroup", reinterpret_cast<objc::IMP>(+[](ParallelRenderEnc*, objc::SEL) {}));
    objc::register_method(cls_parallel_enc, "setLabel:", reinterpret_cast<objc::IMP>(+[](ParallelRenderEnc*, objc::SEL, void*) {}));

    objc::register_method(g_cls_cmd_buf, "renderCommandEncoderWithDescriptor:", reinterpret_cast<objc::IMP>(&cb_render_encoder));
    objc::register_method(g_cls_cmd_buf, "parallelRenderCommandEncoderWithDescriptor:",
        reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer* cb, objc::SEL, CypMTLRenderPassDescriptor* rpd) -> void* {
            auto* pe = static_cast<ParallelRenderEnc*>(objc::alloc_object(cls_parallel_enc, sizeof(ParallelRenderEnc)));
            pe->cmd_buf = cb;
            pe->root_enc = static_cast<CypMTLRenderCommandEncoder*>(cb_render_encoder_impl(cb, rpd, true));
            pe->subs = new std::vector<CypMTLRenderCommandEncoder*>();
            // A parallel encoder that is never ended still owns its list.
            objc::set_object_dtor(pe, +[](objc::ObjcObject* o) {
                auto* p = static_cast<ParallelRenderEnc*>(o);
                delete p->subs;
                p->subs = nullptr;
            });
            // The root encoder is internal (the game never sees it): its creation reference goes to the command
            // buffer. The parallel encoder itself is returned at +0 like every encoder.
            adopt_cb_transient(cb, pe->root_enc, /*returned_to_game=*/false);
            return adopt_cb_transient(cb, pe);
        }));
    objc::register_method(g_cls_cmd_buf, "blitCommandEncoder", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::cb_blit_encoder));
    objc::register_method(g_cls_cmd_buf, "blitCommandEncoderWithDescriptor:", reinterpret_cast<objc::IMP>(&ExtraMetalTypes::cb_blit_encoder));
    objc::register_method(g_cls_cmd_buf, "computeCommandEncoder", reinterpret_cast<objc::IMP>(&cb_compute_encoder));
    objc::register_method(g_cls_cmd_buf, "computeCommandEncoderWithDescriptor:", reinterpret_cast<objc::IMP>(&cb_compute_encoder));
    objc::register_method(g_cls_cmd_buf, "presentDrawable:",
        reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer* cb, objc::SEL s, CypCAMetalDrawable* drw) {
            g_stat_present_plain.fetch_add(1, std::memory_order_relaxed);
            cb_present_drawable(cb, s, drw);
        }));
    // The duration / time is not honoured: the drawable is shown when its command buffer is done, like a plain
    // present. The counters tell how often the game asks for a timed present and for how long.
    objc::register_method(g_cls_cmd_buf, "presentDrawable:afterMinimumDuration:",
        reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer* cb, objc::SEL s, CypCAMetalDrawable* drw, double seconds) {
            g_stat_present_min_duration.fetch_add(1, std::memory_order_relaxed);
            const uint64_t us = seconds > 0 ? static_cast<uint64_t>(seconds * 1e6) : 0;
            uint64_t seen = g_stat_present_duration_max_us.load(std::memory_order_relaxed);
            while (us > seen && !g_stat_present_duration_max_us.compare_exchange_weak(seen, us, std::memory_order_relaxed)) {}
            cb_present_drawable(cb, s, drw);
        }));
    objc::register_method(g_cls_cmd_buf, "presentDrawable:atTime:",
        reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer* cb, objc::SEL s, CypCAMetalDrawable* drw, double) {
            g_stat_present_at_time.fetch_add(1, std::memory_order_relaxed);
            cb_present_drawable(cb, s, drw);
        }));
    objc::register_method(g_cls_cmd_buf, "enqueue", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer*, objc::SEL) {}));
    objc::register_method(g_cls_cmd_buf, "commit", reinterpret_cast<objc::IMP>(&cb_commit));
    objc::register_method(g_cls_cmd_buf, "waitUntilScheduled", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer*, objc::SEL) {}));
    objc::register_method(g_cls_cmd_buf, "waitUntilCompleted", reinterpret_cast<objc::IMP>(&cb_wait_completed));
    objc::register_method(g_cls_cmd_buf, "addCompletedHandler:", reinterpret_cast<objc::IMP>(&cb_add_completed_handler));
    objc::register_method(g_cls_cmd_buf, "addScheduledHandler:", reinterpret_cast<objc::IMP>(&cb_add_scheduled_handler));
    objc::register_method(g_cls_cmd_buf, "GPUStartTime", reinterpret_cast<objc::IMP>(&cb_gpu_start_time));
    objc::register_method(g_cls_cmd_buf, "GPUEndTime", reinterpret_cast<objc::IMP>(&cb_gpu_end_time));
    objc::register_method(g_cls_cmd_buf, "kernelStartTime", reinterpret_cast<objc::IMP>(&cb_gpu_start_time));
    objc::register_method(g_cls_cmd_buf, "kernelEndTime", reinterpret_cast<objc::IMP>(&cb_gpu_end_time));
    objc::register_method(g_cls_cmd_buf, "error", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer*, objc::SEL) -> void* { return nullptr; }));
    objc::register_method(g_cls_cmd_buf, "pushDebugGroup:", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer*, objc::SEL, void*) {}));
    objc::register_method(g_cls_cmd_buf, "popDebugGroup", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer*, objc::SEL) {}));
    // The value is applied when the GPU finished this command buffer (completion thread), not at encode
    // time: CPU code polling signaledValue / listeners must not see it before the GPU work is done.
    objc::register_method(g_cls_cmd_buf, "encodeSignalEvent:value:", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer* cb, objc::SEL, ExtraMetalTypes::SharedEvent* ev, uint64_t val) {
        if (ev && ev->isa == ExtraMetalTypes::cls_shared_event()) {
            cb_queue_event_signal(cb, ev, &ev->signaled_value, val);
        } else if (ev) {
            ev_order::g_plain_signals.fetch_add(1, std::memory_order_relaxed);  // MTLEvent (newEvent): ignored
        }
    }));
    // Same-queue waits are satisfied by submission order (every command buffer starts with a full
    // memory barrier); a value only the CPU will set later cannot be waited for on the GPU here.
    objc::register_method(g_cls_cmd_buf, "encodeWaitForEvent:value:", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer* cb, objc::SEL, ExtraMetalTypes::SharedEvent* ev, uint64_t val) {
        if (ev && ev->isa != ExtraMetalTypes::cls_shared_event()) {
            ev_order::g_plain_waits.fetch_add(1, std::memory_order_relaxed);  // MTLEvent (newEvent): ignored
            return;
        }
        if (ev) cb_queue_event_wait(cb, ev, &ev->signaled_value, val);
        if (ev && ev->signaled_value.load(std::memory_order_acquire) < val) {
            static std::atomic<uint32_t> s_log{0};
            if (s_log.fetch_add(1, std::memory_order_relaxed) < 5) {
                CYP_LOGI(kTag, "encodeWaitForEvent: event %p value %llu not signalled yet at encode time (current %llu); "
                         "relying on queue order", static_cast<void*>(ev), static_cast<unsigned long long>(val),
                         static_cast<unsigned long long>(ev->signaled_value.load(std::memory_order_relaxed)));
            }
        }
    }));
    objc::register_method(g_cls_cmd_buf, "status", reinterpret_cast<objc::IMP>(&cb_status));
    objc::register_method(g_cls_cmd_buf, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer*, objc::SEL, void*) {}));

    ExtraMetalTypes::cls_blit_enc() = objc::register_class("CypMTLBlitCommandEncoder", nsobj, sizeof(ExtraMetalTypes::BlitEncoder));
    // Buffer blits run on the GPU in command order (earlier builds did them with memcpy/memset at encode
    // time: before the GPU work that produces the source, and racing with in-flight readers of the
    // destination). Caller holds g_vk_cmd_mtx.
    static auto transfer_barrier_in = +[](VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
        count_barrier(kBarXferIn);
    };
    // Image copies / texture-buffer copies only; buffer copies and fills defer it (xfer_begin_locked).
    static auto transfer_barrier_out = +[](VkCommandBuffer cmd) {
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_HOST_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                             nullptr);
        count_barrier(kBarComputeFinish);
    };
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "copyFromBuffer:sourceOffset:toBuffer:destinationOffset:size:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLBuffer* src, uint64_t soff, CypMTLBuffer* dst, uint64_t doff, uint64_t sz) {
            if (!src || !dst || sz == 0 || soff + sz > src->vk_buf.size || doff + sz > dst->vk_buf.size) {
                static std::atomic<uint32_t> s_warn{0};
                if (sz && s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
                    CYP_LOGW(kTag, "blit copyFromBuffer: invalid range src=%p+%llu dst=%p+%llu size=%llu (skipped)",
                             static_cast<void*>(src), static_cast<unsigned long long>(soff), static_cast<void*>(dst),
                             static_cast<unsigned long long>(doff), static_cast<unsigned long long>(sz));
                }
                return;
            }
            if (!be || !be->cmd_buf || be->cmd_buf->cmd == VK_NULL_HANDLE || src->vk_buf.buffer == VK_NULL_HANDLE ||
                dst->vk_buf.buffer == VK_NULL_HANDLE) {
                if (src->vk_buf.mapped && dst->vk_buf.mapped) {
                    std::memmove(static_cast<uint8_t*>(dst->vk_buf.mapped) + doff,
                                 static_cast<const uint8_t*>(src->vk_buf.mapped) + soff, sz);
                }
                return;
            }
            uint64_t rb, re, wb, we;
            xfer_range(src->vk_buf, soff, sz, rb, re);
            xfer_range(dst->vk_buf, doff, sz, wb, we);
            // Recording mode: xfer_begin_locked and the copy only touch this command buffer (130-150 buffer copies
            // per frame took the lock exclusively until 0.1.95, each one stopping all recording threads).
            RecGuard rg(be->cmd_buf);
            xfer_begin_locked(be->cmd_buf, rb, re, wb, we);
            VkBufferCopy bc{soff, doff, sz};
            vkCmdCopyBuffer(be->cmd_buf->cmd, src->vk_buf.buffer, dst->vk_buf.buffer, 1, &bc);
        }));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "fillBuffer:range:value:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLBuffer* buf, NSRange range, uint8_t val) {
            if (!buf || range.length == 0 || range.location + range.length > buf->vk_buf.size) return;
            if (!be || !be->cmd_buf || be->cmd_buf->cmd == VK_NULL_HANDLE || buf->vk_buf.buffer == VK_NULL_HANDLE) {
                if (buf->vk_buf.mapped) std::memset(static_cast<uint8_t*>(buf->vk_buf.mapped) + range.location, val, range.length);
                return;
            }
            // vkCmdFillBuffer needs 4-byte aligned offset/size: the unaligned head/tail bytes are copied
            // from a pattern buffer holding every byte value 4 times.
            static vk::VkAllocatedBuffer s_pattern{};
            static std::once_flag s_once;
            std::call_once(s_once, [] {
                if (g_vk->create_buffer(1024, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, s_pattern) &&
                    s_pattern.mapped) {
                    auto* p = static_cast<uint8_t*>(s_pattern.mapped);
                    for (uint32_t i = 0; i < 1024; ++i) p[i] = static_cast<uint8_t>(i / 4);
                }
            });
            const uint64_t begin = range.location, end = range.location + range.length;
            constexpr uint64_t kAlignMask = ~static_cast<uint64_t>(3);
            const uint64_t a_begin = std::min<uint64_t>(end, (begin + 3) & kAlignMask);
            const uint64_t a_end = std::max<uint64_t>(a_begin, end & kAlignMask);
            uint64_t wb, we;
            xfer_range(buf->vk_buf, begin, end - begin, wb, we);
            RecGuard rg(be->cmd_buf);  // recording mode: only this command buffer is touched
            VkCommandBuffer cmd = be->cmd_buf->cmd;
            xfer_begin_locked(be->cmd_buf, 0, 0, wb, we);  // the edge pattern buffer is never written after setup
            if (a_end > a_begin) {
                vkCmdFillBuffer(cmd, buf->vk_buf.buffer, a_begin, a_end - a_begin, 0x01010101u * val);
            }
            VkBufferCopy edges[2];
            uint32_t ne = 0;
            if (a_begin > begin) edges[ne++] = {static_cast<VkDeviceSize>(val) * 4, begin, a_begin - begin};
            if (end > a_end && a_end >= a_begin) edges[ne++] = {static_cast<VkDeviceSize>(val) * 4, a_end, end - a_end};
            if (ne && s_pattern.buffer != VK_NULL_HANDLE) {
                vkCmdCopyBuffer(cmd, s_pattern.buffer, buf->vk_buf.buffer, ne, edges);
            }
        }));
    // Texture buffers (MTLTextureTypeTextureBuffer) have no VkImage: blits to/from them are linear copies
    // of `elems` elements over the backing buffer memory (Metal: origin.x / size.width in elements).
    static auto tbuf_copy = +[](ExtraMetalTypes::BlitEncoder* be, const char* what, VkBuffer src, uint64_t soff,
                                uint64_t src_limit, VkBuffer dst, uint64_t doff, uint64_t dst_limit, uint64_t bytes) {
        if (!be || !be->cmd_buf || be->cmd_buf->cmd == VK_NULL_HANDLE || src == VK_NULL_HANDLE ||
            dst == VK_NULL_HANDLE || bytes == 0 || soff + bytes > src_limit || doff + bytes > dst_limit) {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 8) {
                CYP_LOGW(kTag, "blit %s (texture buffer): invalid copy src+%llu/%llu dst+%llu/%llu %llu bytes, skipped",
                         what, static_cast<unsigned long long>(soff), static_cast<unsigned long long>(src_limit),
                         static_cast<unsigned long long>(doff), static_cast<unsigned long long>(dst_limit),
                         static_cast<unsigned long long>(bytes));
            }
            return;
        }
        static std::atomic<uint32_t> s_log{0};
        if (s_log.fetch_add(1, std::memory_order_relaxed) < 8) {
            CYP_LOGI(kTag, "blit %s (texture buffer): %llu bytes", what, static_cast<unsigned long long>(bytes));
        }
        std::lock_guard cmd_lock(g_vk_cmd_mtx);
        flush_compute_writes_locked(be->cmd_buf);  // deferred buffer copies: ordered like before
        transfer_barrier_in(be->cmd_buf->cmd);
        VkBufferCopy bc{soff, doff, bytes};
        vkCmdCopyBuffer(be->cmd_buf->cmd, src, dst, 1, &bc);
        transfer_barrier_out(be->cmd_buf->cmd);
    };
    static auto blit_buf_to_tex = +[](
        ExtraMetalTypes::BlitEncoder* be, CypMTLBuffer* src, uint64_t soff, uint64_t sbpr, uint64_t sbpi,
        MTLSize ssize, CypMTLTexture* dst, uint64_t dslice, uint64_t dlevel, MTLOrigin dorig) {
        if (dst && dst->tbuf_vk != VK_NULL_HANDLE && src) {
            const uint64_t bpp = dst->tbuf_bpp ? dst->tbuf_bpp : 1;
            tbuf_copy(be, "copyFromBuffer->TexBuf", src->vk_buf.buffer, soff, src->vk_buf.size, dst->tbuf_vk,
                      dst->tbuf_vk_off + dorig.x * bpp, dst->tbuf_vk_off + dst->tbuf_bytes, ssize.width * bpp);
            return;
        }
        if (!be || !be->cmd_buf || be->cmd_buf->cmd == VK_NULL_HANDLE ||
            !src || src->vk_buf.buffer == VK_NULL_HANDLE ||
            !dst || dst->vk_img.image == VK_NULL_HANDLE ||
            ssize.width == 0 || ssize.height == 0) {
            return;
        }
        uint32_t blk_bytes = 4, blk_dim = 1;
        vk_format_block_info(dst->vk_img.format, blk_bytes, blk_dim);
        uint64_t row_blocks = std::max<uint64_t>(1, (ssize.width + blk_dim - 1) / blk_dim);
        uint64_t packed_bpr = row_blocks * blk_bytes;

        VkBufferImageCopy bic{};
        bic.bufferOffset = soff;
        if (sbpr >= packed_bpr && (sbpr % blk_bytes) == 0) {
            bic.bufferRowLength = static_cast<uint32_t>((sbpr / blk_bytes) * blk_dim);
        }
        const bool is_3d_img = dst->vk_img.depth > 1;
        const uint32_t depth_n = is_3d_img ? static_cast<uint32_t>(std::max<uint64_t>(1, ssize.depth)) : 1u;
        if (depth_n > 1 && sbpr > 0 && sbpi > 0 && (sbpi % sbpr) == 0) {
            bic.bufferImageHeight = static_cast<uint32_t>((sbpi / sbpr) * blk_dim);
        }
        // Level and slice are relative to `dst`, which may be a view (until 0.1.184 they addressed its parent image).
        if (dst->view_base_mip || dst->view_base_layer) {
            g_stat_tex_copy[kTcUploadViews].fetch_add(1, std::memory_order_relaxed);
        }
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst->view_base_mip + static_cast<uint32_t>(dlevel),
                                is_3d_img ? 0u : dst->view_base_layer + static_cast<uint32_t>(dslice), 1};
        bic.imageOffset = {static_cast<int32_t>(dorig.x), static_cast<int32_t>(dorig.y),
                           is_3d_img ? static_cast<int32_t>(dorig.z) : 0};
        bic.imageExtent = {static_cast<uint32_t>(ssize.width), static_cast<uint32_t>(ssize.height), depth_n};

        {
            std::lock_guard cmd_lock(g_vk_cmd_mtx);
            CypMTLCommandBuffer* cb = be->cmd_buf;
            g_stat_uploads.fetch_add(1, std::memory_order_relaxed);
            if (cb->last_upload_image == dst->vk_img.image) {
                g_stat_uploads_same_image.fetch_add(1, std::memory_order_relaxed);
            }
            cb->last_upload_image = dst->vk_img.image;
            // The engine uploads a texture as a series of copies (one per mip level / slice). The series shares one
            // transition into TRANSFER_DST and one back (upload_run_close_locked) as long as its copies write
            // disjoint regions and nothing else is waiting to be flushed (the source may come from a deferred
            // buffer copy or a dispatch).
            const CypMTLCommandBuffer::UploadBox box{
                bic.imageSubresource.mipLevel, bic.imageSubresource.baseArrayLayer,
                bic.imageOffset.x, bic.imageOffset.y, bic.imageOffset.z,
                bic.imageOffset.x + static_cast<int32_t>(bic.imageExtent.width),
                bic.imageOffset.y + static_cast<int32_t>(bic.imageExtent.height),
                bic.imageOffset.z + static_cast<int32_t>(bic.imageExtent.depth)};
            constexpr uint8_t kBoxes = static_cast<uint8_t>(sizeof(cb->upload_boxes) / sizeof(cb->upload_boxes[0]));
            bool joins = cb->upload_image == dst->vk_img.image && !cb->compute_finish_pending && !cb->xfer_pending &&
                         cb->upload_n < kBoxes;
            for (uint8_t i = 0; joins && i < cb->upload_n; ++i) {
                const auto& b = cb->upload_boxes[i];
                if (b.mip == box.mip && b.layer == box.layer && box.x0 < b.x1 && b.x0 < box.x1 && box.y0 < b.y1 &&
                    b.y0 < box.y1 && box.z0 < b.z1 && b.z0 < box.z1) {
                    joins = false;  // writes over an earlier copy of the run: keep them ordered
                }
            }
            if (!joins) {
                flush_compute_writes_locked(cb);  // closes the previous run; flushes deferred dispatches / buffer copies
                cmd_transition_image(cb->cmd, dst->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, dst->vk_img.mip_levels,
                                     dst->vk_img.array_layers, dst->vk_img.current_layout,
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                g_stat_layout_site[kLaySiteUpload].fetch_add(1, std::memory_order_relaxed);
                cb->upload_image = dst->vk_img.image;
                cb->upload_home = tex_home_layout(dst);
                cb->upload_mips = dst->vk_img.mip_levels;
                cb->upload_layers = dst->vk_img.array_layers;
                cb->upload_n = 0;
                // What the image is in once this command buffer has run (the run is always closed inside it).
                dst->vk_img.current_layout = cb->upload_home;
            }
            cb->upload_boxes[cb->upload_n++] = box;
            vkCmdCopyBufferToImage(cb->cmd, src->vk_buf.buffer, dst->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   1, &bic);
        }
        log_video_sized_upload("blit copyFromBuffer->Tex", dst, ssize.width, ssize.height,
                               src->vk_buf.mapped ? static_cast<const uint8_t*>(src->vk_buf.mapped) + soff : nullptr, sbpr);

        uint64_t uc = g_upload_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (uc <= 5) {
            CYP_LOGI(kTag, "Upload #%llu: blit copyFromBuffer->Tex %llux%llu mip=%llu slice=%llu",
                     static_cast<unsigned long long>(uc),
                     static_cast<unsigned long long>(ssize.width),
                     static_cast<unsigned long long>(ssize.height),
                     static_cast<unsigned long long>(dlevel),
                     static_cast<unsigned long long>(dslice));
        }
    };
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLBuffer* s, uint64_t soff, uint64_t sbpr, uint64_t sbpi, MTLSize ssz, CypMTLTexture* dst, uint64_t dsl, uint64_t dlvl, MTLOrigin dorig) {
            blit_buf_to_tex(be, s, soff, sbpr, sbpi, ssz, dst, dsl, dlvl, dorig);
        }));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "copyFromBuffer:sourceOffset:sourceBytesPerRow:sourceBytesPerImage:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:options:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLBuffer* s, uint64_t soff, uint64_t sbpr, uint64_t sbpi, MTLSize ssz, CypMTLTexture* dst, uint64_t dsl, uint64_t dlvl, MTLOrigin dorig, uint64_t) {
            blit_buf_to_tex(be, s, soff, sbpr, sbpi, ssz, dst, dsl, dlvl, dorig);
        }));
    // Texture -> buffer readback (GPU copy in command order; the CPU reads the buffer after completion).
    static auto blit_tex_to_buf = +[](
        ExtraMetalTypes::BlitEncoder* be, CypMTLTexture* src, uint64_t sslice, uint64_t slevel, MTLOrigin sorig,
        MTLSize ssize, CypMTLBuffer* dst, uint64_t doff, uint64_t dbpr, uint64_t dbpi) {
        if (src && src->tbuf_vk != VK_NULL_HANDLE && dst) {
            const uint64_t bpp = src->tbuf_bpp ? src->tbuf_bpp : 1;
            tbuf_copy(be, "copyFromTexBuf->Buffer", src->tbuf_vk, src->tbuf_vk_off + sorig.x * bpp,
                      src->tbuf_vk_off + src->tbuf_bytes, dst->vk_buf.buffer, doff, dst->vk_buf.size,
                      ssize.width * bpp);
            return;
        }
        if (!be || !be->cmd_buf || be->cmd_buf->cmd == VK_NULL_HANDLE || !src || src->vk_img.image == VK_NULL_HANDLE ||
            !dst || dst->vk_buf.buffer == VK_NULL_HANDLE || ssize.width == 0 || ssize.height == 0) {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
                CYP_LOGW(kTag, "blit copyFromTexture:toBuffer: skipped (src=%p img=%d dst=%p size=%llux%llu)",
                         static_cast<void*>(src), src && src->vk_img.image != VK_NULL_HANDLE ? 1 : 0,
                         static_cast<void*>(dst), static_cast<unsigned long long>(ssize.width),
                         static_cast<unsigned long long>(ssize.height));
            }
            return;
        }
        const VkFormat fmt = src->vk_img.format;
        uint32_t blk_bytes = 4, blk_dim = 1;
        vk_format_block_info(fmt, blk_bytes, blk_dim);
        const uint64_t row_blocks = std::max<uint64_t>(1, (ssize.width + blk_dim - 1) / blk_dim);
        const bool is_3d_img = src->vk_img.depth > 1;
        const uint32_t depth_n = is_3d_img ? static_cast<uint32_t>(std::max<uint64_t>(1, ssize.depth)) : 1u;
        const uint64_t rows = (ssize.height + blk_dim - 1) / blk_dim;
        const uint64_t bpr = dbpr ? dbpr : row_blocks * blk_bytes;
        const uint64_t need = doff + bpr * (rows - 1) + row_blocks * blk_bytes +
                              (depth_n > 1 ? (dbpi ? dbpi : bpr * rows) * (depth_n - 1) : 0);
        if (need > dst->vk_buf.size) {
            CYP_LOGW(kTag, "blit copyFromTexture:toBuffer: destination too small (%llu > %llu), skipped "
                     "(tex %ux%u VkFormat %d, region %llux%llux%u at %llu,%llu, doff=%llu bpr=%llu bpi=%llu)",
                     static_cast<unsigned long long>(need), static_cast<unsigned long long>(dst->vk_buf.size),
                     src->vk_img.width, src->vk_img.height, static_cast<int>(fmt),
                     static_cast<unsigned long long>(ssize.width), static_cast<unsigned long long>(ssize.height), depth_n,
                     static_cast<unsigned long long>(sorig.x), static_cast<unsigned long long>(sorig.y),
                     static_cast<unsigned long long>(doff), static_cast<unsigned long long>(dbpr),
                     static_cast<unsigned long long>(dbpi));
            return;
        }
        VkBufferImageCopy bic{};
        bic.bufferOffset = doff;
        if (dbpr >= row_blocks * blk_bytes && (dbpr % blk_bytes) == 0) {
            bic.bufferRowLength = static_cast<uint32_t>((dbpr / blk_bytes) * blk_dim);
        }
        if (depth_n > 1 && dbpr > 0 && dbpi > 0 && (dbpi % dbpr) == 0) {
            bic.bufferImageHeight = static_cast<uint32_t>((dbpi / dbpr) * blk_dim);
        }
        const VkImageAspectFlags aspect =
            vk_format_is_depth(fmt) ? (fmt == VK_FORMAT_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT)
                                    : VK_IMAGE_ASPECT_COLOR_BIT;
        const uint32_t mip = src->view_base_mip + static_cast<uint32_t>(slevel);
        const uint32_t layer = src->view_base_layer + static_cast<uint32_t>(sslice);
        bic.imageSubresource = {aspect, mip, is_3d_img ? 0u : layer, 1};
        bic.imageOffset = {static_cast<int32_t>(sorig.x), static_cast<int32_t>(sorig.y),
                           is_3d_img ? static_cast<int32_t>(sorig.z) : 0};
        bic.imageExtent = {static_cast<uint32_t>(ssize.width), static_cast<uint32_t>(ssize.height), depth_n};
        VkImageAspectFlags bar_aspect = aspect;
        if (fmt == VK_FORMAT_D24_UNORM_S8_UINT || fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
            bar_aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        }
        std::lock_guard cmd_lock(g_vk_cmd_mtx);
        g_stat_layout_site[kLaySiteReadback].fetch_add(2, std::memory_order_relaxed);
        flush_compute_writes_locked(be->cmd_buf);  // deferred buffer copies: ordered like before
        VkCommandBuffer cmd = be->cmd_buf->cmd;
        transfer_barrier_in(cmd);
        cmd_transition_image(cmd, src->vk_img.image, bar_aspect, src->vk_img.mip_levels, src->vk_img.array_layers,
                             src->vk_img.current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        vkCmdCopyImageToBuffer(cmd, src->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst->vk_buf.buffer, 1, &bic);
        const VkImageLayout back = tex_home_layout(src);
        cmd_transition_image(cmd, src->vk_img.image, bar_aspect, src->vk_img.mip_levels, src->vk_img.array_layers,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, back);
        src->vk_img.current_layout = back;
        transfer_barrier_out(cmd);
        static std::atomic<uint32_t> s_log{0};
        if (s_log.fetch_add(1, std::memory_order_relaxed) < 5) {
            CYP_LOGI(kTag, "Readback: copyFromTexture(%llux%llu fmt=%d mip=%u layer=%u) -> buffer+%llu",
                     static_cast<unsigned long long>(ssize.width), static_cast<unsigned long long>(ssize.height),
                     static_cast<int>(fmt), mip, layer, static_cast<unsigned long long>(doff));
        }
    };
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLTexture* s, uint64_t ssl, uint64_t slvl, MTLOrigin so, MTLSize ssz, CypMTLBuffer* d, uint64_t doff, uint64_t dbpr, uint64_t dbpi) {
            blit_tex_to_buf(be, s, ssl, slvl, so, ssz, d, doff, dbpr, dbpi);
        }));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toBuffer:destinationOffset:destinationBytesPerRow:destinationBytesPerImage:options:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLTexture* s, uint64_t ssl, uint64_t slvl, MTLOrigin so, MTLSize ssz, CypMTLBuffer* d, uint64_t doff, uint64_t dbpr, uint64_t dbpi, uint64_t) {
            blit_tex_to_buf(be, s, ssl, slvl, so, ssz, d, doff, dbpr, dbpi);
        }));
    // Texture -> texture copy, every Metal variant. Levels and slices are relative to each texture: a view starts at
    // view_base_mip / view_base_layer of its image (until 0.1.184 they addressed the parent image). ssz == {0,0,0}:
    // whole surfaces, `level_cnt` levels x `slice_cnt` slices, where Metal requires each source level to be the same
    // size as its destination level and the same pixel format (no scaling). Only the swapchain copy may scale (our
    // swapchain image can differ from the drawable the game describes); a format the copy cannot reinterpret goes
    // through vkCmdBlitImage. Until 0.1.184 a size mismatch made the whole copy one scaled blit of the first level,
    // leaving every other level of the destination unwritten.
    static auto blit_tex_to_tex = +[](
        ExtraMetalTypes::BlitEncoder* be, size_t kind,
        CypMTLTexture* src, uint64_t sslice, uint64_t slevel, MTLOrigin sorig, MTLSize ssz,
        CypMTLTexture* dst, uint64_t dslice, uint64_t dlevel, MTLOrigin dorig,
        uint64_t slice_cnt, uint64_t level_cnt) {
        static constexpr const char* kKindName[] = {"region", "surfaces", "whole"};
        g_stat_tex_copy[kind].fetch_add(1, std::memory_order_relaxed);
        if (src && dst && src->tbuf_vk != VK_NULL_HANDLE && dst->tbuf_vk != VK_NULL_HANDLE) {
            const uint64_t bpp = src->tbuf_bpp ? src->tbuf_bpp : 1;
            const uint64_t elems = ssz.width ? ssz.width : std::min(src->width, dst->width);
            tbuf_copy(be, "copyFromTexBuf->TexBuf", src->tbuf_vk, src->tbuf_vk_off + sorig.x * bpp,
                      src->tbuf_vk_off + src->tbuf_bytes, dst->tbuf_vk, dst->tbuf_vk_off + dorig.x * bpp,
                      dst->tbuf_vk_off + dst->tbuf_bytes, elems * bpp);
            return;
        }
        if (!be || !be->cmd_buf || be->cmd_buf->cmd == VK_NULL_HANDLE ||
            !src || src->vk_img.image == VK_NULL_HANDLE ||
            !dst || dst->vk_img.image == VK_NULL_HANDLE) {
            g_stat_tex_copy[kTcSkipped].fetch_add(1, std::memory_order_relaxed);
            static std::atomic<uint32_t> s_warn{0};
            if ((src || dst) && s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
                CYP_LOGW(kTag, "blit copyFromTexture (%s) skipped (src img=%d tbuf=%d, dst img=%d tbuf=%d)", kKindName[kind],
                         src && src->vk_img.image != VK_NULL_HANDLE ? 1 : 0, src && src->tbuf_vk ? 1 : 0,
                         dst && dst->vk_img.image != VK_NULL_HANDLE ? 1 : 0, dst && dst->tbuf_vk ? 1 : 0);
            }
            return;
        }
        auto& si = src->vk_img;
        auto& di = dst->vk_img;
        const bool s3d = si.depth > 1, d3d = di.depth > 1;
        const bool whole = ssz.width == 0 && ssz.height == 0 && ssz.depth == 0;
        const uint32_t smip = src->view_base_mip + static_cast<uint32_t>(slevel);
        const uint32_t dmip = dst->view_base_mip + static_cast<uint32_t>(dlevel);
        const uint32_t slayer = s3d ? 0u : src->view_base_layer + static_cast<uint32_t>(sslice);
        const uint32_t dlayer = d3d ? 0u : dst->view_base_layer + static_cast<uint32_t>(dslice);
        uint32_t lcnt = whole ? std::max<uint32_t>(1u, static_cast<uint32_t>(level_cnt)) : 1u;
        uint32_t scnt = (s3d || d3d) ? 1u : std::max<uint32_t>(1u, static_cast<uint32_t>(slice_cnt));
        const bool views = src->view_base_mip || src->view_base_layer || dst->view_base_mip || dst->view_base_layer;
        if (views) g_stat_tex_copy[kTcViews].fetch_add(1, std::memory_order_relaxed);

        // One line with everything about a copy (the first ones of each unusual kind, and every problem up to a cap).
        auto describe = [&](const char* what, bool warn) {
            char line[512];
            std::snprintf(line, sizeof(line),
                     "CopyTex %s (%s): src id=0x%llx fmt=%d %ux%ux%u mips=%u layers=%u view@%u/%u level %llu slice %llu "
                     "-> dst id=0x%llx fmt=%d %ux%ux%u mips=%u layers=%u view@%u/%u level %llu slice %llu | %u levels x %u "
                     "slices, size %llux%llux%llu",
                     what, kKindName[kind], static_cast<unsigned long long>(src->gpu_id), static_cast<int>(si.format),
                     si.width, si.height, si.depth, si.mip_levels, si.array_layers, src->view_base_mip, src->view_base_layer,
                     static_cast<unsigned long long>(slevel), static_cast<unsigned long long>(sslice),
                     static_cast<unsigned long long>(dst->gpu_id), static_cast<int>(di.format), di.width, di.height, di.depth,
                     di.mip_levels, di.array_layers, dst->view_base_mip, dst->view_base_layer,
                     static_cast<unsigned long long>(dlevel), static_cast<unsigned long long>(dslice), lcnt, scnt,
                     static_cast<unsigned long long>(ssz.width), static_cast<unsigned long long>(ssz.height),
                     static_cast<unsigned long long>(ssz.depth));
            if (warn) {
                CYP_LOGW(kTag, "%s", line);
            } else {
                CYP_LOGI(kTag, "%s", line);
            }
        };
        static std::atomic<uint32_t> s_problems{0}, s_notes{0};
        auto problem = [&](const char* what) {
            if (s_problems.fetch_add(1, std::memory_order_relaxed) < 40) describe(what, true);
        };
        if ((views || lcnt > 1) && s_notes.fetch_add(1, std::memory_order_relaxed) < 12) {
            describe(views ? "with a view" : "of several levels", false);
        }

        const uint32_t lfit = (smip < si.mip_levels && dmip < di.mip_levels)
                                  ? std::min(si.mip_levels - smip, di.mip_levels - dmip) : 0u;
        const uint32_t sfit = (s3d || d3d) ? 1u
                              : (slayer < si.array_layers && dlayer < di.array_layers)
                                  ? std::min(si.array_layers - slayer, di.array_layers - dlayer) : 0u;
        if (lfit < lcnt || sfit < scnt) {
            problem("outside the textures, clamped");
            lcnt = std::min(lcnt, lfit);
            scnt = std::min(scnt, sfit);
            if (!lcnt || !scnt) {
                g_stat_tex_copy[kTcSkipped].fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }

        uint32_t sbb = 4, sbd = 1, dbb = 4, dbd = 1;
        vk_format_block_info(si.format, sbb, sbd);
        vk_format_block_info(di.format, dbb, dbd);
        const bool s_depth = vk_format_is_depth(si.format), d_depth = vk_format_is_depth(di.format);
        // vkCmdCopyImage reinterprets size-compatible formats (Metal copies need the same format anyway).
        const bool copy_ok = si.format == di.format || (sbb == dbb && sbd == dbd && !s_depth && !d_depth);
        const bool blit_ok = !s_depth && !d_depth &&
                             (vk_format_features(si.format) & VK_FORMAT_FEATURE_BLIT_SRC_BIT) &&
                             (vk_format_features(di.format) & VK_FORMAT_FEATURE_BLIT_DST_BIT);
        const VkImageAspectFlags saspect = vk_attachment_aspect(si.format);
        const VkImageAspectFlags daspect = vk_attachment_aspect(di.format);

        uint64_t ctc = g_copy_tex_log_count.fetch_add(1, std::memory_order_relaxed) + 1;
        if (ctc <= 5 || dst->is_swapchain_image) {
            static std::atomic<uint64_t> swap_ct{0};
            if (!dst->is_swapchain_image || swap_ct.fetch_add(1, std::memory_order_relaxed) < 5) {
                CYP_LOGI(kTag, "CopyTex #%llu: src(%ux%u fmt=%d swap=%d) -> dst(%ux%u fmt=%d swap=%d)",
                         static_cast<unsigned long long>(ctc), si.width, si.height, static_cast<int>(si.format),
                         src->is_swapchain_image ? 1 : 0, di.width, di.height, static_cast<int>(di.format),
                         dst->is_swapchain_image ? 1 : 0);
            }
        }

        // Copies between levels of one image (two views of it, or a texture and its view) keep it in GENERAL.
        const bool same_image = si.image == di.image;
        const VkImageLayout src_xfer = same_image ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        const VkImageLayout dst_xfer = same_image ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        const VkImageLayout src_after = tex_home_layout(src);
        const VkImageLayout dst_after = same_image ? src_after : tex_home_layout(dst);
        if (dst->is_swapchain_image) {
            be->cmd_buf->swapchain_transitioned = true;
        }

        std::lock_guard cmd_lock(g_vk_cmd_mtx);
        VkCommandBuffer cmd = be->cmd_buf->cmd;
        g_stat_layout_site[kLaySiteTexCopy].fetch_add(same_image ? 2 : 4, std::memory_order_relaxed);
        flush_compute_writes_locked(be->cmd_buf);  // deferred buffer copies: ordered like before
        cmd_transition_image(cmd, si.image, saspect, si.mip_levels, si.array_layers, si.current_layout, src_xfer);
        if (!same_image) {
            cmd_transition_image(cmd, di.image, daspect, di.mip_levels, di.array_layers, di.current_layout, dst_xfer);
        }
        auto lvl = [](uint32_t v, uint32_t m) { return std::max(1u, v >> m); };
        for (uint32_t l = 0; l < lcnt; ++l) {
            const uint32_t sm = smip + l, dm = dmip + l;
            uint32_t sw, sh, sd, dw, dh, dd;
            if (whole) {
                sw = lvl(si.width, sm), sh = lvl(si.height, sm), sd = s3d ? lvl(si.depth, sm) : 1u;
                dw = lvl(di.width, dm), dh = lvl(di.height, dm), dd = d3d ? lvl(di.depth, dm) : 1u;
            } else {
                sw = dw = static_cast<uint32_t>(ssz.width);
                sh = dh = static_cast<uint32_t>(ssz.height);
                sd = dd = (s3d || d3d) ? std::max<uint32_t>(1u, static_cast<uint32_t>(ssz.depth)) : 1u;
            }
            const bool same_size = sw == dw && sh == dh && sd == dd;
            if (copy_ok && (same_size || !dst->is_swapchain_image)) {
                VkImageCopy ic{};
                ic.srcSubresource = {saspect, sm, slayer, scnt};
                ic.srcOffset = {static_cast<int32_t>(sorig.x), static_cast<int32_t>(sorig.y),
                                s3d ? static_cast<int32_t>(sorig.z) : 0};
                ic.dstSubresource = {daspect, dm, dlayer, scnt};
                ic.dstOffset = {static_cast<int32_t>(dorig.x), static_cast<int32_t>(dorig.y),
                                d3d ? static_cast<int32_t>(dorig.z) : 0};
                ic.extent = {std::min(sw, dw), std::min(sh, dh), std::min(sd, dd)};
                if (!same_size) {
                    // Invalid in Metal; copy the overlap, in whole blocks for compressed formats.
                    g_stat_tex_copy[kTcSizeMismatch].fetch_add(1, std::memory_order_relaxed);
                    problem("levels of different size, overlap copied");
                    if (sbd > 1 && (ic.extent.width % sbd || ic.extent.height % sbd)) {
                        ic.extent.width -= ic.extent.width % sbd;
                        ic.extent.height -= ic.extent.height % sbd;
                    }
                    if (!ic.extent.width || !ic.extent.height) continue;
                }
                vkCmdCopyImage(cmd, si.image, src_xfer, di.image, dst_xfer, 1, &ic);
                g_stat_tex_copy[kTcLevels].fetch_add(1, std::memory_order_relaxed);
            } else if (blit_ok) {
                VkImageBlit ib{};
                ib.srcSubresource = {saspect, sm, slayer, scnt};
                ib.srcOffsets[0] = {static_cast<int32_t>(sorig.x), static_cast<int32_t>(sorig.y),
                                    s3d ? static_cast<int32_t>(sorig.z) : 0};
                ib.srcOffsets[1] = {ib.srcOffsets[0].x + static_cast<int32_t>(sw),
                                    ib.srcOffsets[0].y + static_cast<int32_t>(sh),
                                    ib.srcOffsets[0].z + static_cast<int32_t>(sd)};
                ib.dstSubresource = {daspect, dm, dlayer, scnt};
                ib.dstOffsets[0] = {static_cast<int32_t>(dorig.x), static_cast<int32_t>(dorig.y),
                                    d3d ? static_cast<int32_t>(dorig.z) : 0};
                ib.dstOffsets[1] = {ib.dstOffsets[0].x + static_cast<int32_t>(dw),
                                    ib.dstOffsets[0].y + static_cast<int32_t>(dh),
                                    ib.dstOffsets[0].z + static_cast<int32_t>(dd)};
                vkCmdBlitImage(cmd, si.image, src_xfer, di.image, dst_xfer, 1, &ib, VK_FILTER_LINEAR);
                g_stat_tex_copy[kTcBlit].fetch_add(1, std::memory_order_relaxed);
                g_stat_tex_copy[kTcLevels].fetch_add(1, std::memory_order_relaxed);
                if (!dst->is_swapchain_image) problem("formats differ, converted by a blit");
            } else {
                g_stat_tex_copy[kTcSkipped].fetch_add(1, std::memory_order_relaxed);
                problem("formats can be neither copied nor blitted, level skipped");
            }
        }
        cmd_transition_image(cmd, si.image, saspect, si.mip_levels, si.array_layers, src_xfer, src_after);
        if (!same_image) {
            cmd_transition_image(cmd, di.image, daspect, di.mip_levels, di.array_layers, dst_xfer, dst_after);
        }
        si.current_layout = src_after;
        di.current_layout = dst_after;
    };
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "copyFromTexture:sourceSlice:sourceLevel:sourceOrigin:sourceSize:toTexture:destinationSlice:destinationLevel:destinationOrigin:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLTexture* src, uint64_t ssl, uint64_t slvl, MTLOrigin sorig, MTLSize ssz, CypMTLTexture* dst, uint64_t dsl, uint64_t dlvl, MTLOrigin dorig) {
            if (ssz.width == 0 || ssz.height == 0) return;  // empty region (and {0,0,0} means whole surfaces below)
            blit_tex_to_tex(be, kTcRegion, src, ssl, slvl, sorig, ssz, dst, dsl, dlvl, dorig, 1, 1);
        }));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "copyFromTexture:sourceSlice:sourceLevel:toTexture:destinationSlice:destinationLevel:sliceCount:levelCount:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLTexture* src, uint64_t ssl, uint64_t slvl, CypMTLTexture* dst, uint64_t dsl, uint64_t dlvl, uint64_t scnt, uint64_t lcnt) {
            if (scnt == 0 || lcnt == 0) return;
            blit_tex_to_tex(be, kTcSurfaces, src, ssl, slvl, {0, 0, 0}, {0, 0, 0}, dst, dsl, dlvl, {0, 0, 0}, scnt, lcnt);
        }));
    // Metal pairs the levels of equal size: the source level as large as the destination's first level, or the
    // destination level as large as the source's first one (a texture grown by one level gets the old levels at level 1
    // and up), then copies min(remaining levels) x min(slices). Until 0.1.184 this copied level 0 to level 0.
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "copyFromTexture:toTexture:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLTexture* src, CypMTLTexture* dst) {
            if (!src || !dst) return;
            if (src->tbuf_vk != VK_NULL_HANDLE || dst->tbuf_vk != VK_NULL_HANDLE || src->vk_img.image == VK_NULL_HANDLE ||
                dst->vk_img.image == VK_NULL_HANDLE) {
                blit_tex_to_tex(be, kTcWhole, src, 0, 0, {0, 0, 0}, {0, 0, 0}, dst, 0, 0, {0, 0, 0}, 1, 1);
                return;
            }
            auto dims = [](const CypMTLTexture* t, uint32_t l) {
                const auto& img = t->vk_img;
                const uint32_t m = t->view_base_mip + l;
                return std::array<uint32_t, 3>{std::max(1u, img.width >> m), std::max(1u, img.height >> m),
                                               img.depth > 1 ? std::max(1u, img.depth >> m) : 1u};
            };
            const uint32_t sn = tex_level_span(src), dn = tex_level_span(dst);
            uint32_t sl = 0, dl = 0;
            bool found = dims(src, 0) == dims(dst, 0);
            for (uint32_t m = 1; !found && m < sn; ++m) {
                if (dims(src, m) == dims(dst, 0)) sl = m, found = true;
            }
            for (uint32_t m = 1; !found && m < dn; ++m) {
                if (dims(dst, m) == dims(src, 0)) dl = m, found = true;
            }
            const uint32_t sc = std::min(tex_layer_span(src), tex_layer_span(dst));
            if (!found) {
                if (dst->is_swapchain_image) {  // presentation copy into a swapchain image of another size: scaled
                    blit_tex_to_tex(be, kTcWhole, src, 0, 0, {0, 0, 0}, {0, 0, 0}, dst, 0, 0, {0, 0, 0}, sc, 1);
                    return;
                }
                g_stat_tex_copy[kTcWhole].fetch_add(1, std::memory_order_relaxed);
                g_stat_tex_copy[kTcSkipped].fetch_add(1, std::memory_order_relaxed);
                static std::atomic<uint32_t> s_warn{0};
                if (s_warn.fetch_add(1, std::memory_order_relaxed) < 20) {
                    const auto s0 = dims(src, 0), d0 = dims(dst, 0);
                    CYP_LOGW(kTag, "copyFromTexture:toTexture: no level of equal size (src id=0x%llx %ux%ux%u %u levels, "
                             "dst id=0x%llx %ux%ux%u %u levels): nothing copied",
                             static_cast<unsigned long long>(src->gpu_id), s0[0], s0[1], s0[2], sn,
                             static_cast<unsigned long long>(dst->gpu_id), d0[0], d0[1], d0[2], dn);
                }
                return;
            }
            if (sl || dl) {
                g_stat_tex_copy[kTcShifted].fetch_add(1, std::memory_order_relaxed);
                static std::atomic<uint32_t> s_note{0};
                if (s_note.fetch_add(1, std::memory_order_relaxed) < 12) {
                    const auto s0 = dims(src, 0), d0 = dims(dst, 0);
                    CYP_LOGI(kTag, "copyFromTexture:toTexture: src id=0x%llx %ux%u (%u levels) level %u -> dst id=0x%llx "
                             "%ux%u (%u levels) level %u, %u levels x %u slices (fmt %d -> %d)",
                             static_cast<unsigned long long>(src->gpu_id), s0[0], s0[1], sn, sl,
                             static_cast<unsigned long long>(dst->gpu_id), d0[0], d0[1], dn, dl,
                             std::min(sn - sl, dn - dl), sc, static_cast<int>(src->vk_img.format),
                             static_cast<int>(dst->vk_img.format));
                }
            }
            blit_tex_to_tex(be, kTcWhole, src, 0, sl, {0, 0, 0}, {0, 0, 0}, dst, 0, dl, {0, 0, 0}, sc,
                            std::min(sn - sl, dn - dl));
        }));
    // Mip chain by successive linear blits (each level from the previous one), like Metal's box filter.
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "generateMipmapsForTexture:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL, CypMTLTexture* t) {
            if (!be || !be->cmd_buf || be->cmd_buf->cmd == VK_NULL_HANDLE || !t || t->vk_img.image == VK_NULL_HANDLE) return;
            const auto& img = t->vk_img;
            if (img.mip_levels <= 1) return;
            const VkFormatFeatureFlags ff = vk_format_features(img.format);
            const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
            if (vk_format_is_depth(img.format) || (ff & need) != need) {
                static std::atomic<uint32_t> s_warn{0};
                if (s_warn.fetch_add(1, std::memory_order_relaxed) < 5) {
                    CYP_LOGW(kTag, "generateMipmapsForTexture: VkFormat %d cannot be blitted, mips left as they are",
                             static_cast<int>(img.format));
                }
                return;
            }
            const VkFilter filter = (ff & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            const uint32_t layers = std::max(1u, img.array_layers);
            std::lock_guard cmd_lock(g_vk_cmd_mtx);
            g_stat_layout_site[kLaySiteMipmap].fetch_add(1, std::memory_order_relaxed);
            flush_compute_writes_locked(be->cmd_buf);  // deferred buffer copies: ordered like before
            VkCommandBuffer cmd = be->cmd_buf->cmd;
            transfer_barrier_in(cmd);
            cmd_transition_image(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT, img.mip_levels, layers, img.current_layout,
                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            auto mip_barrier = [&](uint32_t mip, uint32_t count, VkImageLayout from, VkImageLayout to, VkAccessFlags sa,
                                   VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
                VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
                b.oldLayout = from;
                b.newLayout = to;
                b.srcAccessMask = sa;
                b.dstAccessMask = da;
                b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                b.image = img.image;
                b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, mip, count, 0, layers};
                vkCmdPipelineBarrier(cmd, ss, ds, 0, 0, nullptr, 0, nullptr, 1, &b);
            };
            const bool is_3d = img.depth > 1;
            for (uint32_t i = 1; i < img.mip_levels; ++i) {
                mip_barrier(i - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT);
                VkImageBlit ib{};
                ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i - 1, 0, layers};
                ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, i, 0, layers};
                ib.srcOffsets[1] = {static_cast<int32_t>(std::max(1u, img.width >> (i - 1))),
                                    static_cast<int32_t>(std::max(1u, img.height >> (i - 1))),
                                    is_3d ? static_cast<int32_t>(std::max(1u, img.depth >> (i - 1))) : 1};
                ib.dstOffsets[1] = {static_cast<int32_t>(std::max(1u, img.width >> i)),
                                    static_cast<int32_t>(std::max(1u, img.height >> i)),
                                    is_3d ? static_cast<int32_t>(std::max(1u, img.depth >> i)) : 1};
                vkCmdBlitImage(cmd, img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, filter);
            }
            const VkImageLayout home = tex_home_layout(t);
            const VkPipelineStageFlags all = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            const VkAccessFlags rw = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            mip_barrier(0, img.mip_levels - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, home, VK_ACCESS_TRANSFER_READ_BIT, rw,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, all);
            mip_barrier(img.mip_levels - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, home, VK_ACCESS_TRANSFER_WRITE_BIT, rw,
                        VK_PIPELINE_STAGE_TRANSFER_BIT, all);
            t->vk_img.current_layout = home;
            static std::atomic<uint32_t> s_log{0};
            if (s_log.fetch_add(1, std::memory_order_relaxed) < 3) {
                CYP_LOGI(kTag, "generateMipmapsForTexture: %ux%u fmt=%d mips=%u layers=%u (%s)", img.width, img.height,
                         static_cast<int>(img.format), img.mip_levels, layers, filter == VK_FILTER_LINEAR ? "linear" : "nearest");
            }
        }));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "synchronizeResource:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "synchronizeTexture:slice:level:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder*, objc::SEL, void*, uint64_t, uint64_t) {}));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "optimizeContentsForGPUAccess:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "optimizeContentsForCPUAccess:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "pushDebugGroup:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "popDebugGroup",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder*, objc::SEL) {}));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "setLabel:",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder*, objc::SEL, void*) {}));
    objc::register_method(ExtraMetalTypes::cls_blit_enc(), "endEncoding",
        reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::BlitEncoder* be, objc::SEL) {
            // The encoder's last run of texture uploads ends here: the image is back in its home layout before any
            // other encoder of the command buffer can use it. (Deferred buffer copies stay deferred, as before.)
            if (!be || !be->cmd_buf) return;
            RecGuard rg(be->cmd_buf);
            upload_run_close_locked(be->cmd_buf);
        }));

    g_cls_render_enc = objc::register_class("CypMTLRenderCommandEncoder", nsobj, sizeof(CypMTLRenderCommandEncoder));
    objc::register_method(g_cls_render_enc, "setRenderPipelineState:", reinterpret_cast<objc::IMP>(&enc_set_pso));
    objc::register_method(g_cls_render_enc, "setViewport:", reinterpret_cast<objc::IMP>(&enc_set_viewport));
    objc::register_method(g_cls_render_enc, "setScissorRect:", reinterpret_cast<objc::IMP>(&enc_set_scissor));
    // Fixed-function state: recorded on the encoder and applied as Vulkan dynamic state before the next draw.
    objc::register_method(g_cls_render_enc, "setDepthStencilState:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* e, objc::SEL, ExtraMetalTypes::DepthStencilState* s) {
        if (!e) return;
        const DepthStencilValues nv = (s && s->isa == ExtraMetalTypes::cls_ds_state()) ? s->vals : DepthStencilValues{};
        if (!(e->raster.ds == nv)) {
            e->raster.ds = nv;
            e->raster.dirty = true;
        }
    }));
    objc::register_method(g_cls_render_enc, "setStencilReferenceValue:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* e, objc::SEL, uint32_t v) {
        if (!e) return;
        if (e->raster.stencil_ref_front != v || e->raster.stencil_ref_back != v) {
            e->raster.stencil_ref_front = e->raster.stencil_ref_back = v;
            e->raster.dirty = true;
        }
    }));
    objc::register_method(g_cls_render_enc, "setStencilFrontReferenceValue:backReferenceValue:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* e, objc::SEL, uint32_t f, uint32_t b) {
        if (!e) return;
        if (e->raster.stencil_ref_front != f || e->raster.stencil_ref_back != b) {
            e->raster.stencil_ref_front = f;
            e->raster.stencil_ref_back = b;
            e->raster.dirty = true;
        }
    }));
    objc::register_method(g_cls_render_enc, "setCullMode:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* e, objc::SEL, uint64_t v) {
        if (!e) return;
        const uint32_t cv = static_cast<uint32_t>(v);
        if (e->raster.cull != cv) {
            e->raster.cull = cv;
            e->raster.dirty = true;
        }
    }));
    objc::register_method(g_cls_render_enc, "setFrontFacingWinding:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* e, objc::SEL, uint64_t v) {
        if (!e) return;
        const uint32_t wv = static_cast<uint32_t>(v);
        if (e->raster.winding != wv) {
            e->raster.winding = wv;
            e->raster.dirty = true;
        }
    }));
    objc::register_method(g_cls_render_enc, "setTriangleFillMode:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder*, objc::SEL, uint64_t v) {
        static std::atomic<uint32_t> s_warn{0};
        if (v != 0 && s_warn.fetch_add(1, std::memory_order_relaxed) < 3) {
            CYP_LOGW(kTag, "setTriangleFillMode:%llu (lines) not implemented: triangles stay filled", static_cast<unsigned long long>(v));
        }
    }));
    objc::register_method(g_cls_render_enc, "setDepthClipMode:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* e, objc::SEL, uint64_t v) {
        if (!e) return;
        const uint32_t mode = (v != 0) ? 1u : 0u;
        if (e->raster.depth_clip_mode != mode) {
            e->raster.depth_clip_mode = mode;
            e->raster.dirty = true;
        }
        if (mode != 0 && !g_dyn_ds.depth_clamp_enable) {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 3) {
                CYP_LOGW(kTag, "setDepthClipMode:Clamp not supported dynamically by driver: geometry outside depth range is clipped");
            }
        }
    }));
    objc::register_method(g_cls_render_enc, "setDepthBias:slopeScale:clamp:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* e, objc::SEL, float bias, float slope, float clamp) {
        if (!e) return;
        if (e->raster.bias != bias || e->raster.bias_slope != slope || e->raster.bias_clamp != clamp) {
            e->raster.bias = bias;
            e->raster.bias_slope = slope;
            e->raster.bias_clamp = clamp;
            e->raster.dirty = true;
        }
    }));
    objc::register_method(g_cls_render_enc, "setBlendColorRed:green:blue:alpha:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* e, objc::SEL, float r, float g, float b, float a) {
        if (!e) return;
        if (e->raster.blend_color[0] != r || e->raster.blend_color[1] != g ||
            e->raster.blend_color[2] != b || e->raster.blend_color[3] != a) {
            e->raster.blend_color[0] = r;
            e->raster.blend_color[1] = g;
            e->raster.blend_color[2] = b;
            e->raster.blend_color[3] = a;
            e->raster.dirty = true;
        }
    }));
    objc::register_method(g_cls_render_enc, "useHeaps:count:stages:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder*, objc::SEL, const void*, uint64_t, uint64_t) {}));
    objc::register_method(g_cls_render_enc, "useResource:usage:stages:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder*, objc::SEL, void*, uint64_t, uint64_t) {}));
    objc::register_method(g_cls_render_enc, "setVertexBuffer:offset:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLBuffer* buf, uint64_t off, uint64_t idx) {
            enc_set_vertex_buffer(enc, buf, off, idx);
        }));
    objc::register_method(g_cls_render_enc, "setVertexBufferOffset:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t off, uint64_t idx) {
            if (!enc || idx >= 32 || !enc->vs_buf_base[idx]) return;
            const uint64_t bda = enc->vs_buf_base[idx] + off;
            if (enc->vs_args.buffers[idx] != bda) {
                enc->vs_args.buffers[idx] = bda;
                if (stage_args_slot_in_table(idx)) enc->vs_args_dirty = true;
            }
            enc->vb_off[idx] = enc->vb_base_off[idx] + off;
        }));
    objc::register_method(g_cls_render_enc, "setVertexBuffer:offset:attributeStride:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLBuffer* buf, uint64_t off, uint64_t stride, uint64_t idx) {
            enc_set_vertex_buffer(enc, buf, off, idx);
            enc_set_vertex_stride(enc, stride, idx);
        }));
    objc::register_method(g_cls_render_enc, "setVertexBufferOffset:attributeStride:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t off, uint64_t stride, uint64_t idx) {
            if (!enc || idx >= 32 || !enc->vs_buf_base[idx]) return;
            const uint64_t bda = enc->vs_buf_base[idx] + off;
            if (enc->vs_args.buffers[idx] != bda) {
                enc->vs_args.buffers[idx] = bda;
                if (stage_args_slot_in_table(idx)) enc->vs_args_dirty = true;
            }
            enc->vb_off[idx] = enc->vb_base_off[idx] + off;
            enc_set_vertex_stride(enc, stride, idx);
        }));
    objc::register_method(g_cls_render_enc, "setVertexBuffers:offsets:attributeStrides:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLBuffer* const* bufs, const uint64_t* offs, const uint64_t* strides, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 32; ++i) {
                enc_set_vertex_buffer(enc, bufs ? bufs[i] : nullptr, offs ? offs[i] : 0, r.location + i);
                if (strides) enc_set_vertex_stride(enc, strides[i], r.location + i);
            }
        }));
    objc::register_method(g_cls_render_enc, "setVertexBytes:length:attributeStride:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, const void* bytes, uint64_t len, uint64_t stride, uint64_t idx) {
            if (!enc || idx >= 32 || !bytes || len == 0) return;
            VkBuffer vb = VK_NULL_HANDLE;
            VkDeviceSize vo = 0;
            uint64_t bda = alloc_args_ring(bytes, static_cast<size_t>(len), &vb, &vo);
            enc->vs_buf_base[idx] = bda;
            enc->vs_args.buffers[idx] = bda;
            if (stage_args_slot_in_table(idx)) enc->vs_args_dirty = true;
            enc->vb_buf[idx] = vb;
            enc->vb_off[idx] = vo;
            enc->vb_base_off[idx] = vo;
            enc_set_vertex_stride(enc, stride, idx);
        }));
    objc::register_method(g_cls_render_enc, "setVertexBuffers:offsets:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLBuffer* const* bufs, const uint64_t* offs, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 32; ++i) {
                enc_set_vertex_buffer(enc, bufs ? bufs[i] : nullptr, offs ? offs[i] : 0, r.location + i);
            }
        }));
    objc::register_method(g_cls_render_enc, "setVertexBytes:length:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, const void* bytes, uint64_t len, uint64_t idx) {
            if (!enc || idx >= 32 || !bytes || len == 0) return;
            VkBuffer vb = VK_NULL_HANDLE;
            VkDeviceSize vo = 0;
            uint64_t bda = alloc_args_ring(bytes, static_cast<size_t>(len), &vb, &vo);
            enc->vs_buf_base[idx] = bda;
            enc->vs_args.buffers[idx] = bda;
            if (stage_args_slot_in_table(idx)) enc->vs_args_dirty = true;
            enc->vb_buf[idx] = vb;
            enc->vb_off[idx] = vo;
            enc->vb_base_off[idx] = vo;
            enc->vb_stride[idx] = 0;
        }));
    objc::register_method(g_cls_render_enc, "setVertexTexture:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLTexture* tex, uint64_t idx) {
            if (!enc || idx >= 64) return;
            const uint32_t slot = (tex && tex->gpu_id >= 0x10000001ULL) ? static_cast<uint32_t>(tex->gpu_id - 0x10000001ULL) : 0u;
            if (enc->vs_args.textures[idx] != slot) {
                enc->vs_args.textures[idx] = slot;
                enc->vs_args_dirty = true;
            }
        }));
    objc::register_method(g_cls_render_enc, "setVertexTextures:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLTexture* const* texs, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 64; ++i) {
                CypMTLTexture* t = texs ? texs[i] : nullptr;
                const uint32_t slot = (t && t->gpu_id >= 0x10000001ULL) ? static_cast<uint32_t>(t->gpu_id - 0x10000001ULL) : 0u;
                if (enc->vs_args.textures[r.location + i] != slot) {
                    enc->vs_args.textures[r.location + i] = slot;
                    enc->vs_args_dirty = true;
                }
            }
        }));
    objc::register_method(g_cls_render_enc, "setVertexSamplerState:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, ExtraMetalTypes::SamplerState* smp, uint64_t idx) {
            if (!enc || idx >= 16) return;
            const uint32_t slot = (smp && smp->gpu_id >= 0x20000001ULL) ? static_cast<uint32_t>(smp->gpu_id - 0x20000001ULL) : 0u;
            if (enc->vs_args.samplers[idx] != slot) {
                enc->vs_args.samplers[idx] = slot;
                enc->vs_args_dirty = true;
            }
        }));
    objc::register_method(g_cls_render_enc, "setVertexSamplerStates:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, ExtraMetalTypes::SamplerState* const* smps, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 16; ++i) {
                auto* s = smps ? smps[i] : nullptr;
                const uint32_t slot = (s && s->gpu_id >= 0x20000001ULL) ? static_cast<uint32_t>(s->gpu_id - 0x20000001ULL) : 0u;
                if (enc->vs_args.samplers[r.location + i] != slot) {
                    enc->vs_args.samplers[r.location + i] = slot;
                    enc->vs_args_dirty = true;
                }
            }
        }));
    objc::register_method(g_cls_render_enc, "setFragmentBuffer:offset:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLBuffer* buf, uint64_t off, uint64_t idx) {
            if (!enc || idx >= 32) return;
            uint64_t base = buf ? buf->vk_buf.device_address : 0;
            uint64_t bda = base ? (base + off) : 0;
            enc->fs_buf_base[idx] = base;
            if (enc->fs_args.buffers[idx] != bda) {
                enc->fs_args.buffers[idx] = bda;
                if (stage_args_slot_in_table(idx)) enc->fs_args_dirty = true;
            }
        }));
    objc::register_method(g_cls_render_enc, "setFragmentBufferOffset:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t off, uint64_t idx) {
            if (!enc || idx >= 32 || !enc->fs_buf_base[idx]) return;
            uint64_t bda = enc->fs_buf_base[idx] + off;
            if (enc->fs_args.buffers[idx] != bda) {
                enc->fs_args.buffers[idx] = bda;
                if (stage_args_slot_in_table(idx)) enc->fs_args_dirty = true;
            }
        }));
    objc::register_method(g_cls_render_enc, "setFragmentBuffers:offsets:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLBuffer* const* bufs, const uint64_t* offs, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 32; ++i) {
                uint64_t idx = r.location + i;
                CypMTLBuffer* b = bufs ? bufs[i] : nullptr;
                uint64_t off = offs ? offs[i] : 0;
                uint64_t base = b ? b->vk_buf.device_address : 0;
                uint64_t bda = base ? (base + off) : 0;
                enc->fs_buf_base[idx] = base;
                if (enc->fs_args.buffers[idx] != bda) {
                    enc->fs_args.buffers[idx] = bda;
                    if (stage_args_slot_in_table(idx)) enc->fs_args_dirty = true;
                }
            }
        }));
    objc::register_method(g_cls_render_enc, "setFragmentBytes:length:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, const void* bytes, uint64_t len, uint64_t idx) {
            if (!enc || idx >= 32 || !bytes || len == 0) return;
            uint64_t bda = alloc_args_ring(bytes, static_cast<size_t>(len));
            enc->fs_buf_base[idx] = bda;
            enc->fs_args.buffers[idx] = bda;
            if (stage_args_slot_in_table(idx)) enc->fs_args_dirty = true;
        }));
    objc::register_method(g_cls_render_enc, "setFragmentTexture:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLTexture* tex, uint64_t idx) {
            if (!enc || idx >= 64) return;
            if (idx < 4) enc->fs_tex_obj[idx] = tex;
            const uint32_t slot = (tex && tex->gpu_id >= 0x10000001ULL) ? static_cast<uint32_t>(tex->gpu_id - 0x10000001ULL) : 0u;
            if (enc->fs_args.textures[idx] != slot) {
                enc->fs_args.textures[idx] = slot;
                enc->fs_args_dirty = true;
            }
        }));
    objc::register_method(g_cls_render_enc, "setFragmentTextures:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLTexture* const* texs, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 64; ++i) {
                CypMTLTexture* t = texs ? texs[i] : nullptr;
                if (r.location + i < 4) enc->fs_tex_obj[r.location + i] = t;
                const uint32_t slot = (t && t->gpu_id >= 0x10000001ULL) ? static_cast<uint32_t>(t->gpu_id - 0x10000001ULL) : 0u;
                if (enc->fs_args.textures[r.location + i] != slot) {
                    enc->fs_args.textures[r.location + i] = slot;
                    enc->fs_args_dirty = true;
                }
            }
        }));
    objc::register_method(g_cls_render_enc, "setFragmentSamplerState:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, ExtraMetalTypes::SamplerState* smp, uint64_t idx) {
            if (!enc || idx >= 16) return;
            const uint32_t slot = (smp && smp->gpu_id >= 0x20000001ULL) ? static_cast<uint32_t>(smp->gpu_id - 0x20000001ULL) : 0u;
            if (enc->fs_args.samplers[idx] != slot) {
                enc->fs_args.samplers[idx] = slot;
                enc->fs_args_dirty = true;
            }
        }));
    objc::register_method(g_cls_render_enc, "setFragmentSamplerStates:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, ExtraMetalTypes::SamplerState* const* smps, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 16; ++i) {
                auto* s = smps ? smps[i] : nullptr;
                const uint32_t slot = (s && s->gpu_id >= 0x20000001ULL) ? static_cast<uint32_t>(s->gpu_id - 0x20000001ULL) : 0u;
                if (enc->fs_args.samplers[r.location + i] != slot) {
                    enc->fs_args.samplers[r.location + i] = slot;
                    enc->fs_args_dirty = true;
                }
            }
        }));
    objc::register_method(g_cls_render_enc, "drawPrimitives:vertexStart:vertexCount:", reinterpret_cast<objc::IMP>(&enc_draw_primitives));
    objc::register_method(g_cls_render_enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t prim, uint64_t vs, uint64_t vc, uint64_t ic) {
            enc_draw_primitives_impl(enc, prim, vs, vc, ic, 0);
        }));
    objc::register_method(g_cls_render_enc, "drawPrimitives:vertexStart:vertexCount:instanceCount:baseInstance:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t prim, uint64_t vs, uint64_t vc, uint64_t ic, uint64_t bi) {
            enc_draw_primitives_impl(enc, prim, vs, vc, ic, bi);
        }));
    objc::register_method(g_cls_render_enc, "drawPrimitives:indirectBuffer:indirectBufferOffset:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t prim, CypMTLBuffer* ibuf, uint64_t ioff) {
            if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE || !enc->in_render_pass ||
                !ibuf || ibuf->vk_buf.buffer == VK_NULL_HANDLE) return;
            VkPipeline pipe = enc->bound_pipeline ? enc->bound_pipeline : (enc->active_pso ? enc->active_pso->pipeline : VK_NULL_HANDLE);
            if (pipe == VK_NULL_HANDLE) return;
            bool ready = ensure_bindless_infra();
            PushConstantsData pc{};
            if (ready) {
                resolve_draw_push_constants(enc, pc);
            }
            probe_log_draw(enc, "drawIndirect");
            RecGuard rg(enc->rec);
            if (ready) {
                bind_graphics_push_and_desc_locked(enc->rec, pc);
            }
            if (!cmd_set_primitive_type(enc->rec, prim, enc->active_pso && !enc->active_pso->rasterization_enabled)) return;
            apply_raster_state_locked(enc);
            bind_vertex_buffers_locked(enc);
            vkCmdDrawIndirect(enc->rec->cmd, ibuf->vk_buf.buffer, ioff, 1, 16);
            ++enc->prof_draws;
        }));
    objc::register_method(g_cls_render_enc, "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t prim, uint64_t icnt, uint64_t itype, CypMTLBuffer* ibuf, uint64_t ioff) {
            enc_draw_indexed_impl(enc, prim, icnt, itype, ibuf, ioff, 1, 0, 0);
        }));
    objc::register_method(g_cls_render_enc, "drawIndexedPrimitives:indexCount:indexType:indexBuffer:indexBufferOffset:instanceCount:baseVertex:baseInstance:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t prim, uint64_t icnt, uint64_t itype, CypMTLBuffer* ibuf, uint64_t ioff, uint64_t inst, int64_t bv, uint64_t bi) {
            enc_draw_indexed_impl(enc, prim, icnt, itype, ibuf, ioff, inst, bv, bi);
        }));
    objc::register_method(g_cls_render_enc, "drawIndexedPrimitives:indexType:indexBuffer:indexBufferOffset:indirectBuffer:indirectBufferOffset:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, uint64_t prim, uint64_t itype, CypMTLBuffer* ibuf, uint64_t ioff, CypMTLBuffer* indbuf, uint64_t indoff) {
            if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE || !enc->in_render_pass ||
                !ibuf || ibuf->vk_buf.buffer == VK_NULL_HANDLE ||
                !indbuf || indbuf->vk_buf.buffer == VK_NULL_HANDLE) return;
            VkPipeline pipe = enc->bound_pipeline ? enc->bound_pipeline : (enc->active_pso ? enc->active_pso->pipeline : VK_NULL_HANDLE);
            if (pipe == VK_NULL_HANDLE) return;
            bool ready = ensure_bindless_infra();
            PushConstantsData pc{};
            if (ready) {
                resolve_draw_push_constants(enc, pc);
            }
            VkIndexType vk_it = (itype == 0) ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
            probe_log_draw(enc, "drawIndexedIndirect");
            RecGuard rg(enc->rec);
            if (ready) {
                bind_graphics_push_and_desc_locked(enc->rec, pc);
            }
            if (!cmd_set_primitive_type(enc->rec, prim, enc->active_pso && !enc->active_pso->rasterization_enabled)) return;
            apply_raster_state_locked(enc);
            bind_index_buffer_locked(enc, ibuf->vk_buf.buffer, ioff, vk_it);
            bind_vertex_buffers_locked(enc);
            vkCmdDrawIndexedIndirect(enc->rec->cmd, indbuf->vk_buf.buffer, indoff, 1, 20);
            ++enc->prof_draws;
        }));
    objc::register_method(g_cls_render_enc, "pushDebugGroup:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder*, objc::SEL, void*) {}));
    objc::register_method(g_cls_render_enc, "popDebugGroup", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder*, objc::SEL) {}));
    objc::register_method(g_cls_render_enc, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder*, objc::SEL, void*) {}));
    objc::register_method(g_cls_render_enc, "endEncoding", reinterpret_cast<objc::IMP>(&enc_end_encoding));

    g_cls_compute_enc = objc::register_class("CypMTLComputeCommandEncoder", nsobj, sizeof(CypMTLComputeCommandEncoder));
    objc::register_method(g_cls_compute_enc, "setComputePipelineState:", reinterpret_cast<objc::IMP>(&cenc_set_pso));
    objc::register_method(g_cls_compute_enc, "useHeaps:count:", reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder*, objc::SEL, const void*, uint64_t) {}));
    objc::register_method(g_cls_compute_enc, "useResource:usage:", reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder*, objc::SEL, void*, uint64_t) {}));
    objc::register_method(g_cls_compute_enc, "setBuffer:offset:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, CypMTLBuffer* buf, uint64_t off, uint64_t idx) {
            if (!enc || idx >= 32) return;
            uint64_t base = buf ? buf->vk_buf.device_address : 0;
            enc->cs_buf_base[idx] = base;
            cenc_set_buffer_slot(enc, idx, base ? (base + off) : 0);
        }));
    objc::register_method(g_cls_compute_enc, "setBufferOffset:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, uint64_t off, uint64_t idx) {
            if (!enc || idx >= 32 || !enc->cs_buf_base[idx]) return;
            cenc_set_buffer_slot(enc, idx, enc->cs_buf_base[idx] + off);
        }));
    objc::register_method(g_cls_compute_enc, "setBuffers:offsets:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, CypMTLBuffer* const* bufs, const uint64_t* offs, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 32; ++i) {
                uint64_t idx = r.location + i;
                CypMTLBuffer* b = bufs ? bufs[i] : nullptr;
                uint64_t off = offs ? offs[i] : 0;
                uint64_t base = b ? b->vk_buf.device_address : 0;
                enc->cs_buf_base[idx] = base;
                cenc_set_buffer_slot(enc, idx, base ? (base + off) : 0);
            }
        }));
    objc::register_method(g_cls_compute_enc, "setBytes:length:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, const void* bytes, uint64_t len, uint64_t idx) {
            if (!enc || idx >= 32 || !bytes || len == 0) return;
            uint64_t bda = alloc_args_ring(bytes, static_cast<size_t>(len));
            enc->cs_buf_base[idx] = bda;
            cenc_set_buffer_slot(enc, idx, bda);
        }));
    objc::register_method(g_cls_compute_enc, "setTexture:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, CypMTLTexture* tex, uint64_t idx) {
            if (!enc || idx >= 64) return;
            cenc_set_table_word(enc, enc->cs_args.textures[idx],
                                (tex && tex->gpu_id >= 0x10000001ULL) ? static_cast<uint32_t>(tex->gpu_id - 0x10000001ULL)
                                                                      : 0u);
        }));
    objc::register_method(g_cls_compute_enc, "setTextures:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, CypMTLTexture* const* texs, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 64; ++i) {
                CypMTLTexture* t = texs ? texs[i] : nullptr;
                cenc_set_table_word(enc, enc->cs_args.textures[r.location + i],
                                    (t && t->gpu_id >= 0x10000001ULL) ? static_cast<uint32_t>(t->gpu_id - 0x10000001ULL)
                                                                      : 0u);
            }
        }));
    objc::register_method(g_cls_compute_enc, "setSamplerState:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, ExtraMetalTypes::SamplerState* smp, uint64_t idx) {
            if (!enc || idx >= 16) return;
            cenc_set_table_word(enc, enc->cs_args.samplers[idx],
                                (smp && smp->gpu_id >= 0x20000001ULL) ? static_cast<uint32_t>(smp->gpu_id - 0x20000001ULL)
                                                                      : 0u);
        }));
    objc::register_method(g_cls_compute_enc, "setSamplerStates:withRange:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, ExtraMetalTypes::SamplerState* const* smps, NSRange r) {
            if (!enc) return;
            for (uint64_t i = 0; i < r.length && (r.location + i) < 16; ++i) {
                auto* s = smps ? smps[i] : nullptr;
                cenc_set_table_word(enc, enc->cs_args.samplers[r.location + i],
                                    (s && s->gpu_id >= 0x20000001ULL) ? static_cast<uint32_t>(s->gpu_id - 0x20000001ULL)
                                                                      : 0u);
            }
        }));
    objc::register_method(g_cls_compute_enc, "setThreadgroupMemoryLength:atIndex:", reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder*, objc::SEL, uint64_t, uint64_t) {}));
    objc::register_method(g_cls_compute_enc, "dispatchThreadgroups:threadsPerThreadgroup:", reinterpret_cast<objc::IMP>(&cenc_dispatch));
    objc::register_method(g_cls_compute_enc, "dispatchThreads:threadsPerThreadgroup:", reinterpret_cast<objc::IMP>(&cenc_dispatch_threads));
    objc::register_method(g_cls_compute_enc, "dispatchThreadgroupsWithIndirectBuffer:indirectBufferOffset:threadsPerThreadgroup:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, CypMTLBuffer* ibuf, uint64_t ioff, MTLSize tg) {
            if (!ibuf || ibuf->vk_buf.buffer == VK_NULL_HANDLE) return;
            static const uint32_t no_grid[3] = {0, 0, 0};
            PushConstantsData pc{};
            if (!cenc_prepare_dispatch(enc, tg, no_grid, pc, /*indirect=*/true)) return;
            cs_tg_stats::count_indirect(tg);
            RecGuard rg(enc->cmd_buf);
            vkCmdDispatchIndirect(enc->cmd_buf->cmd, ibuf->vk_buf.buffer, ioff);
            enc->cmd_buf->compute_finish_pending = true;
            if (g_bc_forensic) flush_compute_writes_locked(enc->cmd_buf);
            if (bc_wanted(enc->cmd_buf)) {
                breadcrumb(enc->cmd_buf, enc->cmd_buf->cmd,
                           "dispatchIndirect " + trace_fn_tag(enc->active_pso->fn) + " tg=" + std::to_string(tg.width) + "x" +
                               std::to_string(tg.height) + "x" + std::to_string(tg.depth),
                           ibuf->vk_buf.device_address + ioff);
            }
        }));
    objc::register_method(g_cls_compute_enc, "pushDebugGroup:", reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder*, objc::SEL, void*) {}));
    objc::register_method(g_cls_compute_enc, "popDebugGroup", reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder*, objc::SEL) {}));
    objc::register_method(g_cls_compute_enc, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder*, objc::SEL, void*) {}));
    objc::register_method(g_cls_compute_enc, "endEncoding", reinterpret_cast<objc::IMP>(&cenc_end_encoding));

    // Ray tracing (docs/raytracing.md): acceleration structures, linked functions, function tables. Last, because it
    // adds methods to the device, heap, library, command buffer, compute pipeline and compute encoder classes. The
    // classes exist on every device; they create nothing unless the Vulkan device has ray queries, and the game does
    // not ask while supportsRaytracing says NO.
    rt::register_classes(nsobj, ExtraMetalTypes::cls_heap());

    g_cls_layer = objc::lookup_class("CAMetalLayer");
    if (!g_cls_layer) {
        g_cls_layer = objc::register_class("CAMetalLayer", nsobj, sizeof(CypCAMetalLayer));
    } else {
        g_cls_layer->instance_size = std::max(g_cls_layer->instance_size, sizeof(CypCAMetalLayer));
    }
    objc::register_class_method(g_cls_layer, "layer", reinterpret_cast<objc::IMP>(+[](objc::ObjcClass* c, objc::SEL) -> void* {
        auto* l = static_cast<CypCAMetalLayer*>(objc::alloc_object(c, sizeof(CypCAMetalLayer)));
        l->pixel_format = 80;
        // macOS: drawableSize starts as the view's backing size, i.e. the (fullscreen) screen the game sees.
        const auto dc = frameworks::get_display_config();
        l->width = static_cast<uint32_t>(dc.width * dc.scale_factor);
        l->height = static_cast<uint32_t>(dc.height * dc.scale_factor);
        l->framebuffer_only = true;
        return l;
    }));
    objc::register_method(g_cls_layer, "setDevice:", reinterpret_cast<objc::IMP>(&layer_set_device));
    objc::register_method(g_cls_layer, "device", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer* l, objc::SEL) -> void* { return (l && l->device) ? l->device : g_default_device; }));
    objc::register_method(g_cls_layer, "setPixelFormat:", reinterpret_cast<objc::IMP>(&layer_set_fmt));
    objc::register_method(g_cls_layer, "pixelFormat", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer* l, objc::SEL) -> uint64_t { return l ? l->pixel_format : 80; }));
    objc::register_method(g_cls_layer, "setDrawableSize:", reinterpret_cast<objc::IMP>(&layer_set_size));
    objc::register_method(g_cls_layer, "nextDrawable", reinterpret_cast<objc::IMP>(&layer_next_drawable));
    objc::register_method(g_cls_layer, "setOpaque:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, bool) {}));
    objc::register_method(g_cls_layer, "isOpaque", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL) -> bool { return true; }));
    objc::register_method(g_cls_layer, "setFramebufferOnly:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer* l, objc::SEL, bool v) { if (l) l->framebuffer_only = v; }));
    objc::register_method(g_cls_layer, "framebufferOnly", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer* l, objc::SEL) -> bool { return l ? l->framebuffer_only : true; }));
    objc::register_method(g_cls_layer, "setMagnificationFilter:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, void*) {}));
    objc::register_method(g_cls_layer, "setMinificationFilter:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, void*) {}));
    objc::register_method(g_cls_layer, "setContentsGravity:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, void*) {}));
    objc::register_method(g_cls_layer, "setBackgroundColor:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, void*) {}));
    objc::register_method(g_cls_layer, "setMaximumDrawableCount:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, uint64_t) {}));
    objc::register_method(g_cls_layer, "maximumDrawableCount", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL) -> uint64_t { return 3; }));
    objc::register_method(g_cls_layer, "setDisplaySyncEnabled:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, bool) {}));
    objc::register_method(g_cls_layer, "displaySyncEnabled", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL) -> bool { return true; }));
    objc::register_method(g_cls_layer, "setColorspace:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, void*) {}));
    objc::register_method(g_cls_layer, "setWantsExtendedDynamicRangeContent:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, bool) {}));
    objc::register_method(g_cls_layer, "setEDRMetadata:", reinterpret_cast<objc::IMP>(+[](CypCAMetalLayer*, objc::SEL, void*) {}));

    g_cls_drawable = objc::register_class("CypCAMetalDrawable", nsobj, sizeof(CypCAMetalDrawable));
    objc::register_method(g_cls_drawable, "texture", reinterpret_cast<objc::IMP>(&drawable_texture));
    objc::register_method(g_cls_drawable, "layer", reinterpret_cast<objc::IMP>(+[](CypCAMetalDrawable* d, objc::SEL) -> void* { return d ? d->layer : nullptr; }));
    objc::register_method(g_cls_drawable, "drawableID", reinterpret_cast<objc::IMP>(+[](CypCAMetalDrawable* d, objc::SEL) -> uint64_t { return d ? d->drawable_id : 0; }));
    objc::register_method(g_cls_drawable, "presentedTime", reinterpret_cast<objc::IMP>(+[](CypCAMetalDrawable* d, objc::SEL) -> double { return d ? d->presented_time : 0.0; }));
    objc::register_method(g_cls_drawable, "present", reinterpret_cast<objc::IMP>(+[](CypCAMetalDrawable*, objc::SEL) {}));
    objc::register_method(g_cls_drawable, "presentAtTime:", reinterpret_cast<objc::IMP>(+[](CypCAMetalDrawable*, objc::SEL, double) {}));
    objc::register_method(g_cls_drawable, "presentAfterMinimumDuration:", reinterpret_cast<objc::IMP>(+[](CypCAMetalDrawable*, objc::SEL, double) {}));
    objc::register_method(g_cls_drawable, "addPresentedHandler:", reinterpret_cast<objc::IMP>(&drawable_add_presented_handler));

    // Register Metal C entrypoints and descriptor classes in SymbolResolver
    auto reg_mtl = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("Metal", name, reinterpret_cast<void*>(ptr));
    };
    reg_mtl("_MTLCreateSystemDefaultDevice", +[]() -> void* {
        CYP_LOGI(kTag, "MTLCreateSystemDefaultDevice() called");
        return mtl_create_system_default_device();
    });
    reg_mtl("_MTLCopyAllDevices", &mtl_copy_all_devices);
    reg_mtl("_MTLCopyAllDevicesWithObserver", &mtl_copy_all_devices_obs);
    reg_mtl("_MTLRemoveDeviceObserver", +[](void*) {});
    reg_mtl("_OBJC_CLASS_$_MTLTextureDescriptor", g_cls_tex_desc);
    reg_mtl("_OBJC_CLASS_$_MTLHeapDescriptor", ExtraMetalTypes::cls_heap_desc());
    reg_mtl("_OBJC_CLASS_$_MTLSamplerDescriptor", ExtraMetalTypes::cls_sampler_desc());
    reg_mtl("_OBJC_CLASS_$_MTLRenderPassDescriptor", g_cls_rp_desc);
    reg_mtl("_OBJC_CLASS_$_MTLRenderPipelineDescriptor", g_cls_pso_desc);
    reg_mtl("_OBJC_CLASS_$_MTLVertexDescriptor", g_cls_vtx_desc);
    reg_mtl("_OBJC_CLASS_$_MTLVertexAttributeDescriptor", g_cls_vtx_attr);
    reg_mtl("_OBJC_CLASS_$_MTLVertexBufferLayoutDescriptor", g_cls_vtx_layout);
    reg_mtl("_OBJC_CLASS_$_MTLComputePipelineDescriptor", ExtraMetalTypes::cls_compute_desc());
    reg_mtl("_OBJC_CLASS_$_MTLDepthStencilDescriptor", ExtraMetalTypes::cls_ds_desc());
    reg_mtl("_OBJC_CLASS_$_MTLStencilDescriptor", ExtraMetalTypes::cls_stencil_desc());

    // Autorelease is honoured for the Metal classes: their host code holds what it stores (functions, drawables,
    // events, encoders) and releases resources through the deferred queue, so an autoreleased instance can die
    // when its pool is popped, like an explicitly released one already does. Classes of the other shims keep the
    // old "autorelease does nothing" behaviour until their containers retain what they store (the "ObjC objects"
    // log line counts what that leaves behind). Marker file cyport_no_autorelease turns it off everywhere.
    const size_t managed = objc::set_pool_managed_by_prefix({"CypMTL", "MTL", "CypCAMetalDrawable"});
    CYP_LOGI(kTag, "Autorelease pools: %s; %zu Metal classes are pool-managed",
             objc::autorelease_enabled() ? "on" : "OFF (cyport_no_autorelease)", managed);
}

}  // namespace cyport::gfx::metal
