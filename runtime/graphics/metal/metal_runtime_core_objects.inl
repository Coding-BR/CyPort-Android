// metal_runtime.cpp, part: Metal ABI structs and the runtime's Metal objects.
// MTLClearColor / MTLViewport / MTLRegion ..., the CypMTL* object layouts (device, buffer, texture, function,
// library, render pass and pipeline descriptors, pipeline states, layer, drawable, command buffer), StageArgs.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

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
    // Color images of a format with an sRGB twin (both members of the pair) are created MUTABLE_FORMAT, listing the two
    // formats, so Metal's sRGB <-> UNORM texture views work; an sRGB image that is shader-writable also gets
    // EXTENDED_USAGE, and storage access then goes through the UNORM view.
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
    // The MTLBuffer whose memory the texture buffer uses (Metal's texture.buffer, a strong reference): the one
    // -[MTLBuffer newTextureWithDescriptor:offset:bytesPerRow:] was called on, or the one newTexture created for it.
    CypMTLBuffer* tbuf_backing = nullptr;
    // Resource lifetime (see "Resource lifetime"): kTexOwn* bits. 0 = nothing is released when the
    // game drops the texture (swapchain images, creation paths not audited yet).
    uint8_t own_mask = 0;
};
constexpr uint8_t kTexOwnImageRef = 1;     // holds a reference on vk_img.image (g_image_owners)
constexpr uint8_t kTexOwnSlot = 2;         // gpu_id's bindless slot returns to the free list on release
constexpr uint8_t kTexOwnTbufBacking = 4;  // holds a reference on tbuf_backing, dropped on release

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
    // The driver's VkShaderModule keeps its own copy of the SPIR-V (Mesa: vk_shader_module::data), so a module per
    // live function is a second copy of every shader (~35 KiB each, ~90 MiB with 2600 functions). spv_cache_exact:
    // the SPIR-V disk cache entry holds exactly the words the module was made from. module_on_disk: the module was
    // destroyed for that reason (drop_fn_sources); pipelines are compiled from a module made for that one compile
    // (fn_module_for_compile). Both are set before the function is published and never change afterwards.
    bool spv_cache_exact = false;
    bool module_on_disk = false;
    // VK_EXT_shader_module_identifier of the destroyed module (module_on_disk), taken before it was destroyed:
    // compiles first name the stage by it with FAIL_ON_PIPELINE_COMPILE_REQUIRED, so a pipeline-cache hit reads no
    // SPIR-V (fn_stage_for_compile). module_id_size 0 = none. Set before publication, never changed.
    uint8_t module_id_size = 0;
    // EXP kExpQcomUboCbuffers: kUboSet bindings the module declares (scan_spirv_vertex_inputs); 0 = none.
    uint32_t ubo_mask = 0;
    uint8_t module_id[VK_MAX_SHADER_MODULE_IDENTIFIER_SIZE_EXT] = {};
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
    // Fragment shaders: Input Locations of the [[stage_in]] varyings (vec4 / flat uvec4, air_lower_interface.cpp) and
    // their interpolation decorations. Used by the G-buffer null-FS experiment (build_null_fs_spirv).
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

struct PsoCompileJob;  // metal_runtime_pso_compile_pool.inl
struct CypMTLRenderPipelineState : objc::ObjcObject {
    VkRenderPass render_pass = VK_NULL_HANDLE;
    VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
    // Read through render_pso_main_pipeline() (pso_compile_pool.inl): with the compile pool it is written by a pool
    // thread after newRenderPipelineState returned, and `compile_job` is non-null until then.
    VkPipeline pipeline = VK_NULL_HANDLE;
    std::atomic<PsoCompileJob*> compile_job{nullptr};
    // Pipeline-library path (metal_runtime_pso_gpl.inl): `pipeline` is the linked one and `optimized` the full compile
    // that a background thread publishes when it is done (render_pso_main_pipeline prefers it). Both retired by the dtor.
    std::atomic<VkPipeline> optimized{VK_NULL_HANDLE};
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
    // R10 (docs/runtime-audit.md, 2026-11-30): the first kVariantSlots non-default threadgroup sizes compute_variant
    // returned, so that a dispatch finds its pipeline without g_cs_variant_mtx. Write-once: a slot is claimed by a CAS
    // of `key` from 0 to kVariantClaiming, `pipe` is written, then `key` is published (release). Only values that are in
    // g_cs_variants are cached, and compute_pso_dtor retires those, so the slots need no cleanup (a later PSO at this
    // address starts zeroed). Unused with legacy_record_paths.
    static constexpr uint32_t kVariantSlots = 4;
    static constexpr uint64_t kVariantClaiming = ~0ULL;
    struct VariantSlot {
        std::atomic<uint64_t> key{0};  // x | y << 21 | z << 42 (all >= 1), 0 = free
        VkPipeline pipe = VK_NULL_HANDLE;
    } variant_slots[kVariantSlots];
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
    // started on it. submit_ns is taken when commit got its submission number (g_submit_mtx), before the init batch,
    // the queue lock and the driver; for a commit in recording mode (2026-11-30) after its vkEndCommandBuffer, so the
    // "recording lock" share of a GPU gap then includes the end of recording and the wait for g_submit_mtx.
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

    // --- Phase 2 item 4 (docs/runtime-audit.md R3, R10; 2026-11-30). Zero (calloc) = empty. ---
    // Args ring block of this recording target (alloc_args_ring): bytes [args_off, args_end) of the chunk mapped at
    // args_host (device address args_bda, buffer args_buf) are free. Filled without a lock by the one thread that records
    // into the target (as Metal requires of an encoder); a new block is taken under g_bindless_mtx. args_next: size of the
    // next block (16 KiB, doubling up to 256 KiB, so a command buffer with a few draws does not hold a large block).
    uint8_t* args_host = nullptr;
    uint64_t args_bda = 0;
    VkBuffer args_buf = VK_NULL_HANDLE;
    VkDeviceSize args_off = 0, args_end = 0;
    VkDeviceSize args_next = 0;
    // Args ring chunks (by buffer handle: a chunk is freed only with no reference left, so a handle cannot be reused
    // while listed here) that recording targets of this command buffer took blocks from (the command buffer itself and
    // its parallel sub-encoders): one reference each (ArgsChunk::open), dropped once this command buffer has its
    // submission number or dies uncommitted (args_release_refs). Guarded by g_bindless_mtx.
    static constexpr uint32_t kArgsRefs = 8;
    VkBuffer args_refs[kArgsRefs]{};
    uint32_t args_ref_n = 0;
    // GPU fault trace (trace_cb): the shaders bound, appended here instead of in a map under g_trace_mtx. trace_busy
    // serialises the parallel sub-encoders of this command buffer, which append from their own threads. Taken (and
    // freed) by trace_submit, or by cmd_buffer_dtor for a command buffer never committed.
    std::string* trace = nullptr;
    std::atomic<bool> trace_busy{false};
    // Objects kept alive until completion (adopt_cb_transient): the first kKeepInline without a lock (a slot is claimed
    // with keep_n.fetch_add), any further ones in g_cbsync[cb].keep. Released by the completion thread, or by
    // cmd_buffer_dtor for a command buffer never committed.
    static constexpr uint32_t kKeepInline = 24;
    std::atomic<uint32_t> keep_n{0};
    objc::ObjcObject* keep_inline[kKeepInline]{};
};

// Layout shared with air_lower.hpp (kStageArgsGridOffset == offsetof(grid_size)).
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
inline bool stage_args_slot_in_table(uint64_t idx) { return idx >= kPcInlineBufs; }  // uploads: kHotStageArgsUploads
