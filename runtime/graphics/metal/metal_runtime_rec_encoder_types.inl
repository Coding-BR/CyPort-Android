// metal_runtime.cpp, part: Render and compute encoder objects, class pointers.
// EncoderRasterState, CypMTLRenderCommandEncoder, CypMTLComputeCommandEncoder, frame_probe declarations,
// the g_cls_* class pointers and the default device.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

// Fixed-function state of a render encoder that Vulkan pipelines take as dynamic state (Metal defaults).
struct EncoderRasterState {
    DepthStencilValues ds{};
    uint32_t stencil_ref_front = 0, stencil_ref_back = 0;
    uint32_t cull = 0;     // MTLCullModeNone
    uint32_t winding = 0;  // MTLWindingClockwise
    uint32_t depth_clip_mode = 0;  // MTLDepthClipModeClip (0 = Clip, 1 = Clamp)
    float bias = 0.0f, bias_slope = 0.0f, bias_clamp = 0.0f;
    float blend_color[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    bool dirty = true;     // a setter changed something: apply_raster_state_locked looks at the state before the next draw
};
// The Vulkan dynamic raster state a render encoder last sent to its recording target (R4, docs/runtime-audit.md): what
// apply_raster_state_locked compares against so that it sends only the values that differ. Valid only while the encoder
// is the target's raster owner; every event that disturbs the target's dynamic state clears the owner (see there).
struct DynRasterValues {
    uint8_t depth_test = 0, depth_write = 0, depth_cmp = 0, stencil_test = 0;
    uint8_t cull = 0, front_face = 0, bias_enable = 0, clamp = 0;
    uint32_t st_op[2][4]{};  // per face: fail, pass, depth fail, compare op
    uint32_t st_cmp_mask[2]{}, st_write_mask[2]{}, st_ref[2]{};
    float bias[3]{};  // constant, clamp, slope
    float blend[4]{};
};

// EXP kExpQcomUboCbuffers: the VkBuffer behind a [[buffer(0..7)]] slot (its start address and size), for the push
// descriptor of a shader that reads that slot as a UBO. buf null = unknown (the null buffer is bound, logged).
struct UboSlot {
    VkBuffer buf = VK_NULL_HANDLE;
    uint64_t start = 0;
    uint64_t size = 0;
};
// What a render encoder last pushed to set kUboSet of its recording target (push_ubo_descriptors_locked): a draw whose
// pipeline reads the same buffers at the same offsets pushes nothing. Valid only while the encoder stays the target's
// raster owner (every event that disturbs the target's graphics bindings clears the owner, see apply_raster_state_locked)
// and the target's command buffer is the one it was pushed into.
struct UboPushCache {
    bool valid = false;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    uint32_t mask = 0;
    VkBuffer buf[2 * kPcInlineBufs]{};
    VkDeviceSize off[2 * kPcInlineBufs]{};
    VkDeviceSize range[2 * kPcInlineBufs]{};
};
// Push statistics (Process memory line) and the warning budget of push_ubo_descriptors_locked.
std::atomic<uint32_t> g_ubo_unknown_warn{0};
std::atomic<uint64_t> g_stat_ubo_unknown{0};  // pushes and bindings: kHotUboPushes / kHotUboBindings
// Draws whose pipeline has a vertex descriptor (fixed-function vertex input) against those without one, whose vertex
// shader reads its vertices itself (through buffer addresses, or none: full-screen passes); vertices of each. Like the
// constant buffers that went to UBOs, address loads may be slow on Qualcomm's driver ("Vertex sources" log line).
std::atomic<uint64_t> g_stat_draws_vin{0}, g_stat_draws_pulled{0}, g_stat_verts_vin{0}, g_stat_verts_pulled{0};
inline void ubo_slot_set_buffer(UboSlot* slots, uint64_t idx, const CypMTLBuffer* b) {
    if (idx >= kPcInlineBufs) return;
    slots[idx] = b ? UboSlot{b->vk_buf.buffer, b->vk_buf.device_address, b->vk_buf.size} : UboSlot{};
}
// A setBytes copy in the arguments ring: `vb` is the ring, `vo` the copy's offset in it, `bda` its address.
inline void ubo_slot_set_ring(UboSlot* slots, uint64_t idx, VkBuffer vb, uint64_t bda, uint64_t vo,
                              uint64_t ring_bytes) {
    if (idx >= kPcInlineBufs) return;
    slots[idx] = (vb != VK_NULL_HANDLE && bda) ? UboSlot{vb, bda - vo, ring_bytes} : UboSlot{};
}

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
    bool is_velocity_pass = false;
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
    UboSlot vs_ubo[kPcInlineBufs]{};  // EXP kExpQcomUboCbuffers (UboSlot)
    UboSlot fs_ubo[kPcInlineBufs]{};
    UboPushCache ubo_pushed{};  // calloc'ed: invalid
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
    // Per-draw breadcrumbs (forensic mode with VK_AMD_buffer_marker, draw_breadcrumb_locked): this encoder's draws in
    // recording order. A sub-encoder's list joins its root's when the parallel encoder ends; the root's (or a plain
    // encoder's) goes to its render-pass breadcrumb at endEncoding. Null until the first marked draw.
    std::vector<uint32_t>* bc_draws = nullptr;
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
    // Phase 2 item 4 (docs/runtime-audit.md). Zero (calloc) = nothing pending / nothing known.
    // R10: g_pass_trace has an entry for this encoder (written by cb_render_encoder_impl or enc_set_pso; a sub-encoder
    // sets it on its root): only then does endEncoding take g_trace_mtx to collect it.
    std::atomic<bool> pass_traced{false};
    // R5: pipeline / viewport / scissor changed since this encoder last recorded them into rec->cmd; the next draw sends
    // them under its own recording lock (apply_raster_state_locked). Owned by the thread encoding with this encoder.
    bool pipe_pending = false, vp_pending = false, sc_pending = false;
    // R4: the dynamic raster state this encoder last sent to rec->cmd (dyn_valid false = unknown: send everything).
    bool dyn_valid = false;
    DynRasterValues dyn_sent{};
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
    UboSlot cs_ubo[kPcInlineBufs]{};  // EXP kExpQcomUboCbuffers (UboSlot)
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
