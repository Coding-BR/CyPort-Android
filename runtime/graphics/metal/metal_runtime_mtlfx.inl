// Part of metal_runtime.cpp: MetalFX temporal / spatial scaler.
// Included there, inside namespace cyport::gfx::metal and its anonymous namespace, at the place the code
// used to stand: it is not a translation unit of its own and relies on everything defined above the include.

// --- MetalFX (MTLFXTemporalScaler / MTLFXSpatialScaler) -----------------------------------------------------------
// The game renders the world at a reduced resolution and upscales it with MetalFX ("ApplyMetalFXUpscaling"): the
// scaler's output texture is the only writer of the full-resolution scene color that motion blur, exposure, bloom
// and tonemapping read. Implemented as a two-pass Vulkan compute pipeline:
//   Pass 1 (shaders/mtlfx_upscale.comp): dynamic-resolution-clamped Blackman-Harris jittered reconstruction,
//          3x3 closest-depth velocity dilation (depthTexture + motionTexture), 5-tap Jimenez Catmull-Rom history,
//          Karis-tonemapped YCoCg variance ray-clipping, and reactiveMaskTexture modulation -> clean RGBA16F history.
//   Pass 2 (shaders/mtlfx_rcas.comp): HDR-safe AMD RCAS contrast-adaptive sharpening with denoise -> outputTexture.
struct CypMTLFXScalerDescriptor : objc::ObjcObject {
    uint64_t color_fmt = 0, depth_fmt = 0, motion_fmt = 0, output_fmt = 0, reactive_fmt = 0;
    uint64_t in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    bool auto_exposure = false, content_props = false, reactive_enabled = false, sync_init = false;
    float min_scale = 1.0f, max_scale = 1.0f;
    uint64_t color_processing_mode = 0;
};

struct CypMTLFXScaler : objc::ObjcObject {
    CypMTLFXScalerDescriptor desc{};
    bool temporal = true;
    CypMTLTexture* color = nullptr;
    CypMTLTexture* depth = nullptr;
    CypMTLTexture* motion = nullptr;
    CypMTLTexture* output = nullptr;
    CypMTLTexture* exposure = nullptr;
    CypMTLTexture* reactive = nullptr;
    void* fence = nullptr;
    float pre_exposure = 1.0f;
    float jitter_x = 0.0f, jitter_y = 0.0f;
    float mv_scale_x = 1.0f, mv_scale_y = 1.0f;
    bool reset = false;
    bool depth_reversed = false;
    uint64_t content_w = 0, content_h = 0;
    // Ping-pong history (RGBA16F, output size): hist[hist_cur] holds the last clean (unsharpened) result.
    vk::VkAllocatedImage hist[2]{};
    VkImageView hist_view[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint32_t hist_w = 0, hist_h = 0;
    uint32_t hist_cur = 0;
    bool hist_valid = false;
    uint64_t encodes = 0;
};

objc::ObjcClass* g_cls_fx_temporal_desc = nullptr;
objc::ObjcClass* g_cls_fx_spatial_desc = nullptr;
objc::ObjcClass* g_cls_fx_temporal = nullptr;
objc::ObjcClass* g_cls_fx_spatial = nullptr;

namespace mtlfx {

constexpr uint32_t kUpscaleSpv[] = {
#include "shaders/mtlfx_upscale.spv.inc"
};

constexpr uint32_t kRcasSpv[] = {
#include "shaders/mtlfx_rcas.spv.inc"
};

struct UpscalePush {
    float content[2], color[2], motion[2], depth[2], reactive[2], out[2], jitter[2], mscale[2];
    float history_weight, use_motion, depth_mode, use_reactive;
};
static_assert(sizeof(UpscalePush) == 80, "push constant block must match mtlfx_upscale.comp");

struct RcasPush {
    int32_t out[2];
    float sharp;
    float pad;
};
static_assert(sizeof(RcasPush) == 16, "push constant block must match mtlfx_rcas.comp");

constexpr uint32_t kSetRing = 64;     // descriptor sets reused round-robin with UPDATE_AFTER_BIND
constexpr float kHistoryWeight = 0.90f;
constexpr float kRcasSharp = 0.80f;   // exp2(-0.32 stops): crisp detail recovery without HDR edge ringing

std::mutex g_mtx;
VkDevice g_pipe_dev = VK_NULL_HANDLE;
bool g_ready = false;
bool g_failed = false;
VkSampler g_linear_sampler = VK_NULL_HANDLE;
VkSampler g_nearest_sampler = VK_NULL_HANDLE;
VkDescriptorSetLayout g_dsl = VK_NULL_HANDLE;
VkDescriptorSetLayout g_rcas_dsl = VK_NULL_HANDLE;
VkPipelineLayout g_layout = VK_NULL_HANDLE;
VkPipelineLayout g_rcas_layout = VK_NULL_HANDLE;
VkPipeline g_pipe = VK_NULL_HANDLE;
VkPipeline g_rcas_pipe = VK_NULL_HANDLE;
VkDescriptorPool g_pool = VK_NULL_HANDLE;
VkDescriptorSet g_sets[kSetRing]{};
VkDescriptorSet g_rcas_sets[kSetRing]{};
std::atomic<uint32_t> g_set_next{0};

// --- Game frame generation: depth / motion of each frame, copied on the render thread (0.1.201) ---------------------
// docs/metalfx_frame_interpolation.md, section 9. The game's depth and motion textures are single textures that every
// frame renders into again, while its interpolator runs on the present thread up to a frame later (log 074741: scaler
// encode #k+1 came before interpolator encode #k). Reading them there can give the next frame's depth and motion with
// this frame's colour. So they are copied (mtlfx_fg_snapshot.comp) into a ring of three snapshots on the render thread:
//   * with the MetalFX upscaler: at its encode (from_scaler) - its depth / motion inputs are exactly this frame's;
//   * without it: when a render pass writes one of the interpolator's colour textures, from the interpolator's depth.
// Which snapshot an interpolator encode reads (lookup):
//   * with the upscaler (0.1.205): the one of its own frame by count - the game creates the upscaler and the
//     interpolator together and calls each once per frame, so interpolator encode n goes with the encode
//     n + game_fg::g_pair_offset of the scaler bound to it (log 213434, every start: scaler #0, #1, interpolator #0,
//     scaler #2, interpolator #1 ...). Until 0.1.203 the colour was to be tied to its snapshot by the render pass
//     writing it, but the game writes that colour some other way (0 of 3000 found in log 213434), and the newest
//     snapshot used instead was the NEXT frame's;
//   * without it: a render pass that writes one of the interpolator's colour textures takes the snapshot from the
//     interpolator's depth and tags the colour with it (tag_color, metal_runtime.cpp cb_render_encoder_impl).
// Otherwise the newest snapshot. The functions are defined with the interpolator.
namespace fg_snap {

constexpr int kRing = 4;  // the paired snapshot and the next one or two the render thread has taken meanwhile
struct Slot {
    vk::VkAllocatedImage depth{}, mv{};  // R32_SFLOAT depth as stored, R32_UINT motion (packHalf2x16, content UV)
    VkImageView depth_view = VK_NULL_HANDLE, mv_view = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;    // image size; the content of a snapshot sits top-left
    uint32_t cw = 0, ch = 0;  // content of the snapshot
    bool has_mv = false, reversed = true;
    uint64_t seq = 0;  // which snapshot it holds (0 = none)
    uint64_t epoch = 0;  // interpolator encodes when it was taken
    int64_t taken_ns = 0;
    const void* owner = nullptr;  // the scaler it came from (nullptr: the interpolator's depth, no upscaler)
    uint64_t index = 0;           // that scaler's encode number
};
// Images replaced by larger ones: kept for a few frames (a command buffer being recorded on the present thread may still
// name them), then released once the GPU is done with what was submitted (DeferredRelease).
struct Retired {
    vk::VkAllocatedImage img{};
    VkImageView view = VK_NULL_HANDLE;
    uint64_t epoch = 0;
};
constexpr int kColors = 2;  // the game's two HUD-free colour textures (current / previous, swapped every frame)
struct Tag {
    VkImage color = VK_NULL_HANDLE;
    uint64_t seq = 0;    // the snapshot of the frame that wrote it
    uint64_t epoch = 0;  // interpolator encodes when it was tagged
};
// Guards everything below that is not atomic. Taken before a RecGuard and never while one is held (a RecGuard holds
// g_vk_cmd_mtx shared: waiting for this mutex under it could stall a thread that wants g_vk_cmd_mtx exclusively).
std::mutex g_mtx;
Slot g_ring[kRing];
uint64_t g_seq = 0;            // the newest snapshot
int64_t g_scaler_ns = 0;       // when the upscaler last gave one (then the colour hook only tags)
Tag g_tags[kColors];
std::vector<Retired> g_retired;
CypMTLTexture* g_fi_depth = nullptr;  // the interpolator's depth texture (retained): the source without an upscaler
bool g_fi_reversed = true;
std::atomic<uint64_t> g_watch[kColors]{};  // VkImage handles of the interpolator's colour / previous colour
std::atomic<bool> g_on{false};             // an interpolator has encoded in this run
std::atomic<uint64_t> g_epoch{0};          // interpolator encodes

// Keeps a texture the game may release while a snapshot is still to be taken from it.
void hold(CypMTLTexture*& slot, CypMTLTexture* t) {
    if (slot == t) return;
    if (t) objc::retain_object(t);
    if (slot) objc::release_object(slot);
    slot = t;
}

// The game's frame generation is running (an interpolator encode in the last 250 ms).
bool active() { return g_on.load(std::memory_order_relaxed) && game_fg::active(mono_now_ns()); }

bool watched(VkImage img) {
    const uint64_t k = reinterpret_cast<uint64_t>(img);
    return k != 0 && (g_watch[0].load(std::memory_order_relaxed) == k || g_watch[1].load(std::memory_order_relaxed) == k);
}

// The temporal scaler's encodeToCommandBuffer: (render thread, no RecGuard held): a snapshot of its depth / motion.
void from_scaler(const CypMTLFXScaler* s, CypMTLCommandBuffer* cb);

}  // namespace fg_snap

bool ensure_pipeline() {
    std::lock_guard lock(g_mtx);
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE || !ensure_bindless_infra()) return false;
    VkDevice dev = g_vk->device();
    if (g_pipe_dev != dev) {
        g_pipe_dev = dev;
        g_ready = false;
        g_failed = false;
        g_linear_sampler = VK_NULL_HANDLE;
        g_nearest_sampler = VK_NULL_HANDLE;
        g_dsl = VK_NULL_HANDLE;
        g_rcas_dsl = VK_NULL_HANDLE;
        g_layout = VK_NULL_HANDLE;
        g_rcas_layout = VK_NULL_HANDLE;
        g_pipe = VK_NULL_HANDLE;
        g_rcas_pipe = VK_NULL_HANDLE;
        g_pool = VK_NULL_HANDLE;
        g_set_next.store(0, std::memory_order_relaxed);
    }
    if (g_ready) return true;
    if (g_failed) return false;
    g_failed = true;  // until everything below succeeds

    auto make_sampler = [&](VkFilter flt, VkSampler& out) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = flt;
        sci.minFilter = flt;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.minLod = 0.0f;
        sci.maxLod = 0.0f;
        return vkCreateSampler(dev, &sci, nullptr, &out) == VK_SUCCESS;
    };
    if (!make_sampler(VK_FILTER_LINEAR, g_linear_sampler) || !make_sampler(VK_FILTER_NEAREST, g_nearest_sampler)) {
        CYP_LOGE(kTag, "MTLFX: sampler creation failed; MetalFX upscaling disabled");
        return false;
    }

    VkShaderModule sm_up = VK_NULL_HANDLE, sm_rcas = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = sizeof(kUpscaleSpv);
    smci.pCode = kUpscaleSpv;
    if (vkCreateShaderModule(dev, &smci, nullptr, &sm_up) != VK_SUCCESS) {
        CYP_LOGE(kTag, "MTLFX: upscale shader module creation failed");
        return false;
    }
    smci.codeSize = sizeof(kRcasSpv);
    smci.pCode = kRcasSpv;
    if (vkCreateShaderModule(dev, &smci, nullptr, &sm_rcas) != VK_SUCCESS) {
        vkDestroyShaderModule(dev, sm_up, nullptr);
        CYP_LOGE(kTag, "MTLFX: RCAS shader module creation failed");
        return false;
    }

    // Pass 1 layout: 5 sampled images + 1 storage image, with UPDATE_AFTER_BIND so ring updates are valid in flight.
    VkDescriptorSetLayoutBinding b1[6]{};
    VkDescriptorBindingFlags bf1[6]{};
    for (uint32_t i = 0; i < 6; ++i) {
        b1[i].binding = i;
        b1[i].descriptorType = i < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        b1[i].descriptorCount = 1;
        b1[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        bf1[i] = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo dbf1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    dbf1.bindingCount = 6;
    dbf1.pBindingFlags = bf1;
    VkDescriptorSetLayoutCreateInfo dlci1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci1.pNext = &dbf1;
    dlci1.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    dlci1.bindingCount = 6;
    dlci1.pBindings = b1;

    // Pass 2 layout: 1 sampled image + 1 storage image.
    VkDescriptorSetLayoutBinding b2[2]{};
    VkDescriptorBindingFlags bf2[2]{VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT,
                                    VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT};
    b2[0] = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    b2[1] = {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
    VkDescriptorSetLayoutBindingFlagsCreateInfo dbf2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    dbf2.bindingCount = 2;
    dbf2.pBindingFlags = bf2;
    VkDescriptorSetLayoutCreateInfo dlci2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci2.pNext = &dbf2;
    dlci2.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    dlci2.bindingCount = 2;
    dlci2.pBindings = b2;

    bool ok = vkCreateDescriptorSetLayout(dev, &dlci1, nullptr, &g_dsl) == VK_SUCCESS &&
              vkCreateDescriptorSetLayout(dev, &dlci2, nullptr, &g_rcas_dsl) == VK_SUCCESS;
    if (ok) {
        VkPushConstantRange pcr1{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(UpscalePush)};
        VkPipelineLayoutCreateInfo plci1{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &g_dsl, 1, &pcr1};
        VkPushConstantRange pcr2{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(RcasPush)};
        VkPipelineLayoutCreateInfo plci2{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &g_rcas_dsl, 1, &pcr2};
        ok = vkCreatePipelineLayout(dev, &plci1, nullptr, &g_layout) == VK_SUCCESS &&
             vkCreatePipelineLayout(dev, &plci2, nullptr, &g_rcas_layout) == VK_SUCCESS;
    }
    if (ok) {
        VkComputePipelineCreateInfo cpci[2]{};
        cpci[0].sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci[0].stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                         sm_up, "main", nullptr};
        cpci[0].layout = g_layout;
        cpci[1].sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci[1].stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                         sm_rcas, "main", nullptr};
        cpci[1].layout = g_rcas_layout;
        VkPipeline pipes[2]{};
        ok = vkCreateComputePipelines(dev, g_vk->pipeline_cache(), 2, cpci, nullptr, pipes) == VK_SUCCESS;
        g_pipe = pipes[0];
        g_rcas_pipe = pipes[1];
    }
    vkDestroyShaderModule(dev, sm_up, nullptr);
    vkDestroyShaderModule(dev, sm_rcas, nullptr);

    if (ok) {
        const VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 6 * kSetRing},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * kSetRing}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        dpci.maxSets = 2 * kSetRing;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = ps;
        ok = vkCreateDescriptorPool(dev, &dpci, nullptr, &g_pool) == VK_SUCCESS;
    }
    if (ok) {
        VkDescriptorSetLayout layouts1[kSetRing], layouts2[kSetRing];
        for (uint32_t i = 0; i < kSetRing; ++i) {
            layouts1[i] = g_dsl;
            layouts2[i] = g_rcas_dsl;
        }
        VkDescriptorSetAllocateInfo dsai1{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, g_pool, kSetRing, layouts1};
        VkDescriptorSetAllocateInfo dsai2{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, g_pool, kSetRing, layouts2};
        ok = vkAllocateDescriptorSets(dev, &dsai1, g_sets) == VK_SUCCESS &&
             vkAllocateDescriptorSets(dev, &dsai2, g_rcas_sets) == VK_SUCCESS;
    }
    if (!ok) {
        CYP_LOGE(kTag, "MTLFX: Vulkan pipeline / descriptor setup failed; MetalFX upscaling disabled");
        return false;
    }
    g_failed = false;
    g_ready = true;
    CYP_LOGI(kTag, "MTLFX: 2-pass TAAU+RCAS compute pipeline ready (Catmull-Rom + closest-depth + YCoCg + RCAS)");
    return true;
}

// Creates the scaler's history images for an output of w x h (not under g_vk_cmd_mtx).
bool ensure_history(CypMTLFXScaler* s, uint32_t w, uint32_t h) {
    if (s->hist[0].image != VK_NULL_HANDLE && s->hist_w == w && s->hist_h == h) return true;
    if (s->hist[0].image != VK_NULL_HANDLE) {
        CYP_LOGW(kTag, "MTLFX: output size changed %ux%u -> %ux%u; previous history images leaked", s->hist_w, s->hist_h,
                 w, h);
        for (int i = 0; i < 2; ++i) {
            s->hist[i] = {};
            s->hist_view[i] = VK_NULL_HANDLE;
        }
    }
    const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    for (int i = 0; i < 2; ++i) {
        if (!g_vk->create_image(w, h, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT, u, VK_IMAGE_ASPECT_COLOR_BIT, s->hist[i])) {
            CYP_LOGE(kTag, "MTLFX: history image %ux%u creation failed", w, h);
            return false;
        }
        s->hist_view[i] = create_2d_array_view(s->hist[i].image, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
        if (s->hist_view[i] == VK_NULL_HANDLE) {
            CYP_LOGE(kTag, "MTLFX: history view creation failed");
            return false;
        }
        s->hist[i].current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    s->hist_w = w;
    s->hist_h = h;
    s->hist_valid = false;
    return true;
}

const char* tex_desc(const CypMTLTexture* t, char* buf, size_t n) {
    if (!t) {
        std::snprintf(buf, n, "nil");
    } else {
        std::snprintf(buf, n, "%llx:%llux%llu:fmt%llu%s", static_cast<unsigned long long>(t->gpu_id),
                      static_cast<unsigned long long>(t->width), static_cast<unsigned long long>(t->height),
                      static_cast<unsigned long long>(t->mtl_pixel_format), t->storage ? ":storage" : "");
    }
    return buf;
}

void encode(CypMTLFXScaler* s, CypMTLCommandBuffer* cb) {
    static std::atomic<uint32_t> s_err{0};
    auto fail = [&](const char* why) {
        if (s_err.fetch_add(1, std::memory_order_relaxed) < 16) {
            CYP_LOGE(kTag, "MTLFX encodeToCommandBuffer skipped (%s scaler, encode %llu): %s",
                     s->temporal ? "temporal" : "spatial", static_cast<unsigned long long>(s->encodes), why);
        }
    };
    if (!cb || cb->cmd == VK_NULL_HANDLE) return fail("no command buffer");
    if (!s->color || s->color->array_view == VK_NULL_HANDLE) return fail("no color texture (or color has no 2D view)");
    if (!s->output || s->output->vk_img.image == VK_NULL_HANDLE) return fail("no output texture");
    fg_snap::from_scaler(s, cb);  // the game's frame generation: this frame's depth / motion (before the RecGuard)
    if (!ensure_pipeline()) return fail("pipeline unavailable");
    const uint32_t out_w = static_cast<uint32_t>(s->output->width);
    const uint32_t out_h = static_cast<uint32_t>(s->output->height);
    if (!ensure_history(s, out_w, out_h)) return fail("history unavailable");

    const bool direct_out = s->output->storage && s->output->storage_view != VK_NULL_HANDLE;
    if (!direct_out && !(vk_format_features(s->output->vk_img.format) & VK_FORMAT_FEATURE_BLIT_DST_BIT)) {
        return fail("output is neither a storage image nor a blit destination");
    }
    CypMTLTexture* motion = s->temporal ? s->motion : nullptr;
    CypMTLTexture* depth = s->temporal ? s->depth : nullptr;
    CypMTLTexture* reactive = s->temporal ? s->reactive : nullptr;
    const bool use_motion = motion && motion->array_view != VK_NULL_HANDLE;
    const bool use_depth = use_motion && depth && depth->array_view != VK_NULL_HANDLE;
    const bool use_reactive = reactive && reactive->array_view != VK_NULL_HANDLE;
    const bool use_history = s->temporal && s->hist_valid && !s->reset;

    const float cw = static_cast<float>(s->content_w ? s->content_w : (s->desc.in_w ? s->desc.in_w : s->color->width));
    const float chh = static_cast<float>(s->content_h ? s->content_h : (s->desc.in_h ? s->desc.in_h : s->color->height));
    UpscalePush pc{};
    pc.content[0] = cw;
    pc.content[1] = chh;
    pc.color[0] = static_cast<float>(s->color->width);
    pc.color[1] = static_cast<float>(s->color->height);
    pc.motion[0] = use_motion ? static_cast<float>(motion->width) : 1.0f;
    pc.motion[1] = use_motion ? static_cast<float>(motion->height) : 1.0f;
    pc.depth[0] = use_depth ? static_cast<float>(depth->width) : 1.0f;
    pc.depth[1] = use_depth ? static_cast<float>(depth->height) : 1.0f;
    pc.reactive[0] = use_reactive ? static_cast<float>(reactive->width) : 1.0f;
    pc.reactive[1] = use_reactive ? static_cast<float>(reactive->height) : 1.0f;
    pc.out[0] = static_cast<float>(out_w);
    pc.out[1] = static_cast<float>(out_h);
    pc.jitter[0] = s->jitter_x;
    pc.jitter[1] = s->jitter_y;
    pc.mscale[0] = s->mv_scale_x;
    pc.mscale[1] = s->mv_scale_y;
    pc.history_weight = use_history ? kHistoryWeight : 0.0f;
    pc.use_motion = use_motion ? 1.0f : 0.0f;
    pc.depth_mode = use_depth ? (s->depth_reversed ? 1.0f : -1.0f) : 0.0f;
    pc.use_reactive = use_reactive ? 1.0f : 0.0f;

    RcasPush rpc{};
    rpc.out[0] = static_cast<int32_t>(out_w);
    rpc.out[1] = static_cast<int32_t>(out_h);
    rpc.sharp = kRcasSharp;
    rpc.pad = 0.0f;

    const uint64_t n = s->encodes++;
    (s->temporal ? g_stat_mtlfx_temporal : g_stat_mtlfx_spatial).fetch_add(1, std::memory_order_relaxed);
    if (n < 4 || (n & 1023) == 0) {
        char c[64], m[64], d[64], r[64], o[64];
        CYP_LOGI(kTag,
                 "MTLFX encode #%llu %s: color=%s depth=%s(rev=%d) motion=%s reactive=%s output=%s "
                 "content=%.0fx%.0f in=%llux%llu out=%ux%u jitter=(%.3f,%.3f) mvscale=(%.3f,%.3f) "
                 "preExposure=%.3f reset=%d history=%d write=%s",
                 static_cast<unsigned long long>(n), s->temporal ? "temporal" : "spatial",
                 tex_desc(s->color, c, sizeof(c)), tex_desc(depth, d, sizeof(d)), s->depth_reversed ? 1 : 0,
                 tex_desc(motion, m, sizeof(m)), tex_desc(reactive, r, sizeof(r)), tex_desc(s->output, o, sizeof(o)),
                 cw, chh, static_cast<unsigned long long>(s->desc.in_w), static_cast<unsigned long long>(s->desc.in_h),
                 out_w, out_h, s->jitter_x, s->jitter_y, s->mv_scale_x, s->mv_scale_y, s->pre_exposure,
                 s->reset ? 1 : 0, use_history ? 1 : 0, direct_out ? "storage" : "blit");
    }

    const uint32_t slot = g_set_next.fetch_add(1, std::memory_order_relaxed) % kSetRing;
    VkDescriptorSet set1 = g_sets[slot];
    VkDescriptorSet set2 = g_rcas_sets[slot];
    const uint32_t rd = s->hist_cur;
    const uint32_t wr = rd ^ 1u;

    const VkDescriptorImageInfo color_ii{g_linear_sampler, s->color->array_view, tex_home_layout(s->color)};
    const VkDescriptorImageInfo color_near_ii{g_nearest_sampler, s->color->array_view, tex_home_layout(s->color)};
    VkDescriptorImageInfo ii1[6]{};
    ii1[0] = color_ii;
    ii1[1] = use_motion ? VkDescriptorImageInfo{g_nearest_sampler, motion->array_view, tex_home_layout(motion)} : color_near_ii;
    ii1[2] = use_depth ? VkDescriptorImageInfo{g_nearest_sampler, depth->array_view, tex_home_layout(depth)} : color_near_ii;
    ii1[3] = use_reactive ? VkDescriptorImageInfo{g_linear_sampler, reactive->array_view, tex_home_layout(reactive)} : color_ii;
    ii1[4] = {g_linear_sampler, s->hist_view[rd], VK_IMAGE_LAYOUT_GENERAL};
    ii1[5] = {VK_NULL_HANDLE, s->hist_view[wr], VK_IMAGE_LAYOUT_GENERAL};

    VkDescriptorImageInfo ii2[2]{};
    ii2[0] = {g_nearest_sampler, s->hist_view[wr], VK_IMAGE_LAYOUT_GENERAL};
    // When !direct_out, Pass 1 has already finished reading hist[rd], so Pass 2 sharpens into hist[rd] for the blit,
    // keeping hist[wr] unsharpened for next frame's temporal history.
    ii2[1] = {VK_NULL_HANDLE, direct_out ? s->output->storage_view : s->hist_view[rd], VK_IMAGE_LAYOUT_GENERAL};

    VkWriteDescriptorSet writes[8]{};
    for (uint32_t i = 0; i < 6; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = set1;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = i < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[i].pImageInfo = &ii1[i];
    }
    for (uint32_t i = 0; i < 2; ++i) {
        writes[6 + i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[6 + i].dstSet = set2;
        writes[6 + i].dstBinding = i;
        writes[6 + i].descriptorCount = 1;
        writes[6 + i].descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[6 + i].pImageInfo = &ii2[i];
    }
    vkUpdateDescriptorSets(g_vk->device(), 8, writes, 0, nullptr);

    RecGuard rg(cb);
    upload_run_close_locked(cb);
    VkCommandBuffer cmd = cb->cmd;
    for (int i = 0; i < 2; ++i) {
        if (s->hist[i].current_layout != VK_IMAGE_LAYOUT_GENERAL) {
            cmd_transition_image(cmd, s->hist[i].image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, VK_IMAGE_LAYOUT_UNDEFINED,
                                 VK_IMAGE_LAYOUT_GENERAL);
            s->hist[i].current_layout = VK_IMAGE_LAYOUT_GENERAL;
        }
    }

    // Order earlier command-buffer writes before Pass 1.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);

    const uint32_t gx = (out_w + 7) / 8;
    const uint32_t gy = (out_h + 7) / 8;

    // Pass 1: Temporal / spatial upscale -> hist[wr].
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_layout, 0, 1, &set1, 0, nullptr);
    vkCmdPushConstants(cmd, g_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, gx, gy, 1);

    // Barrier between Pass 1 (writes hist[wr]) and Pass 2 (samples hist[wr]).
    VkMemoryBarrier mb_rcas{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb_rcas.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb_rcas.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1,
                         &mb_rcas, 0, nullptr, 0, nullptr);

    // Pass 2: HDR-safe RCAS sharpening -> output (or hist[rd] when !direct_out).
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_rcas_pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_rcas_layout, 0, 1, &set2, 0, nullptr);
    vkCmdPushConstants(cmd, g_rcas_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
    vkCmdDispatch(cmd, gx, gy, 1);

    cb->compute_desc_bound = false;
    if (!direct_out) {
        VkMemoryBarrier cb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        cb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
        cb2.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &cb2, 0,
                             nullptr, 0, nullptr);
        CypMTLTexture* o = s->output;
        const VkImageLayout home = tex_home_layout(o);
        VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ib.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.oldLayout = home;
        ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = o->vk_img.image;
        ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, o->view_base_mip, 1, o->view_base_layer, 1};
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &ib);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {static_cast<int32_t>(out_w), static_cast<int32_t>(out_h), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, o->view_base_mip, o->view_base_layer, 1};
        blit.dstOffsets[1] = {static_cast<int32_t>(out_w), static_cast<int32_t>(out_h), 1};
        vkCmdBlitImage(cmd, s->hist[rd].image, VK_IMAGE_LAYOUT_GENERAL, o->vk_img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
        ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ib.newLayout = home;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &ib);
    }
    cenc_finish_dispatch(cmd);
    // Its own unit in the GPU profile ("GPU top"): before, its time went to whatever the game recorded next. The span
    // starts at the game's previous breadcrumb, so with frame generation it includes the depth / motion snapshot.
    if (bc_wanted(cb)) {
        char d[96];
        std::snprintf(d, sizeof(d), "MetalFX %s %ux%u->%ux%u", s->temporal ? "temporal upscale" : "spatial upscale",
                      static_cast<unsigned>(cw), static_cast<unsigned>(chh), out_w, out_h);
        breadcrumb(cb, cmd, d);
    }
    s->hist_cur = wr;
    s->hist_valid = true;
    s->reset = false;
}

}  // namespace mtlfx

// --- MetalFX Frame Interpolation (MTLFXFrameInterpolator) ----------------------------------------------------------
// The game's "MetalFX" frame generation (docs/metalfx_frame_interpolation.md). The game's present thread asks for one
// generated frame per rendered frame through ApplyMetalFXFrameInterpolation (0x103a83d84), which sets the textures
// and the per-frame values listed there and calls encodeToCommandBuffer:. Since stage 3 (0.1.159) the generated frame
// is the current frame reprojected to a camera halfway between the previous and the current one (camera_warp +
// shaders/mtlfx_interpolate.comp); a copy of the current frame when there is nothing to reproject (first frame, reset,
// camera cut, missing matrices or views).
struct CypMTLFXFrameInterpolatorDescriptor : objc::ObjcObject {
    uint64_t color_fmt = 0, depth_fmt = 0, motion_fmt = 0, output_fmt = 0, ui_fmt = 0;
    uint64_t in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    CypMTLFXScaler* scaler = nullptr;  // setScaler: (temporal scaler); then the sizes come from it
};

struct CypMTLFXFrameInterpolator : objc::ObjcObject {
    CypMTLFXFrameInterpolatorDescriptor desc{};
    CypMTLTexture* color = nullptr;
    CypMTLTexture* prev_color = nullptr;
    CypMTLTexture* depth = nullptr;
    CypMTLTexture* motion = nullptr;
    CypMTLTexture* output = nullptr;
    CypMTLTexture* ui = nullptr;
    void* fence = nullptr;
    float delta_time = 0.0f, near_plane = 0.0f, far_plane = 0.0f, fov = 0.0f, aspect = 0.0f;
    float mv_scale_x = 1.0f, mv_scale_y = 1.0f, jitter_x = 0.0f, jitter_y = 0.0f;
    bool reset = false, depth_reversed = false, ui_composited = false;
    bool has_world_to_view = false, has_view_to_clip = false;
    float world_to_view[16]{}, view_to_clip[16]{};
    // The camera of the previous encode (both matrices were set): what the halfway camera is interpolated from.
    bool has_prev = false;
    float prev_world_to_view[16]{}, prev_view_to_clip[16]{};
    uint64_t id = 0;
    uint64_t encodes = 0;
    int64_t last_encode_ns = 0;
};

objc::ObjcClass* g_cls_fx_interp_desc = nullptr;
objc::ObjcClass* g_cls_fx_interp = nullptr;

namespace mtlfx {

// The interpolator's input (motion / depth) and output sizes: its own, or the bound scaler's.
uint64_t interp_in_w(const CypMTLFXFrameInterpolator* f) {
    return f->desc.in_w ? f->desc.in_w : (f->desc.scaler ? f->desc.scaler->desc.in_w : 0);
}
uint64_t interp_in_h(const CypMTLFXFrameInterpolator* f) {
    return f->desc.in_h ? f->desc.in_h : (f->desc.scaler ? f->desc.scaler->desc.in_h : 0);
}
uint64_t interp_out_w(const CypMTLFXFrameInterpolator* f) {
    return f->desc.out_w ? f->desc.out_w : (f->desc.scaler ? f->desc.scaler->desc.out_w : 0);
}
uint64_t interp_out_h(const CypMTLFXFrameInterpolator* f) {
    return f->desc.out_h ? f->desc.out_h : (f->desc.scaler ? f->desc.scaler->desc.out_h : 0);
}

// --- Stage 3: camera reprojection (shaders/mtlfx_interpolate.comp) -------------------------------------------------
constexpr uint32_t kInterpSpv[] = {
#include "shaders/mtlfx_interpolate.spv.inc"
};

struct InterpPush {
    float cur_to_mid[16];
    float cur_to_prev[16];
    float params[4];  // near plane, near-field distance (m), encode sRGB, reproject
    float sizes[4];   // output width, height
    float extra[4];   // weight of the previous frame's colour where the two agree (0.1.202), unused, address of the
                      // late camera (fg_late, 0.1.203; two uint32 as float bits, 0 = cur_to_mid is used)
};
static_assert(sizeof(InterpPush) == 176, "push constant block must match mtlfx_interpolate.comp");

// Closer than this (metres from the camera) a pixel is taken to move with the camera: the player's arms and weapon,
// a car's cockpit. Reprojecting them as world-fixed would swing them by half the camera's turn every other frame.
constexpr float kNearFieldM = 1.2f;
// Beyond these the two frames are not one continuous camera (a cut, a teleport, a loading screen): copy instead.
constexpr double kCutAngleDeg = 45.0;
constexpr double kCutMoveM = 8.0;

// Column-major 4x4 in double (simd_float4x4 order: m[column * 4 + row]); clip = M * v.
using Mat4d = std::array<double, 16>;

Mat4d mat4d_from(const float* f) {
    Mat4d m{};
    for (int i = 0; i < 16; ++i) m[i] = f[i];
    return m;
}

Mat4d mat4d_mul(const Mat4d& a, const Mat4d& b) {
    Mat4d r{};
    for (int c = 0; c < 4; ++c) {
        for (int i = 0; i < 4; ++i) {
            double s = 0.0;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + i] * b[c * 4 + k];
            r[c * 4 + i] = s;
        }
    }
    return r;
}

// Gauss-Jordan with partial pivoting. False for a singular matrix.
bool mat4d_inverse(const Mat4d& m, Mat4d& out) {
    double a[4][8];
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            a[r][c] = m[c * 4 + r];
            a[r][c + 4] = r == c ? 1.0 : 0.0;
        }
    }
    for (int col = 0; col < 4; ++col) {
        int piv = col;
        for (int r = col + 1; r < 4; ++r) {
            if (std::fabs(a[r][col]) > std::fabs(a[piv][col])) piv = r;
        }
        if (std::fabs(a[piv][col]) < 1e-12) return false;
        if (piv != col) {
            for (int c = 0; c < 8; ++c) std::swap(a[piv][c], a[col][c]);
        }
        const double inv = 1.0 / a[col][col];
        for (int c = 0; c < 8; ++c) a[col][c] *= inv;
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            const double k = a[r][col];
            if (k == 0.0) continue;
            for (int c = 0; c < 8; ++c) a[r][c] -= k * a[col][c];
        }
    }
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) out[c * 4 + r] = a[r][c + 4];
    }
    return true;
}

struct CameraWarp {
    float cur_to_mid[16]{};
    float cur_to_prev[16]{};
    double angle_deg = 0.0;  // camera turn between the two frames
    double move_m = 0.0;     // camera movement between the two frames
    double prev_weight = 0.0;  // interpolation: how much of the previous frame's colour to blend in (= `back`)
    const char* why = nullptr;  // why there is no warp (camera_warp returned false)
};

// The target camera of the generated frame, from the previous and the current camera. Interpolation: halfway between
// them (rotation halfway along the shortest arc - the view matrices are reflections, det -1, so the rotation is taken
// from R_cur * R_prev^T, which is a proper one - position halfway, projection averaged). Extrapolation: the current
// camera moved on by half of that step (the same half rotation applied once more, position continued, the current
// projection). Then the two transforms the shader needs, from current NDC + depth.
// rot_ahead (extrapolation): how far the turn is continued, `ahead` scaled by look_follow() since 0.1.201 - the
// position goes on by `ahead` (the player's movement eases out in the game itself; the turn stops with the stick).
// Interpolation (0.1.202): `ahead` is how far back from the current camera towards the previous one the target lies
// (game_fg::interpolation_back: the time the frame is shown at; 0.5 = halfway, as before).
// The matrices are passed one by one since 0.1.203: fg_late also calls it with the NEXT frame's camera as "previous"
// (interpolation from the current frame towards the next one, warping the current frame's pixels).
bool camera_warp_m(const float* wv_cur, const float* vc_cur, const float* wv_prev, const float* vc_prev, CameraWarp& w,
                   bool extrapolate, double ahead, double rot_ahead) {
    const Mat4d v_cur = mat4d_from(wv_cur), v_prev = mat4d_from(wv_prev);
    const Mat4d p_cur = mat4d_from(vc_cur), p_prev = mat4d_from(vc_prev);
    auto affine = [](const Mat4d& v) {
        return std::fabs(v[3]) < 1e-6 && std::fabs(v[7]) < 1e-6 && std::fabs(v[11]) < 1e-6 && std::fabs(v[15] - 1.0) < 1e-6;
    };
    if (!affine(v_cur) || !affine(v_prev)) {
        w.why = "view matrix is not affine";
        return false;
    }
    auto R = [](const Mat4d& v, int r, int c) { return v[c * 4 + r]; };
    // Camera positions: c = -R^T t.
    double c_cur[3], c_prev[3];
    for (int j = 0; j < 3; ++j) {
        c_cur[j] = -(R(v_cur, 0, j) * v_cur[12] + R(v_cur, 1, j) * v_cur[13] + R(v_cur, 2, j) * v_cur[14]);
        c_prev[j] = -(R(v_prev, 0, j) * v_prev[12] + R(v_prev, 1, j) * v_prev[13] + R(v_prev, 2, j) * v_prev[14]);
    }
    // D = R_cur * R_prev^T.
    double d[3][3];
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            d[i][j] = R(v_cur, i, 0) * R(v_prev, j, 0) + R(v_cur, i, 1) * R(v_prev, j, 1) + R(v_cur, i, 2) * R(v_prev, j, 2);
        }
    }
    const double det = d[0][0] * (d[1][1] * d[2][2] - d[1][2] * d[2][1]) - d[0][1] * (d[1][0] * d[2][2] - d[1][2] * d[2][0]) +
                       d[0][2] * (d[1][0] * d[2][1] - d[1][1] * d[2][0]);
    if (det < 0.5) {
        w.why = "camera rotation is not a rotation";
        return false;
    }
    const double tr = d[0][0] + d[1][1] + d[2][2];
    w.angle_deg = std::acos(std::clamp((tr - 1.0) * 0.5, -1.0, 1.0)) * 180.0 / 3.14159265358979323846;
    w.move_m = std::sqrt((c_cur[0] - c_prev[0]) * (c_cur[0] - c_prev[0]) + (c_cur[1] - c_prev[1]) * (c_cur[1] - c_prev[1]) +
                         (c_cur[2] - c_prev[2]) * (c_cur[2] - c_prev[2]));
    if (w.angle_deg > kCutAngleDeg || w.move_m > kCutMoveM) {
        w.why = "camera cut (too large a turn or move between the frames)";
        return false;
    }
    // Quaternion of D, then the half rotation H (H * H = D): normalize(identity + q) with q.w >= 0.
    double qw, qx, qy, qz;
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        qw = 0.25 * s;
        qx = (d[2][1] - d[1][2]) / s;
        qy = (d[0][2] - d[2][0]) / s;
        qz = (d[1][0] - d[0][1]) / s;
    } else if (d[0][0] > d[1][1] && d[0][0] > d[2][2]) {
        const double s = std::sqrt(1.0 + d[0][0] - d[1][1] - d[2][2]) * 2.0;
        qw = (d[2][1] - d[1][2]) / s;
        qx = 0.25 * s;
        qy = (d[0][1] + d[1][0]) / s;
        qz = (d[0][2] + d[2][0]) / s;
    } else if (d[1][1] > d[2][2]) {
        const double s = std::sqrt(1.0 + d[1][1] - d[0][0] - d[2][2]) * 2.0;
        qw = (d[0][2] - d[2][0]) / s;
        qx = (d[0][1] + d[1][0]) / s;
        qy = 0.25 * s;
        qz = (d[1][2] + d[2][1]) / s;
    } else {
        const double s = std::sqrt(1.0 + d[2][2] - d[0][0] - d[1][1]) * 2.0;
        qw = (d[1][0] - d[0][1]) / s;
        qx = (d[0][2] + d[2][0]) / s;
        qy = (d[1][2] + d[2][1]) / s;
        qz = 0.25 * s;
    }
    if (qw < 0.0) {
        qw = -qw;
        qx = -qx;
        qy = -qy;
        qz = -qz;
    }
    // H = the rotation D scaled by t about the same axis: for interpolation the share from the previous camera
    // (1 - back), `rot_ahead` for extrapolation.
    const double from_prev = std::clamp(1.0 - ahead, 0.0, 1.0);
    const double t = extrapolate ? rot_ahead : from_prev;
    w.prev_weight = extrapolate ? 0.0 : std::clamp(ahead, 0.0, 1.0);
    {
        const double half = std::acos(std::clamp(qw, -1.0, 1.0));  // half the turn angle
        const double s = std::sin(half);
        if (s < 1e-9) {
            qw = 1.0;
            qx = qy = qz = 0.0;
        } else {
            const double k = std::sin(t * half) / s;
            qw = std::cos(t * half);
            qx *= k;
            qy *= k;
            qz *= k;
        }
    }
    const double h[3][3] = {
        {1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw)},
        {2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw)},
        {2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy)},
    };
    // Target view = [H * R_base | -(H * R_base) * c_target], R_base = R_prev (interpolation) or R_cur (extrapolation).
    const Mat4d& v_base = extrapolate ? v_cur : v_prev;
    Mat4d v_mid{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            v_mid[j * 4 + i] = h[i][0] * R(v_base, 0, j) + h[i][1] * R(v_base, 1, j) + h[i][2] * R(v_base, 2, j);
        }
    }
    double c_mid[3];
    for (int j = 0; j < 3; ++j) {
        c_mid[j] = extrapolate ? c_cur[j] + ahead * (c_cur[j] - c_prev[j]) : c_prev[j] + from_prev * (c_cur[j] - c_prev[j]);
    }
    for (int i = 0; i < 3; ++i) {
        v_mid[12 + i] = -(v_mid[0 * 4 + i] * c_mid[0] + v_mid[1 * 4 + i] * c_mid[1] + v_mid[2 * 4 + i] * c_mid[2]);
    }
    v_mid[15] = 1.0;
    Mat4d p_mid{};
    for (int i = 0; i < 16; ++i) p_mid[i] = extrapolate ? p_cur[i] : p_prev[i] + from_prev * (p_cur[i] - p_prev[i]);

    Mat4d v_cur_inv{}, p_cur_inv{};
    if (!mat4d_inverse(v_cur, v_cur_inv) || !mat4d_inverse(p_cur, p_cur_inv)) {
        w.why = "camera matrix is not invertible";
        return false;
    }
    const Mat4d cur_to_world = mat4d_mul(v_cur_inv, p_cur_inv);
    const Mat4d to_mid = mat4d_mul(mat4d_mul(p_mid, v_mid), cur_to_world);
    const Mat4d to_prev = mat4d_mul(mat4d_mul(p_prev, v_prev), cur_to_world);
    for (int i = 0; i < 16; ++i) {
        w.cur_to_mid[i] = static_cast<float>(to_mid[i]);
        w.cur_to_prev[i] = static_cast<float>(to_prev[i]);
    }
    return true;
}

bool camera_warp(const CypMTLFXFrameInterpolator* f, CameraWarp& w, bool extrapolate, double ahead, double rot_ahead) {
    return camera_warp_m(f->world_to_view, f->view_to_clip, f->prev_world_to_view, f->prev_view_to_clip, w, extrapolate,
                         ahead, rot_ahead);
}

// Compute pipeline of the reprojection: 3 sampled images + 1 storage image, descriptor sets reused round-robin with
// UPDATE_AFTER_BIND like the scaler's.
std::mutex g_fi_mtx;
VkDevice g_fi_dev = VK_NULL_HANDLE;
bool g_fi_ready = false, g_fi_failed = false;
VkSampler g_fi_linear = VK_NULL_HANDLE, g_fi_nearest = VK_NULL_HANDLE;
VkDescriptorSetLayout g_fi_dsl = VK_NULL_HANDLE;
VkPipelineLayout g_fi_layout = VK_NULL_HANDLE;
VkPipeline g_fi_pipe = VK_NULL_HANDLE;
VkDescriptorPool g_fi_pool = VK_NULL_HANDLE;
VkDescriptorSet g_fi_sets[kSetRing]{};
std::atomic<uint32_t> g_fi_set_next{0};

bool ensure_interp_pipeline() {
    std::lock_guard lock(g_fi_mtx);
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return false;
    VkDevice dev = g_vk->device();
    if (g_fi_dev != dev) {
        g_fi_dev = dev;
        g_fi_ready = g_fi_failed = false;
        g_fi_linear = g_fi_nearest = VK_NULL_HANDLE;
        g_fi_dsl = VK_NULL_HANDLE;
        g_fi_layout = VK_NULL_HANDLE;
        g_fi_pipe = VK_NULL_HANDLE;
        g_fi_pool = VK_NULL_HANDLE;
    }
    if (g_fi_ready) return true;
    if (g_fi_failed) return false;
    g_fi_failed = true;  // until everything below succeeds
    {
        VkPhysicalDeviceProperties pdp{};
        vkGetPhysicalDeviceProperties(g_vk->physical_device(), &pdp);
        if (pdp.limits.maxPushConstantsSize < sizeof(InterpPush)) {
            CYP_LOGE(kTag, "MTLFX frame interpolation: maxPushConstantsSize %u < %zu; generated frames stay copies",
                     pdp.limits.maxPushConstantsSize, sizeof(InterpPush));
            return false;
        }
    }
    auto make_sampler = [&](VkFilter flt, VkSampler& out) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = flt;
        sci.minFilter = flt;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 0.0f;
        return vkCreateSampler(dev, &sci, nullptr, &out) == VK_SUCCESS;
    };
    bool ok = make_sampler(VK_FILTER_LINEAR, g_fi_linear) && make_sampler(VK_FILTER_NEAREST, g_fi_nearest);
    VkShaderModule sm = VK_NULL_HANDLE;
    if (ok) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = sizeof(kInterpSpv);
        smci.pCode = kInterpSpv;
        ok = vkCreateShaderModule(dev, &smci, nullptr, &sm) == VK_SUCCESS;
    }
    if (ok) {
        VkDescriptorSetLayoutBinding b[4]{};
        VkDescriptorBindingFlags bf[4]{};
        for (uint32_t i = 0; i < 4; ++i) {
            b[i] = {i, i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                    VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
            bf[i] = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
        }
        VkDescriptorSetLayoutBindingFlagsCreateInfo dbf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
        dbf.bindingCount = 4;
        dbf.pBindingFlags = bf;
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.pNext = &dbf;
        dlci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
        dlci.bindingCount = 4;
        dlci.pBindings = b;
        ok = vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &g_fi_dsl) == VK_SUCCESS;
    }
    if (ok) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(InterpPush)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &g_fi_dsl, 1, &pcr};
        ok = vkCreatePipelineLayout(dev, &plci, nullptr, &g_fi_layout) == VK_SUCCESS;
    }
    if (ok) {
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT, sm,
                      "main", nullptr};
        cpci.layout = g_fi_layout;
        ok = vkCreateComputePipelines(dev, g_vk->pipeline_cache(), 1, &cpci, nullptr, &g_fi_pipe) == VK_SUCCESS;
    }
    if (sm != VK_NULL_HANDLE) vkDestroyShaderModule(dev, sm, nullptr);
    if (ok) {
        const VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3 * kSetRing},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSetRing}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        dpci.maxSets = kSetRing;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = ps;
        ok = vkCreateDescriptorPool(dev, &dpci, nullptr, &g_fi_pool) == VK_SUCCESS;
    }
    if (ok) {
        VkDescriptorSetLayout layouts[kSetRing];
        for (auto& l : layouts) l = g_fi_dsl;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, g_fi_pool, kSetRing, layouts};
        ok = vkAllocateDescriptorSets(dev, &dsai, g_fi_sets) == VK_SUCCESS;
    }
    if (!ok) {
        CYP_LOGE(kTag, "MTLFX frame interpolation: Vulkan pipeline setup failed; generated frames stay copies");
        return false;
    }
    g_fi_failed = false;
    g_fi_ready = true;
    CYP_LOGI(kTag, "MTLFX frame interpolation: camera reprojection pipeline ready (near field %.1f m, cut at %.0f deg / "
             "%.0f m)", static_cast<double>(kNearFieldM), kCutAngleDeg, kCutMoveM);
    return true;
}

// Brings a texture the shader reads into its home layout (where its descriptors expect it).
void interp_to_home(VkCommandBuffer cmd, CypMTLTexture* t) {
    const VkImageLayout home = tex_home_layout(t);
    const VkImageLayout cur = layout_now(t->vk_img);  // recording mode: other threads' render passes update it
    if (cur == home) return;
    VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    const VkFormat fmt = t->vk_img.format;
    if (fmt == VK_FORMAT_D32_SFLOAT || fmt == VK_FORMAT_D16_UNORM) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT;
    } else if (fmt == VK_FORMAT_D32_SFLOAT_S8_UINT || fmt == VK_FORMAT_D24_UNORM_S8_UINT) {
        aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
    }
    cmd_transition_image(cmd, t->vk_img.image, aspect, t->vk_img.mip_levels, t->vk_img.array_layers, cur, home);
    set_layout(t->vk_img, home);
}

// --- Game frame generation: snapshots, motion vectors, LSFG (0.1.201; docs/metalfx_frame_interpolation.md, s. 9) --
// Pipelines of the depth / motion snapshot (fg_snap) and of the motion-vector generator (scatter + gather). One
// descriptor set layout for the three: bindings 0-3 sampled images (with a sampler), 4-7 storage images; each shader
// uses some of them, and only those are written. Four vec4 of push constants.
namespace fgen {

constexpr uint32_t kSnapSpv[] = {
#include "shaders/mtlfx_fg_snapshot.spv.inc"
};
constexpr uint32_t kScatterSpv[] = {
#include "shaders/mtlfx_fg_scatter.spv.inc"
};
constexpr uint32_t kGatherSpv[] = {
#include "shaders/mtlfx_fg_gather.spv.inc"
};

struct Push {
    float p[16]{};
};
static_assert(sizeof(Push) == 64, "push constant block must match the mtlfx_fg_*.comp shaders");

enum Pipe : uint32_t { kSnap = 0, kScatter = 1, kGather = 2, kPipes = 3 };

std::mutex g_mtx;
VkDevice g_dev = VK_NULL_HANDLE;
bool g_ready = false, g_failed = false;
VkDescriptorSetLayout g_dsl = VK_NULL_HANDLE;
VkPipelineLayout g_layout = VK_NULL_HANDLE;
VkPipeline g_pipe[kPipes]{};
VkDescriptorPool g_pool = VK_NULL_HANDLE;
VkDescriptorSet g_sets[kPipes][kSetRing]{};
std::atomic<uint32_t> g_set_next[kPipes]{};

bool ensure() {
    if (!ensure_interp_pipeline()) return false;  // its samplers (g_fi_linear / g_fi_nearest)
    std::lock_guard lock(g_mtx);
    VkDevice dev = g_vk->device();
    if (g_dev != dev) {
        g_dev = dev;
        g_ready = g_failed = false;
        g_dsl = VK_NULL_HANDLE;
        g_layout = VK_NULL_HANDLE;
        g_pool = VK_NULL_HANDLE;
        for (VkPipeline& p : g_pipe) p = VK_NULL_HANDLE;
    }
    if (g_ready) return true;
    if (g_failed) return false;
    g_failed = true;  // until everything below succeeds
    const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    const VkFormatFeatureFlags f32 = vk_format_features(VK_FORMAT_R32_SFLOAT);
    const VkFormatFeatureFlags u32 = vk_format_features(VK_FORMAT_R32_UINT);
    if ((f32 & need) != need || (u32 & need) != need || !(u32 & VK_FORMAT_FEATURE_STORAGE_IMAGE_ATOMIC_BIT)) {
        CYP_LOGE(kTag, "Game frame generation: R32_SFLOAT / R32_UINT lack storage, sampling or atomics (features 0x%x / "
                 "0x%x): no depth / motion snapshots, no motion-vector generator", static_cast<unsigned>(f32),
                 static_cast<unsigned>(u32));
        return false;
    }
    VkDescriptorSetLayoutBinding b[8]{};
    VkDescriptorBindingFlags bf[8]{};
    for (uint32_t i = 0; i < 8; ++i) {
        b[i] = {i, i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1,
                VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        bf[i] = VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    }
    VkDescriptorSetLayoutBindingFlagsCreateInfo dbf{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    dbf.bindingCount = 8;
    dbf.pBindingFlags = bf;
    VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dlci.pNext = &dbf;
    dlci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    dlci.bindingCount = 8;
    dlci.pBindings = b;
    bool ok = vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &g_dsl) == VK_SUCCESS;
    if (ok) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0, 1, &g_dsl, 1, &pcr};
        ok = vkCreatePipelineLayout(dev, &plci, nullptr, &g_layout) == VK_SUCCESS;
    }
    VkShaderModule sm[kPipes]{};
    if (ok) {
        const uint32_t* code[kPipes] = {kSnapSpv, kScatterSpv, kGatherSpv};
        const size_t size[kPipes] = {sizeof(kSnapSpv), sizeof(kScatterSpv), sizeof(kGatherSpv)};
        for (uint32_t i = 0; i < kPipes && ok; ++i) {
            VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            smci.codeSize = size[i];
            smci.pCode = code[i];
            ok = vkCreateShaderModule(dev, &smci, nullptr, &sm[i]) == VK_SUCCESS;
        }
    }
    if (ok) {
        VkComputePipelineCreateInfo cpci[kPipes]{};
        for (uint32_t i = 0; i < kPipes; ++i) {
            cpci[i].sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            cpci[i].stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_COMPUTE_BIT,
                             sm[i], "main", nullptr};
            cpci[i].layout = g_layout;
        }
        ok = vkCreateComputePipelines(dev, g_vk->pipeline_cache(), kPipes, cpci, nullptr, g_pipe) == VK_SUCCESS;
    }
    for (VkShaderModule m : sm) {
        if (m != VK_NULL_HANDLE) vkDestroyShaderModule(dev, m, nullptr);
    }
    if (ok) {
        const VkDescriptorPoolSize ps[2] = {{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4 * kPipes * kSetRing},
                                            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 4 * kPipes * kSetRing}};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
        dpci.maxSets = kPipes * kSetRing;
        dpci.poolSizeCount = 2;
        dpci.pPoolSizes = ps;
        ok = vkCreateDescriptorPool(dev, &dpci, nullptr, &g_pool) == VK_SUCCESS;
    }
    for (uint32_t i = 0; i < kPipes && ok; ++i) {
        VkDescriptorSetLayout layouts[kSetRing];
        for (VkDescriptorSetLayout& l : layouts) l = g_dsl;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr, g_pool, kSetRing, layouts};
        ok = vkAllocateDescriptorSets(dev, &dsai, g_sets[i]) == VK_SUCCESS;
    }
    if (!ok) {
        CYP_LOGE(kTag, "Game frame generation: Vulkan pipeline setup of the snapshot / motion-vector passes failed");
        return false;
    }
    g_failed = false;
    g_ready = true;
    CYP_LOGI(kTag, "Game frame generation: depth / motion snapshot and motion-vector (scatter + gather) pipelines ready");
    return true;
}

// The next descriptor set of pipeline `p` with `n` bindings written (the ones its shader uses).
VkDescriptorSet write_set(Pipe p, const uint32_t* binding, const VkDescriptorImageInfo* ii, uint32_t n) {
    VkDescriptorSet set = g_sets[p][g_set_next[p].fetch_add(1, std::memory_order_relaxed) % kSetRing];
    VkWriteDescriptorSet wr[8]{};
    for (uint32_t i = 0; i < n && i < 8; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = set;
        wr[i].dstBinding = binding[i];
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = binding[i] < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        wr[i].pImageInfo = &ii[i];
    }
    vkUpdateDescriptorSets(g_vk->device(), std::min(n, 8u), wr, 0, nullptr);
    return set;
}

void dispatch(VkCommandBuffer cmd, Pipe p, VkDescriptorSet set, const Push& pc, uint32_t w, uint32_t h) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_pipe[p]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, g_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (w + 7) / 8, (h + 7) / 8, 1);
}

// An image of ours goes once the command buffers submitted so far are done (the runtime's deferred release).
void release_image(vk::VkAllocatedImage& img, VkImageView extra_view) {
    if (img.image == VK_NULL_HANDLE) return;
    DeferredRelease d;
    d.ticket = make_retire_ticket();
    d.image = img.image;
    d.owner.memory = img.memory;
    d.owner.alloc_bytes = img.alloc_bytes;
    if (img.view != VK_NULL_HANDLE) d.owner.views.push_back(img.view);
    if (extra_view != VK_NULL_HANDLE) d.owner.views.push_back(extra_view);
    {
        std::lock_guard lock(g_release_mtx);
        g_releases.push_back(std::move(d));
    }
    img = {};
}

// An image of ours (layout UNDEFINED) and, unless array_view is null, a 2D-array view of it for the shaders.
bool make_image(uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage, vk::VkAllocatedImage& img,
                VkImageView* array_view, const char* what) {
    if (!g_vk->create_image(w, h, 1, 1, fmt, usage, VK_IMAGE_ASPECT_COLOR_BIT, img)) {
        CYP_LOGE(kTag, "Game frame generation: %s image %ux%u (VkFormat %d) creation failed", what, w, h,
                 static_cast<int>(fmt));
        img = {};
        return false;
    }
    img.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (array_view) {
        *array_view = create_2d_array_view(img.image, fmt, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
        if (*array_view == VK_NULL_HANDLE) {
            CYP_LOGE(kTag, "Game frame generation: %s view creation failed", what);
            release_image(img, VK_NULL_HANDLE);
            return false;
        }
    }
    return true;
}

}  // namespace fgen

namespace fg_snap {

// Images replaced by larger ones go to the deferred release four frames later (caller holds g_mtx).
void bury_locked(vk::VkAllocatedImage& img, VkImageView& view) {
    if (img.image != VK_NULL_HANDLE) g_retired.push_back({img, view, g_epoch.load(std::memory_order_relaxed)});
    img = {};
    view = VK_NULL_HANDLE;
}

void sweep_locked() {
    const uint64_t e = g_epoch.load(std::memory_order_relaxed);
    for (size_t i = 0; i < g_retired.size();) {
        if (g_retired[i].epoch + 4 <= e) {
            fgen::release_image(g_retired[i].img, g_retired[i].view);
            g_retired[i] = g_retired.back();
            g_retired.pop_back();
        } else {
            ++i;
        }
    }
}

// The ring slot's images, at least w x h (grow only: dynamic resolution changes the content, not the textures).
bool ensure_slot_locked(Slot& s, uint32_t w, uint32_t h) {
    if (s.depth.image != VK_NULL_HANDLE && s.mv.image != VK_NULL_HANDLE && s.w >= w && s.h >= h) return true;
    const uint32_t nw = std::max(w, s.w), nh = std::max(h, s.h);
    bury_locked(s.depth, s.depth_view);
    bury_locked(s.mv, s.mv_view);
    s.w = s.h = 0;
    s.seq = 0;
    const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!fgen::make_image(nw, nh, VK_FORMAT_R32_SFLOAT, u, s.depth, &s.depth_view, "depth snapshot")) return false;
    if (!fgen::make_image(nw, nh, VK_FORMAT_R32_UINT, u, s.mv, &s.mv_view, "motion snapshot")) {
        bury_locked(s.depth, s.depth_view);
        return false;
    }
    s.w = nw;
    s.h = nh;
    CYP_LOGI(kTag, "Game frame generation: depth / motion snapshot images %ux%u (ring of %d)", nw, nh, kRing);
    return true;
}

// Copies `depth` (and `motion`) into the next ring slot, in `cb` (caller holds g_mtx and no RecGuard).
// mx / my: motion value -> content UV.
bool record_locked(CypMTLCommandBuffer* cb, CypMTLTexture* depth, CypMTLTexture* motion, uint32_t cw, uint32_t ch,
                   float mx, float my, bool reversed, const void* owner, uint64_t index) {
    static std::atomic<uint32_t> s_err{0};
    auto fail = [&](const char* why) {
        game_fg::g_snap_failed.fetch_add(1, std::memory_order_relaxed);
        if (s_err.fetch_add(1, std::memory_order_relaxed) < 8) {
            CYP_LOGW(kTag, "Game frame generation: no depth / motion snapshot (%s): the live textures are read", why);
        }
        return false;
    };
    if (!cb || cb->cmd == VK_NULL_HANDLE) return fail("no command buffer");
    if (!depth || depth->array_view == VK_NULL_HANDLE || depth->width == 0 || depth->height == 0) {
        return fail("the depth texture has no sampling view");
    }
    const bool has_mv = motion && motion != depth && motion->array_view != VK_NULL_HANDLE && motion->width > 0 &&
                        motion->height > 0;
    if (!fgen::ensure()) return fail("pipelines unavailable");
    sweep_locked();
    const uint32_t dw = static_cast<uint32_t>(depth->width), dh = static_cast<uint32_t>(depth->height);
    cw = std::clamp<uint32_t>(cw, 1, dw);
    ch = std::clamp<uint32_t>(ch, 1, dh);
    Slot& s = g_ring[(g_seq + 1) % kRing];
    if (!ensure_slot_locked(s, cw, ch)) return fail("snapshot images unavailable");

    fgen::Push pc;
    pc.p[0] = static_cast<float>(cw);
    pc.p[1] = static_cast<float>(ch);
    pc.p[2] = has_mv ? static_cast<float>(motion->width) / static_cast<float>(dw) : 1.0f;
    pc.p[3] = has_mv ? static_cast<float>(motion->height) / static_cast<float>(dh) : 1.0f;
    pc.p[4] = mx;
    pc.p[5] = my;
    pc.p[6] = has_mv ? 1.0f : 0.0f;
    CypMTLTexture* mtex = has_mv ? motion : depth;
    const uint32_t bind[4] = {0, 1, 4, 5};
    const VkDescriptorImageInfo ii[4] = {
        {g_fi_nearest, depth->array_view, tex_home_layout(depth)},
        {g_fi_nearest, mtex->array_view, tex_home_layout(mtex)},
        {VK_NULL_HANDLE, s.depth_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, s.mv_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    const VkDescriptorSet set = fgen::write_set(fgen::kSnap, bind, ii, 4);
    {
        RecGuard rg(cb);
        flush_compute_writes_locked(cb);
        VkCommandBuffer cmd = cb->cmd;
        interp_to_home(cmd, depth);
        if (has_mv) interp_to_home(cmd, motion);
        // The slot's old contents go (the interpolator three frames ago read them last); the frame's depth / motion
        // writes before the reads.
        VkImageMemoryBarrier ib[2]{};
        vk::VkAllocatedImage* imgs[2] = {&s.depth, &s.mv};
        for (int i = 0; i < 2; ++i) {
            ib[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            ib[i].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            ib[i].dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            ib[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            ib[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
            ib[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            ib[i].image = imgs[i]->image;
            ib[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            imgs[i]->current_layout = VK_IMAGE_LAYOUT_GENERAL;
        }
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(cmd,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                 VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 2, ib);
        fgen::dispatch(cmd, fgen::kSnap, set, pc, cw, ch);
        cb->compute_desc_bound = false;
        cenc_finish_dispatch(cmd);
    }
    s.cw = cw;
    s.ch = ch;
    s.has_mv = has_mv;
    s.reversed = reversed;
    s.seq = ++g_seq;
    s.epoch = g_epoch.load(std::memory_order_relaxed);
    s.taken_ns = mono_now_ns();
    s.owner = owner;
    s.index = index;
    game_fg::g_snap_taken.fetch_add(1, std::memory_order_relaxed);
    if (has_mv) game_fg::g_snap_taken_mv.fetch_add(1, std::memory_order_relaxed);
    return true;
}

void from_scaler(const CypMTLFXScaler* s, CypMTLCommandBuffer* cb) {
    if (!s || !s->temporal || !s->depth || !active()) return;
    const uint32_t dw = static_cast<uint32_t>(s->depth->width), dh = static_cast<uint32_t>(s->depth->height);
    const uint32_t cw = static_cast<uint32_t>(s->content_w ? s->content_w : (s->desc.in_w ? s->desc.in_w : dw));
    const uint32_t ch = static_cast<uint32_t>(s->content_h ? s->content_h : (s->desc.in_h ? s->desc.in_h : dh));
    // The upscaler's convention (mtlfx_upscale.comp): previous position = (pixel + motion * motionVectorScale) /
    // content size, so motion * scale / content is the offset in content UV.
    const float mx = cw ? s->mv_scale_x / static_cast<float>(cw) : 0.0f;
    const float my = ch ? s->mv_scale_y / static_cast<float>(ch) : 0.0f;
    std::lock_guard lk(g_mtx);
    // s->encodes: the number this encode gets (counted after the snapshot, metal_runtime_mtlfx.inl encode).
    if (record_locked(cb, s->depth, s->motion, cw, ch, mx, my, s->depth_reversed, s, s->encodes)) {
        g_scaler_ns = mono_now_ns();
    }
}

// A render pass writes `color` (render thread, no RecGuard held).
void tag_color(CypMTLCommandBuffer* cb, VkImage color) {
    const int64_t now = mono_now_ns();
    const uint64_t epoch = g_epoch.load(std::memory_order_relaxed);
    std::lock_guard lk(g_mtx);
    Tag* t = nullptr;
    for (Tag& x : g_tags) {
        if (x.color == color) t = &x;
    }
    if (!t) {
        t = &g_tags[0];
        for (Tag& x : g_tags) {
            if (x.color == VK_NULL_HANDLE || x.epoch < t->epoch) t = &x;
        }
        *t = Tag{};
        t->color = color;
    }
    if (g_scaler_ns != 0 && now - g_scaler_ns < 250'000'000) {
        // The upscaler gave this frame's snapshot: the colour belongs to it.
        t->seq = g_seq;
        t->epoch = epoch;
        return;
    }
    // No upscaler: a snapshot of the interpolator's depth, once per frame and colour.
    if (t->seq != 0 && t->epoch == epoch) return;
    if (!g_fi_depth) return;
    if (record_locked(cb, g_fi_depth, nullptr, static_cast<uint32_t>(g_fi_depth->width),
                      static_cast<uint32_t>(g_fi_depth->height), 0.0f, 0.0f, g_fi_reversed, nullptr, 0)) {
        t->seq = g_seq;
        t->epoch = epoch;
    }
}

// The interpolator's encode (present thread), before anything else of the frame generation.
void register_interp(const CypMTLFXFrameInterpolator* f) {
    g_watch[0].store(f->color ? reinterpret_cast<uint64_t>(f->color->vk_img.image) : 0, std::memory_order_relaxed);
    g_watch[1].store(f->prev_color ? reinterpret_cast<uint64_t>(f->prev_color->vk_img.image) : 0,
                     std::memory_order_relaxed);
    g_on.store(true, std::memory_order_relaxed);
    g_epoch.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard lk(g_mtx);
    hold(g_fi_depth, f->depth && f->depth->array_view != VK_NULL_HANDLE ? f->depth : nullptr);
    g_fi_reversed = f->depth_reversed;
}

struct View {
    VkImageView depth = VK_NULL_HANDLE, mv = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0, cw = 0, ch = 0;
    bool has_mv = false, reversed = true;
    bool tagged = false;  // the snapshot of the interpolator's own frame (else the newest one)
    uint64_t index = 0;   // its scaler encode
};

void fill(const Slot& s, View& v) {
    v.depth = s.depth_view;
    v.mv = s.mv_view;
    v.w = s.w;
    v.h = s.h;
    v.cw = s.cw;
    v.ch = s.ch;
    v.has_mv = s.has_mv;
    v.reversed = s.reversed;
    v.index = s.index;
}

// The snapshot for interpolator encode `n` of `f` with colour `color` (present thread); False when there is none from
// the last 250 ms. alt (may be null): the snapshot of the other pairing (scaler encode n + 1 - offset), for the check in
// the scatter; alt->has_mv stays false when there is none.
bool lookup(const CypMTLFXFrameInterpolator* f, uint64_t n, VkImage color, View& v, View* alt) {
    const int64_t now = mono_now_ns();
    std::lock_guard lk(g_mtx);
    auto fresh = [now](const Slot& s) { return s.seq != 0 && now - s.taken_ns <= 250'000'000; };
    const Slot* found = nullptr;
    bool own = false;
    const CypMTLFXScaler* sc = f->desc.scaler;
    if (sc && sc->temporal) {
        const int off = game_fg::g_pair_offset.load(std::memory_order_relaxed);
        const uint64_t want = n + static_cast<uint64_t>(off);
        const uint64_t other = n + static_cast<uint64_t>(off == 0 ? 1 : 0);
        for (const Slot& s : g_ring) {
            if (!fresh(s) || s.owner != sc) continue;
            if (s.index == want) found = &s;
            if (alt && s.index == other && s.has_mv) fill(s, *alt);
        }
        own = found != nullptr;
    } else {
        for (const Tag& t : g_tags) {
            if (t.color != color || t.seq == 0) continue;
            const Slot& s = g_ring[t.seq % kRing];
            if (s.seq == t.seq && fresh(s)) {
                found = &s;
                own = true;
            }
            break;
        }
    }
    if (!found && g_seq != 0 && g_ring[g_seq % kRing].seq == g_seq) found = &g_ring[g_seq % kRing];
    if (!found || !fresh(*found)) return false;
    fill(*found, v);
    v.tagged = own;
    (own ? game_fg::g_snap_hit : game_fg::g_snap_miss).fetch_add(1, std::memory_order_relaxed);
    return true;
}

}  // namespace fg_snap

// --- Extrapolation from the next frame's camera (0.1.203) -------------------------------------------------------------
// Reported for 0.1.162-0.1.202 with extrapolation on: "when you move the camera and stop, the camera jerks back for a
// frame". The extrapolated frame continued the camera's last step (look_follow cut it only on a released stick, and too
// late: the game has turned a frame further by then); when the camera stopped, the next real frame was behind it.
// The next frame's camera is known at the next interpolator encode, and that comes before the GPU runs this frame's
// generated frame in most frames: log 194215 (0.1.18x, extrapolation) has the next encode 34-59 ms after this one and
// this frame's real present finished 45-63 ms after it - the generated frame's pass runs just before that, behind the
// frame's own rendering. So that pass reads its camera from a slot of a host-visible buffer (by its device address)
// and waits on the GPU, right before the pass, for an event the host sets once the slot holds the final camera:
//   * at the next encode (finish): the camera between this frame's and the next frame's, at the time the generated
//     frame is shown (game_fg::extrapolation_fraction of the next frame's time step) - no guess left; a cut -> this
//     frame's own camera;
//   * when the GPU got to the wait first (an event the GPU sets right before it), after kGraceNs: the predicted camera
//     the slot was filled with at the encode (the behaviour before 0.1.203) - the GPU never idles longer than that;
//   * kDeadlineNs after the encode at the latest (the game stopped calling the interpolator: menu, loading).
// A third event, set by the GPU after the pass, tells the host the slot can be reused. The thread cyp-fg-late watches
// the slots that wait. Vulkan allows vkCmdWaitEvents on an event that vkSetEvent sets after the submission, outside a
// render pass (the interpolator's passes are compute).
namespace fg_late {

constexpr uint32_t kSlots = 8;
constexpr VkDeviceSize kSlotBytes = 256;
constexpr int64_t kGraceNs = 2'000'000;
constexpr int64_t kDeadlineNs = 150'000'000;

// A slot as the shaders read it (std430; mtlfx_interpolate.comp reads cur_to_target only).
struct Params {
    float cur_to_target[16];  // current NDC + depth -> clip of the camera the generated frame is seen from
    float cur_to_prev[16];    // current NDC + depth -> clip of the previous camera (the scatter's camera motion)
    float p[4];               // own-motion factor of the scatter, near plane, near-field distance (m), unused
    float q[4];               // x 1 = check only (interpolation, 0.1.205), y 1 = the other pairing's snapshot is bound,
                              // zw its content size
    // The scatter's check of the game's motion vectors on sampled still pixels (atomics): the paired snapshot's agree
    // with the camera's motion / with the opposite sign / of samples; the other pairing's agree / of samples; samples
    // where only the paired one agrees / only the other one.
    uint32_t agree, flipped, samples, alt_agree, alt_samples, only_cur, only_alt;
};
static_assert(sizeof(Params) == 188 && sizeof(Params) <= kSlotBytes, "slot layout must match the shaders");

enum Kind { kExact, kGpu, kDeadline, kLost };
// kWait: extrapolation, the pass waits for the slot's camera; kCheck: interpolation, the slot only carries the
// camera's motion to the scatter's check of the snapshot pairing (no wait, no events but `done`).
enum Mode { kWait, kCheck };

struct Slot {
    VkEvent reached = VK_NULL_HANDLE, go = VK_NULL_HANDLE, done = VK_NULL_HANDLE;
    bool used = false;      // a wait on it was recorded; free again once `done` is seen set
    bool pending = false;   // armed: waiting for the next frame's camera
    bool released = false;  // `go` set
    const void* interp = nullptr;  // the interpolator of the frame
    float wv[16]{}, vc[16]{};      // that frame's camera
    int64_t encode_ns = 0, reached_ns = 0;
    int pair_offset = 0;           // game_fg::g_pair_offset when the slot was filled (its check's "paired")
};

// Guards everything below. Never taken under a RecGuard (record_wait / record_done read only the event handles, which
// change only in ensure_locked on the same present thread).
std::mutex g_mtx;
std::condition_variable g_cv;
VkDevice g_dev = VK_NULL_HANDLE;
bool g_ready = false, g_failed = false, g_thread = false;
vk::VkAllocatedBuffer g_buf{};
Slot g_slots[kSlots];
uint32_t g_next = 0;

CYP_NO_THREAD_SAFETY_ANALYSIS Params* mem(uint32_t s) {
    return reinterpret_cast<Params*>(static_cast<uint8_t*>(g_buf.mapped) + s * kSlotBytes);
}

CYP_NO_THREAD_SAFETY_ANALYSIS void release_locked(Slot& s, Kind k, int64_t now) {
    vkSetEvent(g_dev, s.go);
    s.released = true;
    s.pending = false;
    switch (k) {
        case kExact: game_fg::g_late_exact.fetch_add(1, std::memory_order_relaxed); break;
        case kGpu: game_fg::g_late_gpu.fetch_add(1, std::memory_order_relaxed); break;
        case kDeadline: game_fg::g_late_deadline.fetch_add(1, std::memory_order_relaxed); break;
        case kLost: game_fg::g_late_lost.fetch_add(1, std::memory_order_relaxed); break;
    }
    if (s.reached_ns > 0 && now > s.reached_ns) {
        game_fg::g_late_stall_ns.fetch_add(static_cast<uint64_t>(now - s.reached_ns), std::memory_order_relaxed);
        game_fg::g_late_stalls.fetch_add(1, std::memory_order_relaxed);
    }
}

CYP_NO_THREAD_SAFETY_ANALYSIS void thread_main() {
    pthread_setname_np(pthread_self(), "cyp-fg-late");
    std::unique_lock lk(g_mtx);
    for (;;) {
        bool waiting = false;
        const int64_t now = mono_now_ns();
        for (Slot& s : g_slots) {
            if (!s.pending) continue;
            if (now - s.encode_ns > kDeadlineNs) {
                release_locked(s, kDeadline, now);
                continue;
            }
            if (s.reached_ns == 0 && vkGetEventStatus(g_dev, s.reached) == VK_EVENT_SET) s.reached_ns = now;
            if (s.reached_ns > 0 && now - s.reached_ns >= kGraceNs) {
                release_locked(s, kGpu, now);
                continue;
            }
            waiting = true;
        }
        // Polled while a slot waits (the GPU's arrival is only seen by polling its event).
        if (waiting) {
            g_cv.wait_for(lk, std::chrono::milliseconds(1));
        } else {
            g_cv.wait(lk);
        }
    }
}

// The buffer, the events and the thread, once per device. False: no late camera (frames use the predicted one).
CYP_NO_THREAD_SAFETY_ANALYSIS bool ensure_locked() {
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return false;
    VkDevice dev = g_vk->device();
    if (g_dev != dev) {
        g_dev = dev;
        g_ready = g_failed = false;
        g_buf = {};
        for (Slot& s : g_slots) s = Slot{};
    }
    if (g_ready) return true;
    if (g_failed) return false;
    g_failed = true;
    if (!g_vk->create_buffer(kSlots * kSlotBytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, g_buf) ||
        !g_buf.mapped || g_buf.device_address == 0) {
        CYP_LOGE(kTag, "Game frame generation: late camera buffer unavailable (host-visible memory or device address); "
                 "extrapolated frames keep the predicted camera");
        return false;
    }
    std::memset(g_buf.mapped, 0, kSlots * kSlotBytes);
    for (Slot& s : g_slots) {
        for (VkEvent* e : {&s.reached, &s.go, &s.done}) {
            VkEventCreateInfo eci{VK_STRUCTURE_TYPE_EVENT_CREATE_INFO};
            if (vkCreateEvent(dev, &eci, nullptr, e) != VK_SUCCESS) {
                CYP_LOGE(kTag, "Game frame generation: vkCreateEvent failed; extrapolated frames keep the predicted "
                         "camera");
                return false;
            }
        }
    }
    if (!g_thread) {
        g_thread = true;
        std::thread(thread_main).detach();
    }
    g_failed = false;
    g_ready = true;
    CYP_LOGI(kTag, "Game frame generation: parameter slots ready - extrapolated frames take the next frame's camera when "
             "it comes before the GPU runs them, the motion-vector scatter checks the snapshot pairing (%u slots, GPU "
             "wait at most %.1f ms, deadline %.0f ms)", kSlots,
             static_cast<double>(kGraceNs) / 1e6, static_cast<double>(kDeadlineNs) / 1e6);
    return true;
}

// The pairing check of the slots harvested since the last decision: samples won by pairing offset 0 / 1 (only that
// pairing's motion vector agreed with the camera's motion).
uint64_t g_pair_win[2]{};

// A finished slot's check results into the statistics; switches the snapshot pairing when the other one has won
// clearly more of the samples where only one fits (caller holds g_mtx). A steady turn fits both and decides nothing.
CYP_NO_THREAD_SAFETY_ANALYSIS void harvest_locked(const Slot& s, const Params* m) {
    game_fg::g_mv_agree.fetch_add(m->agree, std::memory_order_relaxed);
    game_fg::g_mv_flipped.fetch_add(m->flipped, std::memory_order_relaxed);
    game_fg::g_mv_samples.fetch_add(m->samples, std::memory_order_relaxed);
    game_fg::g_pair_alt_agree.fetch_add(m->alt_agree, std::memory_order_relaxed);
    game_fg::g_pair_alt_samples.fetch_add(m->alt_samples, std::memory_order_relaxed);
    game_fg::g_pair_only_cur.fetch_add(m->only_cur, std::memory_order_relaxed);
    game_fg::g_pair_only_alt.fetch_add(m->only_alt, std::memory_order_relaxed);
    const int own = s.pair_offset != 0 ? 1 : 0;
    g_pair_win[own] += m->only_cur;
    g_pair_win[1 - own] += m->only_alt;
    constexpr uint64_t kEnough = 2000;  // a few camera starts / stops
    const uint64_t total = g_pair_win[0] + g_pair_win[1];
    if (total < kEnough) return;
    const int cur = game_fg::g_pair_offset.load(std::memory_order_relaxed) != 0 ? 1 : 0;
    const double r_alt = static_cast<double>(g_pair_win[1 - cur]) / static_cast<double>(total);
    if (r_alt > 0.7) {
        game_fg::g_pair_offset.store(1 - cur, std::memory_order_relaxed);
        game_fg::g_pair_switches.fetch_add(1, std::memory_order_relaxed);
        CYP_LOGW(kTag, "Game frame generation: depth / motion snapshot pairing switched to interpolator encode n <-> "
                 "scaler encode n+%d: of %llu sampled still pixels where only one pairing's motion vector agrees with "
                 "the camera's motion, it won %.0f %%", 1 - cur, static_cast<unsigned long long>(total), r_alt * 100.0);
    }
    g_pair_win[0] = g_pair_win[1] = 0;
}

// A free slot filled with the predicted parameters, or -1 (no late camera for this frame). kCheck: the slot only
// carries cur_to_prev and the snapshot check (alt_cw / alt_ch: content of the other pairing's snapshot, 0 = none bound).
int acquire(const float* cur_to_target, const float* cur_to_prev, float own, float near_plane, float near_field_m,
            Mode mode = kWait, uint32_t alt_cw = 0, uint32_t alt_ch = 0) {
    std::lock_guard lk(g_mtx);
    if (!ensure_locked()) return -1;
    for (uint32_t i = 0; i < kSlots; ++i) {
        const uint32_t idx = (g_next + i) % kSlots;
        Slot& s = g_slots[idx];
        if (s.used) {
            if (!s.released || vkGetEventStatus(g_dev, s.done) != VK_EVENT_SET) continue;
            harvest_locked(s, mem(idx));
        }
        vkResetEvent(g_dev, s.reached);
        vkResetEvent(g_dev, s.go);
        vkResetEvent(g_dev, s.done);
        // kCheck: nothing waits for a camera - `go` is set now (the recorded wait passes at once), and the slot is free
        // again once the GPU set `done`.
        if (mode == kCheck) vkSetEvent(g_dev, s.go);
        s = Slot{s.reached, s.go, s.done};
        s.used = true;
        s.released = mode == kCheck;
        s.pair_offset = game_fg::g_pair_offset.load(std::memory_order_relaxed);
        Params* m = mem(idx);
        std::memcpy(m->cur_to_target, cur_to_target, sizeof(m->cur_to_target));
        std::memcpy(m->cur_to_prev, cur_to_prev, sizeof(m->cur_to_prev));
        m->p[0] = own;
        m->p[1] = near_plane;
        m->p[2] = near_field_m;
        m->p[3] = 0.0f;
        m->q[0] = mode == kCheck ? 1.0f : 0.0f;
        m->q[1] = alt_cw && alt_ch ? 1.0f : 0.0f;
        m->q[2] = static_cast<float>(alt_cw);
        m->q[3] = static_cast<float>(alt_ch);
        m->agree = m->flipped = m->samples = m->alt_agree = m->alt_samples = m->only_cur = m->only_alt = 0;
        g_next = idx + 1;
        return static_cast<int>(idx);
    }
    if (mode == kWait) game_fg::g_late_noslot.fetch_add(1, std::memory_order_relaxed);
    return -1;
}

// The slot's device address as two uint32 in float bits (the shaders' uvec2: low, high).
CYP_NO_THREAD_SAFETY_ANALYSIS void address_bits(int slot, float* lo_hi) {
    const uint64_t a = g_buf.device_address + static_cast<uint64_t>(slot) * kSlotBytes;
    const uint32_t w[2] = {static_cast<uint32_t>(a), static_cast<uint32_t>(a >> 32)};
    std::memcpy(lo_hi, w, sizeof(w));
}

// Right before the pass that reads the slot: "reached" for the host, then the wait for "go".
CYP_NO_THREAD_SAFETY_ANALYSIS void record_wait(VkCommandBuffer cmd, int slot) {
    const Slot& s = g_slots[slot];
    vkCmdSetEvent(cmd, s.reached, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdWaitEvents(cmd, 1, &s.go, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 1, &mb, 0, nullptr, 0,
                    nullptr);
}

// Right after it: the slot's writes (diagnostics) to the host, and "done".
CYP_NO_THREAD_SAFETY_ANALYSIS void record_done(VkCommandBuffer cmd, int slot) {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &mb, 0, nullptr, 0,
                         nullptr);
    vkCmdSetEvent(cmd, g_slots[slot].done, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
}

// The slot was not recorded after all (the pass did not run).
void cancel(int slot) {
    if (slot < 0) return;
    std::lock_guard lk(g_mtx);
    g_slots[slot].used = false;
}

// The pass was recorded: the slot waits for the next frame's camera. Any other slot still waiting is let go first
// (the frame before was skipped).
void arm(int slot, const void* interp, const float* wv, const float* vc, int64_t now) {
    std::lock_guard lk(g_mtx);
    for (Slot& s : g_slots) {
        if (s.pending) release_locked(s, kLost, now);
    }
    Slot& s = g_slots[slot];
    s.pending = true;
    s.interp = interp;
    std::memcpy(s.wv, wv, sizeof(s.wv));
    std::memcpy(s.vc, vc, sizeof(s.vc));
    s.encode_ns = now;
    s.reached_ns = 0;
    g_cv.notify_all();
}

// The next encode of the interpolator: the waiting slot gets the camera between its frame and this one (has_cam:
// this frame has matrices and continues the last one), else keeps the predicted one.
void finish(const void* interp, bool has_cam, const float* wv, const float* vc, float game_dt_s) {
    std::lock_guard lk(g_mtx);
    const int64_t now = mono_now_ns();
    for (uint32_t i = 0; i < kSlots; ++i) {
        Slot& s = g_slots[i];
        if (!s.pending) continue;
        if (s.interp != interp || !has_cam) {
            release_locked(s, kLost, now);
            continue;
        }
        // Interpolation from the slot's frame ("current", its pixels) towards this one ("previous"), `a` of the way:
        // the time the generated frame is shown after its real frame over the time to this frame's real one.
        const double a = game_fg::extrapolation_fraction(game_dt_s);
        CameraWarp w;
        Params* m = mem(i);
        if (camera_warp_m(s.wv, s.vc, wv, vc, w, /*extrapolate=*/false, /*ahead (back towards "previous")=*/a, a)) {
            std::memcpy(m->cur_to_target, w.cur_to_mid, sizeof(m->cur_to_target));
        } else {
            // A cut (or odd matrices) between the two: the frame's own camera, no warp.
            for (int k = 0; k < 16; ++k) m->cur_to_target[k] = k % 5 == 0 ? 1.0f : 0.0f;
        }
        release_locked(s, kExact, now);
    }
}

}  // namespace fg_late

// Where the reprojection reads depth: a snapshot (R32F, GENERAL) or the game's live texture.
struct DepthSrc {
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    CypMTLTexture* live = nullptr;  // the game's texture (brought to its home layout first); null for a snapshot
    float uv_scale[2] = {1.0f, 1.0f};  // content region / texture size (the content sits top-left)
};

DepthSrc depth_source(const CypMTLFXFrameInterpolator* f, const fg_snap::View* sv) {
    DepthSrc d;
    if (sv && sv->depth != VK_NULL_HANDLE && sv->w && sv->h) {
        d.view = sv->depth;
        d.layout = VK_IMAGE_LAYOUT_GENERAL;
        d.uv_scale[0] = static_cast<float>(sv->cw) / static_cast<float>(sv->w);
        d.uv_scale[1] = static_cast<float>(sv->ch) / static_cast<float>(sv->h);
        return d;
    }
    CypMTLTexture* t = f->depth;
    if (!t || t->array_view == VK_NULL_HANDLE) return d;
    d.view = t->array_view;
    d.layout = tex_home_layout(t);
    d.live = t;
    // With the MetalFX upscaler the depth is its render-size input: dynamic resolution renders into its top-left.
    const CypMTLFXScaler* s = f->desc.scaler;
    if (s && s->depth == t && t->width && t->height) {
        const uint64_t cw = s->content_w ? s->content_w : (s->desc.in_w ? s->desc.in_w : t->width);
        const uint64_t ch = s->content_h ? s->content_h : (s->desc.in_h ? s->desc.in_h : t->height);
        d.uv_scale[0] = std::clamp(static_cast<float>(cw) / static_cast<float>(t->width), 0.01f, 1.0f);
        d.uv_scale[1] = std::clamp(static_cast<float>(ch) / static_cast<float>(t->height), 0.01f, 1.0f);
    }
    return d;
}

// --- The previous frame's colour of interpolation (0.1.205) ----------------------------------------------------------
// The game hands the interpolator its previous HUD-free colour texture, one of two it alternates between - the one the
// NEXT frame renders into. On a Mac the game's event waits keep that write behind the interpolator; the runtime runs
// command buffers in commit order and does not hold them back for those waits (EVENT ORDER lines), and the render
// thread is a frame ahead (log 213434), so the texture can already hold the next frame when the interpolator reads it.
// So every encode copies its current colour into one of two images of ours, and the next encode of the same
// interpolator reads that copy as its previous frame. Present thread only.
namespace fg_hist {
vk::VkAllocatedImage g_img[2]{};
VkImageView g_view[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
uint32_t g_w = 0, g_h = 0;
VkFormat g_fmt = VK_FORMAT_UNDEFINED;
uint64_t g_interp = 0;                              // interpolator id of the copies
uint64_t g_encode[2] = {~0ULL, ~0ULL};              // which of its encodes each copy holds

uint32_t width(const CypMTLTexture* t) { return std::max(1u, t->vk_img.width >> t->view_base_mip); }
uint32_t height(const CypMTLTexture* t) { return std::max(1u, t->vk_img.height >> t->view_base_mip); }

// Copies encode n's colour (recorded into cb after the generator; no RecGuard held).
void remember(const CypMTLFXFrameInterpolator* f, CypMTLCommandBuffer* cb, uint64_t n) {
    CypMTLTexture* cur = f->color;
    if (!cur || cur->vk_img.image == VK_NULL_HANDLE || cur->tbuf_vk != VK_NULL_HANDLE) return;
    const uint32_t w = width(cur), h = height(cur);
    const VkFormat fmt = cur->vk_img.format;
    if (g_img[0].image == VK_NULL_HANDLE || g_w != w || g_h != h || g_fmt != fmt) {
        std::lock_guard lk(fg_snap::g_mtx);  // the retired-image list
        for (int i = 0; i < 2; ++i) fg_snap::bury_locked(g_img[i], g_view[i]);
        g_w = g_h = 0;
        g_encode[0] = g_encode[1] = ~0ULL;
        const VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        for (int i = 0; i < 2; ++i) {
            if (!fgen::make_image(w, h, fmt, u, g_img[i], &g_view[i], "previous colour")) {
                for (int j = 0; j < 2; ++j) fg_snap::bury_locked(g_img[j], g_view[j]);
                return;
            }
        }
        g_w = w;
        g_h = h;
        g_fmt = fmt;
    }
    const uint32_t i = static_cast<uint32_t>(n & 1);
    RecGuard rg(cb);
    flush_compute_writes_locked(cb);
    VkCommandBuffer cmd = cb->cmd;
    interp_to_home(cmd, cur);
    const VkImageLayout home = layout_now(cur->vk_img);
    cmd_transition_image(cmd, cur->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, cur->vk_img.mip_levels,
                         cur->vk_img.array_layers, home, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    // The copy two encodes ago was last read by a generator pass; its contents go.
    VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    ib.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ib.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = g_img[i].image;
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &ib);
    VkImageCopy ic{};
    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, cur->view_base_mip, cur->view_base_layer, 1};
    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    ic.extent = {w, h, 1};
    vkCmdCopyImage(cmd, cur->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g_img[i].image,
                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
    ib.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    ib.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0,
                         nullptr, 1, &ib);
    cmd_transition_image(cmd, cur->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, cur->vk_img.mip_levels,
                         cur->vk_img.array_layers, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, home);
    g_img[i].current_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    g_encode[i] = n;
    g_interp = f->id;
}
}  // namespace fg_hist

// The previous colour an interpolating generator reads.
struct PrevSrc {
    VkImageView view = VK_NULL_HANDLE;  // null: none
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkImage image = VK_NULL_HANDLE;
    CypMTLTexture* tex = nullptr;  // the game's texture (brought to its home layout first); null for our copy
    bool own = false;
};

// Our copy of encode n - 1's colour when there is one of the same size and format, else the game's texture.
PrevSrc prev_source(const CypMTLFXFrameInterpolator* f, uint64_t n, bool reset) {
    PrevSrc p;
    const CypMTLTexture* cur = f->color;
    const uint32_t i = static_cast<uint32_t>((n - 1) & 1);
    if (!reset && n > 0 && cur && fg_hist::g_interp == f->id && fg_hist::g_encode[i] == n - 1 &&
        fg_hist::g_w == fg_hist::width(cur) && fg_hist::g_h == fg_hist::height(cur) &&
        fg_hist::g_fmt == cur->vk_img.format && fg_hist::g_view[i] != VK_NULL_HANDLE) {
        p.view = fg_hist::g_view[i];
        p.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        p.image = fg_hist::g_img[i].image;
        p.own = true;
        return p;
    }
    CypMTLTexture* t = f->prev_color;
    if (!t || t->array_view == VK_NULL_HANDLE || t == cur) return p;
    p.view = t->array_view;
    p.layout = tex_home_layout(t);
    p.image = t->vk_img.image;
    p.tex = t;
    return p;
}

// --- Generator 2: the game's motion vectors (shaders/mtlfx_fg_scatter.comp + mtlfx_fg_gather.comp) -------------------
// The motion field of the generated frame (two R32_UINT images, content size; present thread only).
vk::VkAllocatedImage g_mv_field[2]{};
VkImageView g_mv_field_view[2]{VK_NULL_HANDLE, VK_NULL_HANDLE};
uint32_t g_mv_field_w = 0, g_mv_field_h = 0;

// t: target = x + t * mv (-ahead: extrapolation, +back: interpolation, game_fg::interpolation_back - 0.5 = halfway).
// late: an fg_late slot. Extrapolation (0.1.203): the scatter then moves pixels by the camera in it (the next frame's
// when known in time) plus their own motion; interpolation (0.1.205, kCheck): only the pairing check. -1 = t * mv.
// alt: the other pairing's snapshot for the check (has_mv false = none). pv: the previous colour (interpolation).
// Returns nullptr when recorded, else why not (nothing recorded).
const char* interpolate_vectors(CypMTLFXFrameInterpolator* f, CypMTLCommandBuffer* cb, const fg_snap::View& sv,
                                bool extrapolate, double t, int late, const fg_snap::View& alt, const PrevSrc& pv) {
    CypMTLTexture* cur = f->color;
    CypMTLTexture* out = f->output;
    const bool interp = !extrapolate && pv.view != VK_NULL_HANDLE;
    if (!sv.has_mv || sv.mv == VK_NULL_HANDLE) return "no motion vectors in the snapshot";
    if (cur->array_view == VK_NULL_HANDLE) return "color texture has no sampling view";
    if (!out->storage || out->storage_view == VK_NULL_HANDLE) return "output is not a storage texture";
    if (interp && out->vk_img.image == pv.image) return "output is also an input";
    if (!fgen::ensure()) return "pipelines unavailable";
    if (g_mv_field[0].image == VK_NULL_HANDLE || g_mv_field_w < sv.cw || g_mv_field_h < sv.ch) {
        const uint32_t nw = std::max(sv.cw, g_mv_field_w), nh = std::max(sv.ch, g_mv_field_h);
        std::lock_guard lk(fg_snap::g_mtx);  // the retired-image list
        for (int i = 0; i < 2; ++i) fg_snap::bury_locked(g_mv_field[i], g_mv_field_view[i]);
        g_mv_field_w = g_mv_field_h = 0;
        const VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        for (int i = 0; i < 2; ++i) {
            if (!fgen::make_image(nw, nh, VK_FORMAT_R32_UINT, u, g_mv_field[i], &g_mv_field_view[i], "motion field")) {
                for (int j = 0; j < 2; ++j) fg_snap::bury_locked(g_mv_field[j], g_mv_field_view[j]);
                return "motion field images unavailable";
            }
        }
        g_mv_field_w = nw;
        g_mv_field_h = nh;
    }
    const uint32_t ow = std::max(1u, out->vk_img.width >> out->view_base_mip);
    const uint32_t oh = std::max(1u, out->vk_img.height >> out->view_base_mip);

    fgen::Push sp;
    sp.p[0] = static_cast<float>(sv.cw);
    sp.p[1] = static_cast<float>(sv.ch);
    sp.p[2] = static_cast<float>(t);
    sp.p[3] = sv.reversed ? 1.0f : 0.0f;
    if (late >= 0) fg_late::address_bits(late, &sp.p[4]);
    fgen::Push gp;
    gp.p[0] = static_cast<float>(ow);
    gp.p[1] = static_cast<float>(oh);
    gp.p[2] = static_cast<float>(sv.cw);
    gp.p[3] = static_cast<float>(sv.ch);
    gp.p[4] = static_cast<float>(t);
    gp.p[5] = interp ? 1.0f : 0.0f;
    // Sampling an sRGB view decodes to linear: the store through the UNORM storage view encodes again.
    gp.p[6] = srgb_to_unorm(cur->vk_img.format) != cur->vk_img.format ? 1.0f : 0.0f;
    // Bindings 2 / 3: the other pairing's snapshot for the check (the same one again when there is none: unused then).
    const bool has_alt = late >= 0 && alt.has_mv && alt.depth != VK_NULL_HANDLE && alt.mv != VK_NULL_HANDLE;
    const uint32_t sbind[6] = {0, 1, 2, 3, 4, 5};
    const VkDescriptorImageInfo sii[6] = {
        {g_fi_nearest, sv.depth, VK_IMAGE_LAYOUT_GENERAL},
        {g_fi_nearest, sv.mv, VK_IMAGE_LAYOUT_GENERAL},
        {g_fi_nearest, has_alt ? alt.depth : sv.depth, VK_IMAGE_LAYOUT_GENERAL},
        {g_fi_nearest, has_alt ? alt.mv : sv.mv, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, g_mv_field_view[0], VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, g_mv_field_view[1], VK_IMAGE_LAYOUT_GENERAL},
    };
    const uint32_t gbind[6] = {1, 2, 3, 4, 5, 6};
    const VkDescriptorImageInfo gii[6] = {
        {g_fi_nearest, sv.mv, VK_IMAGE_LAYOUT_GENERAL},
        {g_fi_linear, cur->array_view, tex_home_layout(cur)},
        interp ? VkDescriptorImageInfo{g_fi_linear, pv.view, pv.layout}
               : VkDescriptorImageInfo{g_fi_linear, cur->array_view, tex_home_layout(cur)},
        {VK_NULL_HANDLE, g_mv_field_view[0], VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, g_mv_field_view[1], VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, out->storage_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    const VkDescriptorSet sset = fgen::write_set(fgen::kScatter, sbind, sii, 6);
    const VkDescriptorSet gset = fgen::write_set(fgen::kGather, gbind, gii, 6);

    RecGuard rg(cb);
    flush_compute_writes_locked(cb);
    VkCommandBuffer cmd = cb->cmd;
    interp_to_home(cmd, cur);
    if (interp && pv.tex) interp_to_home(cmd, pv.tex);
    interp_to_home(cmd, out);
    // The field: what the previous frame's gather read goes; cleared to 0 (= nothing landed).
    VkImageMemoryBarrier fb[2]{};
    for (int i = 0; i < 2; ++i) {
        fb[i].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        fb[i].srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        fb[i].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fb[i].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        fb[i].newLayout = VK_IMAGE_LAYOUT_GENERAL;
        fb[i].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fb[i].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        fb[i].image = g_mv_field[i].image;
        fb[i].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        g_mv_field[i].current_layout = VK_IMAGE_LAYOUT_GENERAL;
    }
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                         nullptr, 2, fb);
    const VkClearColorValue zero{};
    const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    for (int i = 0; i < 2; ++i) vkCmdClearColorImage(cmd, g_mv_field[i].image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
    // The clears and the frame's earlier writes (colour, the snapshot) before the scatter; earlier reads of the output
    // (the previous generated frame's composite) before the gather writes it.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    if (late >= 0) fg_late::record_wait(cmd, late);
    fgen::dispatch(cmd, fgen::kScatter, sset, sp, sv.cw, sv.ch);
    // Second run of the scatter (p2.x = 1): the winner of each x word writes its own y word, so the two components
    // always come from one pixel (docs/optimization-audit-7.md, 2.4). Both runs read the same late parameters.
    VkMemoryBarrier mbx{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mbx.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mbx.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbx, 0,
                         nullptr, 0, nullptr);
    fgen::Push sp2 = sp;
    sp2.p[8] = 1.0f;
    fgen::dispatch(cmd, fgen::kScatter, sset, sp2, sv.cw, sv.ch);
    if (late >= 0) fg_late::record_done(cmd, late);
    VkMemoryBarrier mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb2.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb2, 0,
                         nullptr, 0, nullptr);
    fgen::dispatch(cmd, fgen::kGather, gset, gp, ow, oh);
    cb->compute_desc_bound = false;
    cenc_finish_dispatch(cmd);
    if (bc_wanted(cb)) {
        char d[96];
        std::snprintf(d, sizeof(d), "MetalFX frame generation, motion vectors %ux%u->%ux%u", sv.cw, sv.ch, ow, oh);
        breadcrumb(cb, cmd, d);  // its own unit in the GPU profile
    }
    return nullptr;
}

// --- Generator 3: LSFG on the game's frame without the interface (graphics/framegen/lsfg_host.hpp) -----------------
// The engine interpolates between the previous and the current HUD-free frame into a target of ours, copied into the
// interpolator's output; the game then draws its interface over it as over any generated frame. Present thread only;
// the present path's own use of the engine pauses while the game's frame generation runs (fg_present::plan).
constexpr uint32_t kLsfgTargetIndex = 4;  // the present path's targets use 0 / 1
vk::VkAllocatedImage g_lsfg_target{};
uint32_t g_lsfg_w = 0, g_lsfg_h = 0;
std::atomic<const char*> g_lsfg_why{nullptr};  // why the last frame did not come from LSFG (status line)

// (Since 0.1.209 the engine is the one chosen for frame generation: LSFG, WFG or Win-FG; the names stayed.)
const char* interpolate_lsfg(CypMTLFXFrameInterpolator* f, CypMTLCommandBuffer* cb) {
    if (!framegen::armed()) return "no frame generation engine is loaded in this run";
    CypMTLTexture* cur = f->color;
    CypMTLTexture* out = f->output;
    if (layout_now(cur->vk_img) == VK_IMAGE_LAYOUT_UNDEFINED) return "the colour texture was never written";
    const uint32_t w = std::max(1u, cur->vk_img.width >> cur->view_base_mip);
    const uint32_t h = std::max(1u, cur->vk_img.height >> cur->view_base_mip);
    const VkFormat fmt = srgb_to_unorm(cur->vk_img.format);  // fed as stored (display-encoded values)
    uint32_t gen = framegen::begin_frame(g_vk, w, h, fmt, 1, 2);
    if (!framegen::chain_ready()) return "the engine is not ready (CYP_FG lines say why)";
    if (gen > 0 && (g_lsfg_target.image == VK_NULL_HANDLE || g_lsfg_w != w || g_lsfg_h != h)) {
        if (g_lsfg_target.image != VK_NULL_HANDLE) {
            std::lock_guard lk(fg_snap::g_mtx);
            VkImageView none = VK_NULL_HANDLE;
            fg_snap::bury_locked(g_lsfg_target, none);
            framegen::forget_targets();  // the engine's descriptor sets name the old view
        }
        g_lsfg_w = g_lsfg_h = 0;
        // TRANSFER_DST: WFG writes its frame with a blit (LSFG and Win-FG from a compute shader).
        if (fgen::make_image(w, h, VK_FORMAT_R8G8B8A8_UNORM,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                 VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                             g_lsfg_target, nullptr, "LSFG target")) {
            g_lsfg_w = w;
            g_lsfg_h = h;
        }
    }
    if (g_lsfg_target.image == VK_NULL_HANDLE) gen = 0;  // the frame is still fed to the engine below
    const uint32_t ow = std::max(1u, out->vk_img.width >> out->view_base_mip);
    const uint32_t oh = std::max(1u, out->vk_img.height >> out->view_base_mip);
    const VkFormat ofmt = srgb_to_unorm(out->vk_img.format);
    const bool copyable = ow == w && oh == h && (ofmt == VK_FORMAT_R8G8B8A8_UNORM || ofmt == VK_FORMAT_B8G8R8A8_UNORM);
    if (gen > 0 && !copyable && !(vk_format_features(out->vk_img.format) & VK_FORMAT_FEATURE_BLIT_DST_BIT)) gen = 0;

    RecGuard rg(cb);
    flush_compute_writes_locked(cb);
    VkCommandBuffer cmd = cb->cmd;
    const VkImageLayout home = layout_now(cur->vk_img);
    // The engine copies the frame out of the colour texture in GENERAL.
    cmd_transition_image(cmd, cur->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, cur->vk_img.mip_levels,
                         cur->vk_img.array_layers, home, VK_IMAGE_LAYOUT_GENERAL);
    framegen::process(cmd, cur->vk_img.image, w, h, gen);
    if (gen > 0) {
        VkImageMemoryBarrier tb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        tb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        tb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        tb.image = g_lsfg_target.image;
        tb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        tb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // the last copy out of it read it last
        tb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        tb.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        tb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;  // (WFG: a blit)
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &tb);
        framegen::generate(cmd, 0, kLsfgTargetIndex, g_lsfg_target.image, g_lsfg_target.view, w, h);
        // Into the interpolator's output (bytes as they are: both hold display-encoded values).
        cmd_transition_image(cmd, g_lsfg_target.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, VK_IMAGE_LAYOUT_GENERAL,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        const VkImageLayout out_home = tex_home_layout(out);
        cmd_transition_image(cmd, out->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, out->vk_img.mip_levels,
                             out->vk_img.array_layers, layout_now(out->vk_img), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        if (copyable) {
            VkImageCopy ic{};
            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, out->view_base_mip, out->view_base_layer, 1};
            ic.extent = {w, h, 1};
            vkCmdCopyImage(cmd, g_lsfg_target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out->vk_img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
        } else {
            VkImageBlit ib{};
            ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ib.srcOffsets[1] = {static_cast<int32_t>(w), static_cast<int32_t>(h), 1};
            ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, out->view_base_mip, out->view_base_layer, 1};
            ib.dstOffsets[1] = {static_cast<int32_t>(ow), static_cast<int32_t>(oh), 1};
            vkCmdBlitImage(cmd, g_lsfg_target.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, out->vk_img.image,
                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, VK_FILTER_LINEAR);
        }
        cmd_transition_image(cmd, out->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, out->vk_img.mip_levels,
                             out->vk_img.array_layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, out_home);
        set_layout(out->vk_img, out_home);
        g_lsfg_target.current_layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    }
    cmd_transition_image(cmd, cur->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, cur->vk_img.mip_levels,
                         cur->vk_img.array_layers, VK_IMAGE_LAYOUT_GENERAL, home);
    // The engine bound its own compute pipelines and descriptor sets.
    cb->graphics_desc_bound = false;
    cb->compute_desc_bound = false;
    cb->raster_owner = nullptr;
    if (gen == 0) {
        return "the engine is filling its history (the first frames after a start or a pause) or its pacer made no "
               "frame (WFG: none below ~24 fps)";
    }
    framegen::note_frame(1, 0);
    return nullptr;
}

// Extrapolation must not continue a turn the player has stopped (0.1.201; reported: "when you move the camera and let
// go, it jerks back for a frame"). The generated frame continues the camera's last step - which came from the look
// stick as it was about a game frame ago - and is shown after the real frame; when the stick was let go meanwhile, the
// next real frame no longer turns and the picture jumps back by what the generated frame added. Returns how much of
// the turn to continue: the share of the earlier deflection (the stick at the previous encode) that is still held now,
// along its direction - 0 when let go or reversed, 1 when held as before or further. 1 when the earlier deflection was
// inside the dead zone: the turn came from elsewhere (a vehicle, a scripted camera). The on-screen and a physical
// controller both arrive through set_virtual_gamepad_state. Present thread.
double look_follow() {
    static float s_prev[2] = {0.0f, 0.0f};
    const frameworks::VirtualGamepadState st = frameworks::current_virtual_gamepad_state();
    const float px = s_prev[0], py = s_prev[1];
    s_prev[0] = st.rx;
    s_prev[1] = st.ry;
    constexpr float kDead = 0.15f;
    const float pm2 = px * px + py * py;
    if (pm2 < kDead * kDead) return 1.0;
    if (st.rx * st.rx + st.ry * st.ry < kDead * kDead) return 0.0;
    return std::clamp(static_cast<double>(st.rx * px + st.ry * py) / static_cast<double>(pm2), 0.0, 1.0);
}

// Records the reprojection into the output texture. Returns nullptr when done, else why it could not run (nothing
// recorded; the caller then copies the current frame). late (0.1.203, extrapolation): an fg_late slot the target camera
// is read from (the next frame's when known in time), -1 = w.cur_to_mid. pv: the previous colour (interpolation).
const char* interpolate_reproject(CypMTLFXFrameInterpolator* f, CypMTLCommandBuffer* cb, const CameraWarp& w,
                                  bool extrapolate, const DepthSrc& ds, int late, const PrevSrc& pv) {
    CypMTLTexture* cur = f->color;
    CypMTLTexture* out = f->output;
    // Extrapolation does not read the previous colour; the descriptor then points at the current one.
    const bool use_prev = !extrapolate && pv.view != VK_NULL_HANDLE;
    if (cur->array_view == VK_NULL_HANDLE) return "color texture has no sampling view";
    if (!extrapolate && !use_prev) return "no previous color texture";
    if (ds.view == VK_NULL_HANDLE) return "no depth texture";
    if (!out->storage || out->storage_view == VK_NULL_HANDLE) return "output is not a storage texture";
    if ((use_prev && out->vk_img.image == pv.image) || (ds.live && out->vk_img.image == ds.live->vk_img.image)) {
        return "output is also an input";
    }
    if (!ensure_interp_pipeline()) return "reprojection pipeline unavailable";

    InterpPush pc{};
    std::memcpy(pc.cur_to_mid, w.cur_to_mid, sizeof(pc.cur_to_mid));
    std::memcpy(pc.cur_to_prev, w.cur_to_prev, sizeof(pc.cur_to_prev));
    // Near plane: the projection's own (z_clip = near * w_view, column 3 row 2), the game's value otherwise.
    const float proj_near = f->view_to_clip[14];
    pc.params[0] = proj_near > 0.0f ? proj_near : f->near_plane;
    pc.params[1] = kNearFieldM;
    // Sampling an sRGB view decodes to linear: the store (through the UNORM storage view) encodes again, so the
    // output bytes are in the same encoding as the input's.
    pc.params[2] = srgb_to_unorm(cur->vk_img.format) != cur->vk_img.format ? 1.0f : 0.0f;
    pc.params[3] = extrapolate ? 2.0f : 1.0f;  // 2 = reproject without the previous frame's colour
    const uint32_t ow = std::max(1u, out->vk_img.width >> out->view_base_mip);
    const uint32_t oh = std::max(1u, out->vk_img.height >> out->view_base_mip);
    pc.sizes[0] = static_cast<float>(ow);
    pc.sizes[1] = static_cast<float>(oh);
    pc.sizes[2] = ds.uv_scale[0];
    pc.sizes[3] = ds.uv_scale[1];
    pc.extra[0] = static_cast<float>(w.prev_weight);
    if (late >= 0) fg_late::address_bits(late, &pc.extra[2]);

    RecGuard rg(cb);
    flush_compute_writes_locked(cb);
    VkCommandBuffer cmd = cb->cmd;
    interp_to_home(cmd, cur);
    if (use_prev && pv.tex) interp_to_home(cmd, pv.tex);
    if (ds.live) interp_to_home(cmd, ds.live);
    interp_to_home(cmd, out);

    const uint32_t slot = g_fi_set_next.fetch_add(1, std::memory_order_relaxed) % kSetRing;
    VkDescriptorSet set = g_fi_sets[slot];
    const VkDescriptorImageInfo ii[4] = {
        {g_fi_linear, cur->array_view, tex_home_layout(cur)},
        use_prev ? VkDescriptorImageInfo{g_fi_linear, pv.view, pv.layout}
                 : VkDescriptorImageInfo{g_fi_linear, cur->array_view, tex_home_layout(cur)},
        {g_fi_nearest, ds.view, ds.layout},
        {VK_NULL_HANDLE, out->storage_view, VK_IMAGE_LAYOUT_GENERAL},
    };
    VkWriteDescriptorSet wr[4]{};
    for (uint32_t i = 0; i < 4; ++i) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        wr[i].dstSet = set;
        wr[i].dstBinding = i;
        wr[i].descriptorCount = 1;
        wr[i].descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        wr[i].pImageInfo = &ii[i];
    }
    vkUpdateDescriptorSets(g_vk->device(), 4, wr, 0, nullptr);

    // Earlier writes of the frame (colour, depth, compute, copies) before the reads; earlier reads of the output
    // (the previous generated frame's composite) before the writes.
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_fi_pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, g_fi_layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, g_fi_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    if (late >= 0) fg_late::record_wait(cmd, late);
    vkCmdDispatch(cmd, (ow + 7) / 8, (oh + 7) / 8, 1);
    if (late >= 0) fg_late::record_done(cmd, late);
    cb->compute_desc_bound = false;
    cenc_finish_dispatch(cmd);
    if (bc_wanted(cb)) {
        char d[96];
        std::snprintf(d, sizeof(d), "MetalFX frame generation, camera reprojection %ux%u", ow, oh);
        breadcrumb(cb, cmd, d);  // its own unit in the GPU profile
    }
    return nullptr;
}

void interpolate_copy(CypMTLFXFrameInterpolator* f, CypMTLCommandBuffer* cb);

void interpolate_encode(CypMTLFXFrameInterpolator* f, CypMTLCommandBuffer* cb) {
    const uint64_t n = f->encodes++;
    g_stat_mtlfx_interp.fetch_add(1, std::memory_order_relaxed);
    const int64_t now = mono_now_ns();
    const double since_ms = f->last_encode_ns ? static_cast<double>(now - f->last_encode_ns) / 1e6 : 0.0;
    f->last_encode_ns = now;
    if (n < 6 || (n & 511) == 0) {
        char c[64], p[64], d[64], m[64], o[64], u[64], sc[64], sd[64];
        const CypMTLFXScaler* s = f->desc.scaler;
        CYP_LOGI(kTag,
                 "MTLFX frame interpolation #%llu (interpolator %llu, %.1f ms since the last): color=%s prev=%s depth=%s "
                 "motion=%s output=%s ui=%s | dt=%.4f near=%.3f far=%.1f fov=%.4f aspect=%.4f mvscale=(%.1f,%.1f) "
                 "jitter=(%.3f,%.3f) reset=%d depthReversed=%d uiComposited=%d matrices=%d/%d | descriptor: in=%llux%llu "
                 "out=%llux%llu fmt color=%llu depth=%llu motion=%llu out=%llu ui=%llu | scaler: %s (motion=%s depth=%s "
                 "mvscale=(%.1f,%.1f) depthReversed=%d)",
                 static_cast<unsigned long long>(n), static_cast<unsigned long long>(f->id), since_ms,
                 tex_desc(f->color, c, sizeof(c)), tex_desc(f->prev_color, p, sizeof(p)), tex_desc(f->depth, d, sizeof(d)),
                 tex_desc(f->motion, m, sizeof(m)), tex_desc(f->output, o, sizeof(o)), tex_desc(f->ui, u, sizeof(u)),
                 f->delta_time, f->near_plane, f->far_plane, f->fov, f->aspect, f->mv_scale_x, f->mv_scale_y,
                 f->jitter_x, f->jitter_y, f->reset ? 1 : 0, f->depth_reversed ? 1 : 0, f->ui_composited ? 1 : 0,
                 f->has_world_to_view ? 1 : 0, f->has_view_to_clip ? 1 : 0,
                 static_cast<unsigned long long>(interp_in_w(f)), static_cast<unsigned long long>(interp_in_h(f)),
                 static_cast<unsigned long long>(interp_out_w(f)), static_cast<unsigned long long>(interp_out_h(f)),
                 static_cast<unsigned long long>(f->desc.color_fmt), static_cast<unsigned long long>(f->desc.depth_fmt),
                 static_cast<unsigned long long>(f->desc.motion_fmt), static_cast<unsigned long long>(f->desc.output_fmt),
                 static_cast<unsigned long long>(f->desc.ui_fmt), s ? (s->temporal ? "temporal" : "spatial") : "none",
                 s ? tex_desc(s->motion, sc, sizeof(sc)) : "-", s ? tex_desc(s->depth, sd, sizeof(sd)) : "-",
                 s ? s->mv_scale_x : 0.0f, s ? s->mv_scale_y : 0.0f, s && s->depth_reversed ? 1 : 0);
    }
    // The camera matrices (simd_float4x4: four columns), for the reprojection of stage 3: a few consecutive frames at
    // the start and every 256 frames, so that both a still and a moving camera are seen.
    if ((n < 6 || (n & 255) < 3) && (f->has_world_to_view || f->has_view_to_clip)) {
        auto cols = [](const float* m, char* buf, size_t len) {
            std::snprintf(buf, len, "[%.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f]",
                          m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8], m[9], m[10], m[11], m[12], m[13], m[14],
                          m[15]);
            return buf;
        };
        char wv[256], vc[256];
        CYP_LOGI(kTag, "MTLFX frame interpolation #%llu matrices (columns): worldToView %s viewToClip %s",
                 static_cast<unsigned long long>(n), cols(f->world_to_view, wv, sizeof(wv)),
                 cols(f->view_to_clip, vc, sizeof(vc)));
    }
    const bool reset = f->reset;
    f->reset = false;
    game_fg::note_encode(now, f->delta_time);
    fg_snap::register_interp(f);  // after note_encode: the snapshots run while the frame generation is active
    // This frame's camera settles the previous extrapolated frame's (fg_late, 0.1.203) - before anything that returns.
    fg_late::finish(f, f->has_world_to_view && f->has_view_to_clip && !reset, f->world_to_view, f->view_to_clip,
                    f->delta_time);

    static std::atomic<uint32_t> s_err{0};
    auto fail = [&](const char* why) {
        if (s_err.fetch_add(1, std::memory_order_relaxed) < 16) {
            CYP_LOGE(kTag, "MTLFX frame interpolation #%llu skipped: %s", static_cast<unsigned long long>(n), why);
        }
    };
    if (!cb || cb->cmd == VK_NULL_HANDLE) return fail("no command buffer");
    CypMTLTexture* src = f->color;
    CypMTLTexture* dst = f->output;
    if (!src || src->vk_img.image == VK_NULL_HANDLE) return fail("no color texture");
    if (!dst || dst->vk_img.image == VK_NULL_HANDLE) return fail("no output texture");
    if (src->vk_img.image == dst->vk_img.image) return fail("color and output are the same image");

    // The generator of this frame (0.1.201, set_game_fg): LSFG always interpolates; the others follow the player's
    // choice. The pacer orders the game's pair by this frame's mode.
    // `ahead`: extrapolation - how far past the current frame; interpolation (the MetalFX behaviour, the default since
    // 0.1.202) - how far back from it towards the previous frame, at the time the generated frame is shown.
    const uint32_t engine = game_fg::g_engine.load(std::memory_order_relaxed);
    const bool lsfg = engine == game_fg::kEngineLsfg;
    const bool extrapolate = !lsfg && game_fg::g_user_extrapolate.load(std::memory_order_relaxed);
    game_fg::g_extrapolate.store(extrapolate, std::memory_order_relaxed);
    const double ahead = extrapolate ? game_fg::extrapolation_fraction(f->delta_time) : game_fg::interpolation_back();
    const double look = extrapolate ? look_follow() : 1.0;

    // The camera of this frame; it becomes the previous one for the next encode whatever happens below.
    const bool has_cam = f->has_world_to_view && f->has_view_to_clip;
    CameraWarp warp;
    const char* cam_why = nullptr;
    if (!has_cam) {
        cam_why = "no camera matrices";
    } else if (reset) {
        cam_why = "history reset by the game";
    } else if (!f->has_prev) {
        cam_why = "first frame of this interpolator";
    } else if (!camera_warp(f, warp, extrapolate, ahead, ahead * look)) {
        cam_why = warp.why;
    }
    // A cut (or odd matrices) between the frames: no generator has anything to go on.
    const bool cut = has_cam && f->has_prev && !reset && cam_why != nullptr;
    if (has_cam) {
        std::memcpy(f->prev_world_to_view, f->world_to_view, sizeof(f->world_to_view));
        std::memcpy(f->prev_view_to_clip, f->view_to_clip, sizeof(f->view_to_clip));
    }
    f->has_prev = has_cam;
    // The depth / motion snapshot of this frame (0.1.205: by the scaler encode it pairs with) and the other pairing's,
    // which the scatter checks against it.
    fg_snap::View sv, sva;
    const bool snap = fg_snap::lookup(f, n, src->vk_img.image, sv, &sva);
    // The previous colour of interpolation: our copy of the last encode's (0.1.205), else the game's texture.
    const PrevSrc pv = prev_source(f, n, reset);
    // Extrapolation (0.1.203): a slot for the camera the frame is seen from, filled with the predicted one now; the next
    // encode puts the next frame's camera there if the GPU has not got to the frame yet (fg_late). Interpolation
    // (0.1.205): a slot that only carries the camera's motion to the scatter's check of the snapshot pairing.
    int late = -1;
    bool late_used = false;
    const float proj_near = f->view_to_clip[14];
    const float near_plane = proj_near > 0.0f ? proj_near : f->near_plane;
    const uint32_t alt_cw = sva.has_mv ? sva.cw : 0, alt_ch = sva.has_mv ? sva.ch : 0;
    if (extrapolate && !cam_why) {
        late = fg_late::acquire(warp.cur_to_mid, warp.cur_to_prev, static_cast<float>(-ahead), near_plane, kNearFieldM,
                                fg_late::kWait, alt_cw, alt_ch);
    } else if (!extrapolate && !lsfg && !cam_why && engine != game_fg::kEngineCamera && snap && sv.has_mv &&
               sv.reversed && sv.tagged) {
        late = fg_late::acquire(warp.cur_to_mid, warp.cur_to_prev, static_cast<float>(ahead), near_plane, kNearFieldM,
                                fg_late::kCheck, alt_cw, alt_ch);
    }

    uint32_t made = 0;  // game_fg::Engine of what made the frame, 0 = a copy
    const char* why_copy = nullptr;
    auto note_fallback = [&](const char* what, const char* why) {
        static std::atomic<uint64_t> s_n{0};
        const uint64_t c = s_n.fetch_add(1, std::memory_order_relaxed) + 1;
        if (c <= 8 || (c & (c - 1)) == 0) {
            CYP_LOGI(kTag, "MTLFX frame interpolation #%llu: %s not used (%s; x%llu)", static_cast<unsigned long long>(n),
                     what, why, static_cast<unsigned long long>(c));
        }
    };
    if (reset || cut) {
        why_copy = cam_why;
        if (lsfg) framegen::reset_history();
    } else {
        if (lsfg) {
            const char* why = interpolate_lsfg(f, cb);
            g_lsfg_why.store(why, std::memory_order_relaxed);
            if (!why) {
                made = game_fg::kEngineLsfg;
            } else {
                game_fg::g_lsfg_fallbacks.fetch_add(1, std::memory_order_relaxed);
                note_fallback(framegen::engine_name(), why);
            }
        }
        if (!made && engine != game_fg::kEngineCamera && snap && sv.has_mv) {
            // The scatter splits camera and own motion with reversed-Z depth only (the near field is distance = near / z).
            const int vl = sv.reversed ? late : -1;
            const char* why =
                interpolate_vectors(f, cb, sv, extrapolate, extrapolate ? -ahead * look : ahead, vl, sva, pv);
            if (!why) {
                made = game_fg::kEngineVectors;
                late_used = vl >= 0;
            } else {
                note_fallback("motion vectors", why);
            }
        } else if (!made && engine == game_fg::kEngineVectors) {
            note_fallback("motion vectors", snap ? "the frame has no motion vectors (MetalFX upscaler off)"
                                                 : "no depth / motion snapshot of the frame");
        }
        if (!made) {
            if (cam_why) {
                why_copy = cam_why;
            } else {
                // The check slot of interpolation is the scatter's only.
                const int rl = extrapolate ? late : -1;
                why_copy = interpolate_reproject(f, cb, warp, extrapolate, depth_source(f, snap ? &sv : nullptr), rl, pv);
                if (!why_copy) {
                    made = game_fg::kEngineCamera;
                    late_used = rl >= 0;
                }
            }
        }
    }
    if (late >= 0) {
        if (!late_used) {
            fg_late::cancel(late);
        } else if (extrapolate) {
            fg_late::arm(late, f, f->world_to_view, f->view_to_clip, now);
        }  // a recorded check slot is free again once the GPU has set its `done`
    }
    // Interpolation reads this frame's colour as the previous one at the next encode (fg_hist).
    if (!extrapolate && (made == game_fg::kEngineVectors || made == game_fg::kEngineCamera)) {
        (pv.own ? game_fg::g_prev_own : game_fg::g_prev_game).fetch_add(1, std::memory_order_relaxed);
    }
    auto remember = [&] {
        if (!extrapolate && !lsfg) fg_hist::remember(f, cb, n);
    };
    if (made) {
        game_fg::g_made[made].fetch_add(1, std::memory_order_relaxed);
        game_fg::g_last_made.store(made, std::memory_order_relaxed);
        game_fg::g_last_extrapolated.store(extrapolate, std::memory_order_relaxed);
        if (extrapolate && look < 0.999) game_fg::g_look_cuts.fetch_add(1, std::memory_order_relaxed);
        game_fg::trace_camera(game_fg::current_frame(), cam_why ? 0.0 : warp.move_m, cam_why ? 0.0 : warp.angle_deg,
                              extrapolate ? ahead * look : -ahead);
        g_stat_mtlfx_interp_warped.fetch_add(1, std::memory_order_relaxed);
        if (n < 6 || (n & 511) == 0) {
            static const char* const kBy[game_fg::kEngines] = {"copy", "camera reprojection", "motion vectors", "LSFG"};
            char sd[96];
            if (!snap) {
                std::snprintf(sd, sizeof(sd), "none (live textures)");
            } else {
                std::snprintf(sd, sizeof(sd), "%s (scaler encode %llu)", sv.tagged ? "of its own frame" : "newest",
                              static_cast<unsigned long long>(sv.index));
            }
            CYP_LOGI(kTag, "MTLFX frame interpolation #%llu: made by %s, %s (%.2f of the step, turn continued %.2f; "
                     "turn %.2f deg, move %.3f m between the frames; present step %.1f ms) | depth/motion snapshot: %s | "
                     "previous colour: %s",
                     static_cast<unsigned long long>(n), kBy[made],
                     extrapolate ? "ahead of the real frame" : "between the frames, back from the real one", ahead, look,
                     cam_why ? 0.0 : warp.angle_deg, cam_why ? 0.0 : warp.move_m,
                     static_cast<double>(game_fg::present_step_ns()) / 1e6, sd,
                     extrapolate || made == game_fg::kEngineLsfg ? "not read"
                     : pv.own                                    ? "our copy of the last frame"
                                                                 : "the game's texture");
        }
        remember();
        return;
    }
    game_fg::g_made[0].fetch_add(1, std::memory_order_relaxed);
    game_fg::g_last_made.store(0, std::memory_order_relaxed);
    {
        // Why a frame is a copy: the first 8 times, then at powers of two.
        static std::atomic<uint64_t> s_copies{0};
        const uint64_t c = s_copies.fetch_add(1, std::memory_order_relaxed) + 1;
        if (c <= 8 || (c & (c - 1)) == 0) {
            CYP_LOGI(kTag, "MTLFX frame interpolation #%llu: copy of the current frame (%s; copies so far %llu)",
                     static_cast<unsigned long long>(n), why_copy, static_cast<unsigned long long>(c));
        }
    }
    interpolate_copy(f, cb);
    remember();
}

// The generated frame = the current frame (no reprojection possible). Caller checked color / output.
void interpolate_copy(CypMTLFXFrameInterpolator* f, CypMTLCommandBuffer* cb) {
    CypMTLTexture* src = f->color;
    CypMTLTexture* dst = f->output;
    const uint32_t sw = std::max(1u, src->vk_img.width >> src->view_base_mip);
    const uint32_t sh = std::max(1u, src->vk_img.height >> src->view_base_mip);
    const uint32_t dw = std::max(1u, dst->vk_img.width >> dst->view_base_mip);
    const uint32_t dh = std::max(1u, dst->vk_img.height >> dst->view_base_mip);
    const VkImageLayout src_after = tex_home_layout(src);
    const VkImageLayout dst_after = tex_home_layout(dst);
    RecGuard rg(cb);
    flush_compute_writes_locked(cb);
    VkCommandBuffer cmd = cb->cmd;
    cmd_transition_image(cmd, src->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, src->vk_img.mip_levels,
                         src->vk_img.array_layers, layout_now(src->vk_img), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    cmd_transition_image(cmd, dst->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, dst->vk_img.mip_levels,
                         dst->vk_img.array_layers, layout_now(dst->vk_img), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    if (src->vk_img.format == dst->vk_img.format && sw == dw && sh == dh) {
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src->view_base_mip, src->view_base_layer, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst->view_base_mip, dst->view_base_layer, 1};
        ic.extent = {sw, sh, 1};
        vkCmdCopyImage(cmd, src->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst->vk_img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
    } else {
        VkImageBlit ib{};
        ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src->view_base_mip, src->view_base_layer, 1};
        ib.srcOffsets[1] = {static_cast<int32_t>(sw), static_cast<int32_t>(sh), 1};
        ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst->view_base_mip, dst->view_base_layer, 1};
        ib.dstOffsets[1] = {static_cast<int32_t>(dw), static_cast<int32_t>(dh), 1};
        vkCmdBlitImage(cmd, src->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst->vk_img.image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, VK_FILTER_LINEAR);
    }
    cmd_transition_image(cmd, src->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, src->vk_img.mip_levels,
                         src->vk_img.array_layers, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, src_after);
    cmd_transition_image(cmd, dst->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, dst->vk_img.mip_levels,
                         dst->vk_img.array_layers, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, dst_after);
    set_layout(src->vk_img, src_after);
    set_layout(dst->vk_img, dst_after);
    cb->raster_owner = nullptr;
    g_stat_mtlfx_interp_copied.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace mtlfx

namespace {  // the same unnamed namespace as their declarations in metal_runtime.cpp (cb_render_encoder_impl)
bool fg_snap_on() { return mtlfx::fg_snap::active(); }
bool fg_snap_watched(VkImage img) { return mtlfx::fg_snap::watched(img); }
void fg_snap_tag(CypMTLCommandBuffer* cb, VkImage color) { mtlfx::fg_snap::tag_color(cb, color); }
}  // namespace

std::string game_fg_status_text() {
    uint64_t made[game_fg::kEngines];
    uint64_t total = 0;
    for (uint32_t i = 0; i < game_fg::kEngines; ++i) {
        made[i] = game_fg::g_made[i].load(std::memory_order_relaxed);
        total += made[i];
    }
    if (total == 0) return "";
    // The fourth generator is the frame generation engine chosen by the player (LSFG, WFG, Win-FG; 0.1.209).
    static const char* const kNow[game_fg::kEngines] = {"frame copy (nothing to generate)", "from the camera",
                                                        "from the game's motion vectors", nullptr};
    const uint32_t last = game_fg::g_last_made.load(std::memory_order_relaxed);
    const char* fg_name = framegen::engine_name();
    char buf[320];
    int len = std::snprintf(buf, sizeof(buf), "Now: %s%s. Total: camera %llu, vectors %llu, %s %llu, copies %llu",
                            last == game_fg::kEngineLsfg ? fg_name : kNow[last < game_fg::kEngines ? last : 0],
                            last == 0 ? ""
                            : game_fg::g_last_extrapolated.load(std::memory_order_relaxed) ? ", extrapolated"
                                                                                           : ", in between",
                            static_cast<unsigned long long>(made[1]), static_cast<unsigned long long>(made[2]), fg_name,
                            static_cast<unsigned long long>(made[3]), static_cast<unsigned long long>(made[0]));
    if (game_fg::g_engine.load(std::memory_order_relaxed) == game_fg::kEngineLsfg && last != game_fg::kEngineLsfg) {
        const char* why = mtlfx::g_lsfg_why.load(std::memory_order_relaxed);
        if (why && len > 0 && static_cast<size_t>(len) < sizeof(buf)) {
            std::snprintf(buf + len, sizeof(buf) - static_cast<size_t>(len), ". %s: %s", fg_name, why);
        }
    }
    return buf;
}
