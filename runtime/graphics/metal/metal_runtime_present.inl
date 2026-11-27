// Part of metal_runtime.cpp: present path: FSR 1 / SGSR 1 upscaler, drawable composite, frame generation.
// Included there, inside namespace cyport::gfx::metal and its anonymous namespace, at the place the code
// used to stand: it is not a translation unit of its own and relies on everything defined above the include.

// --- Present-time upscaler (launcher choice: AMD FSR 1 or Qualcomm SGSR 1) ------------------------------------
// The launcher gives the game a smaller screen (its render resolution) and the Android surface the output size;
// presenting a composited drawable then runs a spatial upscaler instead of the bilinear blit. FSR 1 = EASU into an
// output-size intermediate + RCAS into the swapchain image; SGSR 1 = one pass. Fragment passes (fullscreen
// triangle): any swapchain format works and the tiler keeps each pass in GMEM. All of it is recorded at commit with
// g_vk_cmd_mtx held. Shader sources and licenses: shaders/fsr1_easu.frag, fsr1_rcas.frag, sgsr1.frag.
namespace present_up {

constexpr uint32_t kVs[] = {
#include "shaders/present_fullscreen.vert.spv.inc"
};
constexpr uint32_t kEasu[] = {
#include "shaders/fsr1_easu.frag.spv.inc"
};
constexpr uint32_t kRcas[] = {
#include "shaders/fsr1_rcas.frag.spv.inc"
};
constexpr uint32_t kSgsr[] = {
#include "shaders/sgsr1.frag.spv.inc"
};
constexpr uint32_t kCopy[] = {
#include "shaders/present_copy.frag.spv.inc"
};
enum Fs : uint32_t { kFsEasu = 0, kFsRcas = 1, kFsSgsr = 2, kFsCopy = 3, kFsCount = 4 };

struct Push {
    float con0[4], con1[4], con2[4], con3[4];
    float offset[2];
    float sharp;
    float srgb;
    float rot[4];  // pre-rotation: [0] = 0..3 (none / 90 / 180 / 270 clockwise), [1], [2] = target width, height
};
static_assert(sizeof(Push) == 96, "push constant block must match the present upscaler shaders");

// Swapchain pre-rotation (VkContext::swapchain_rotation): the target rectangle of a picture placed at (x, y) w x h in
// the landscape frame the user sees, inside an image that holds that frame turned `rot` quarter turns clockwise.
// `ext` is the landscape size. Inverse of frag_xy() in the shaders.
VkRect2D rotated_rect(uint32_t rot, VkExtent2D ext, int32_t x, int32_t y, uint32_t w, uint32_t h) {
    const int32_t W = static_cast<int32_t>(ext.width), H = static_cast<int32_t>(ext.height);
    const int32_t iw = static_cast<int32_t>(w), ih = static_cast<int32_t>(h);
    switch (rot) {
        case 1: return {{H - y - ih, x}, {h, w}};
        case 2: return {{W - x - iw, H - y - ih}, {w, h}};
        case 3: return {{y, W - x - iw}, {h, w}};
        default: return {{x, y}, {w, h}};
    }
}
VkExtent2D rotated_extent(uint32_t rot, VkExtent2D ext) {
    return (rot & 1) ? VkExtent2D{ext.height, ext.width} : ext;
}

constexpr uint32_t kSetRing = 32;          // descriptor sets reused round-robin (2 per frame >> frames in flight)
// Sharpness comes from g_present_sharp_fsr / g_present_sharp_sgsr (0..1, set by the launcher and the in-game panel):
constexpr float kRcasMaxStops = 2.0f;      // FSR 1 RCAS: 0 stops = sharpest, 2 = softest; amount 0.9 = 0.2 (default)
constexpr float kSgsrMinEdgeSharp = 1.0f;  // SGSR 1 edge sharpness range 1..2; amount 1.0 = 2.0 (reference value)

bool g_failed = false;
bool g_ready = false;
VkSampler g_smp = VK_NULL_HANDLE;
VkDescriptorSetLayout g_dsl = VK_NULL_HANDLE;
VkPipelineLayout g_layout = VK_NULL_HANDLE;
VkDescriptorPool g_pool = VK_NULL_HANDLE;
VkDescriptorSet g_sets[kSetRing]{};
uint32_t g_set_next = 0;
VkShaderModule g_vs = VK_NULL_HANDLE;
VkShaderModule g_fs[kFsCount]{};
struct PassObjs {
    VkRenderPass rp = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
};
// (fs, target format, final pass, target cleared first)
std::map<std::tuple<uint32_t, VkFormat, bool, bool>, PassObjs> g_passes;
// FSR 1 intermediate (EASU output, output resolution).
vk::VkAllocatedImage g_mid{};
VkImageView g_mid_sample_view = VK_NULL_HANDLE;
VkFramebuffer g_mid_fb = VK_NULL_HANDLE;
VkFormat g_mid_fmt = VK_FORMAT_UNDEFINED;
uint32_t g_mid_w = 0, g_mid_h = 0;

bool ensure_base() {
    if (g_ready) return true;
    if (g_failed || !g_vk) return false;
    g_failed = true;  // until everything below succeeds
    VkDevice dev = g_vk->device();
    auto make_module = [&](const uint32_t* code, size_t bytes, VkShaderModule& out) {
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = bytes;
        smci.pCode = code;
        return vkCreateShaderModule(dev, &smci, nullptr, &out) == VK_SUCCESS;
    };
    bool ok = make_module(kVs, sizeof(kVs), g_vs) && make_module(kEasu, sizeof(kEasu), g_fs[kFsEasu]) &&
              make_module(kRcas, sizeof(kRcas), g_fs[kFsRcas]) && make_module(kSgsr, sizeof(kSgsr), g_fs[kFsSgsr]) &&
              make_module(kCopy, sizeof(kCopy), g_fs[kFsCopy]);
    if (ok) {
        VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        sci.magFilter = VK_FILTER_LINEAR;
        sci.minFilter = VK_FILTER_LINEAR;
        sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sci.addressModeU = sci.addressModeV = sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.maxLod = 0.0f;
        ok = vkCreateSampler(dev, &sci, nullptr, &g_smp) == VK_SUCCESS;
    }
    if (ok) {
        VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT,
                                       nullptr};
        VkDescriptorSetLayoutCreateInfo dlci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        dlci.bindingCount = 1;
        dlci.pBindings = &b;
        ok = vkCreateDescriptorSetLayout(dev, &dlci, nullptr, &g_dsl) == VK_SUCCESS;
    }
    if (ok) {
        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
        VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        plci.setLayoutCount = 1;
        plci.pSetLayouts = &g_dsl;
        plci.pushConstantRangeCount = 1;
        plci.pPushConstantRanges = &pcr;
        ok = vkCreatePipelineLayout(dev, &plci, nullptr, &g_layout) == VK_SUCCESS;
    }
    if (ok) {
        const VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSetRing};
        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = kSetRing;
        dpci.poolSizeCount = 1;
        dpci.pPoolSizes = &ps;
        ok = vkCreateDescriptorPool(dev, &dpci, nullptr, &g_pool) == VK_SUCCESS;
    }
    if (ok) {
        VkDescriptorSetLayout layouts[kSetRing];
        for (auto& l : layouts) l = g_dsl;
        VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        dsai.descriptorPool = g_pool;
        dsai.descriptorSetCount = kSetRing;
        dsai.pSetLayouts = layouts;
        ok = vkAllocateDescriptorSets(dev, &dsai, g_sets) == VK_SUCCESS;
    }
    if (!ok) {
        CYP_LOGE(kTag, "Present upscaler: Vulkan setup failed; falling back to the bilinear blit");
        return false;
    }
    g_failed = false;
    g_ready = true;
    return true;
}

// Render pass + pipeline drawing `fs` into a `fmt` target. Final pass: the swapchain image (PRESENT_SRC afterwards),
// cleared black first only when the picture leaves bars (`clear`): a picture that covers the whole image overwrites
// every pixel, and the clear was one more full-size write of the swapchain image per frame. Otherwise the
// intermediate (contents discarded, sampled afterwards).
const PassObjs* pass_objs(uint32_t fs, VkFormat fmt, bool final_pass, bool clear) {
    clear = clear && final_pass;
    const auto key = std::make_tuple(fs, fmt, final_pass, clear);
    if (auto it = g_passes.find(key); it != g_passes.end()) return &it->second;
    VkDevice dev = g_vk->device();
    PassObjs po;
    VkAttachmentDescription ad{};
    ad.format = fmt;
    ad.samples = VK_SAMPLE_COUNT_1_BIT;
    ad.loadOp = clear ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ad.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ad.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ad.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ad.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ad.finalLayout = final_pass ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkAttachmentReference cref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &cref;
    VkSubpassDependency deps[2]{};
    // In: the acquire semaphore wait (COLOR_ATTACHMENT_OUTPUT) / the previous frame's read of the intermediate.
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    // Out: present (final) or the next pass sampling the intermediate.
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    deps[1].dstStageMask = final_pass ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    deps[1].dstAccessMask = final_pass ? 0 : VK_ACCESS_SHADER_READ_BIT;
    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = 1;
    rpci.pAttachments = &ad;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = 2;
    rpci.pDependencies = deps;
    if (vkCreateRenderPass(dev, &rpci, nullptr, &po.rp) != VK_SUCCESS) return nullptr;

    VkPipelineShaderStageCreateInfo st[2]{};
    st[0] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, g_vs, "main",
             nullptr};
    st[1] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, g_fs[fs],
             "main", nullptr};
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT |
                         VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;
    const VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    ds.dynamicStateCount = 2;
    ds.pDynamicStates = dyn;
    VkGraphicsPipelineCreateInfo gpci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gpci.stageCount = 2;
    gpci.pStages = st;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &ds;
    gpci.layout = g_layout;
    gpci.renderPass = po.rp;
    if (vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, nullptr, &po.pipe) != VK_SUCCESS) {
        vkDestroyRenderPass(dev, po.rp, nullptr);
        return nullptr;
    }
    return &g_passes.emplace(key, po).first->second;
}

// FSR 1 intermediate of w x h. A resize only happens with a new swapchain size; the old image is left alive (it may
// still be read by in-flight frames; see docs/workarounds.md).
bool ensure_mid(uint32_t w, uint32_t h, VkFormat fmt, VkRenderPass rp) {
    if (g_mid.image != VK_NULL_HANDLE && g_mid_w == w && g_mid_h == h && g_mid_fmt == fmt) return true;
    vk::VkAllocatedImage img{};
    if (!g_vk->create_image(w, h, 1, 1, fmt, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                            VK_IMAGE_ASPECT_COLOR_BIT, img)) {
        return false;
    }
    VkImageView sv = create_2d_array_view(img.image, fmt, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
    if (sv == VK_NULL_HANDLE) return false;
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = rp;
    fbci.attachmentCount = 1;
    fbci.pAttachments = &img.view;
    fbci.width = w;
    fbci.height = h;
    fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(g_vk->device(), &fbci, nullptr, &fb) != VK_SUCCESS) return false;
    g_mid = img;
    g_mid_sample_view = sv;
    g_mid_fb = fb;
    g_mid_fmt = fmt;
    g_mid_w = w;
    g_mid_h = h;
    return true;
}

VkFramebuffer swap_fb(VkRenderPass rp, VkImageView view, VkExtent2D ext) {
    std::vector<uint64_t> key{reinterpret_cast<uint64_t>(rp), ext.width, ext.height, reinterpret_cast<uint64_t>(view)};
    std::lock_guard fb_lock(g_rp_fb_mtx);  // render pass begin uses the cache in recording mode
    if (auto it = g_fb_cache.find(key); it != g_fb_cache.end()) return it->second;
    VkFramebufferCreateInfo fbci{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbci.renderPass = rp;
    fbci.attachmentCount = 1;
    fbci.pAttachments = &view;
    fbci.width = ext.width;
    fbci.height = ext.height;
    fbci.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    if (vkCreateFramebuffer(g_vk->device(), &fbci, nullptr, &fb) != VK_SUCCESS) return VK_NULL_HANDLE;
    g_stat_fb_created.fetch_add(1, std::memory_order_relaxed);
    g_fb_cache.emplace(std::move(key), fb);  // purged with the swapchain (purge_swapchain_fb_cache_locked)
    return fb;
}

void draw_pass(VkCommandBuffer cmd, const PassObjs& po, VkFramebuffer fb, VkExtent2D fb_ext, VkImageView src_view,
               VkImageLayout src_layout, int32_t ox, int32_t oy, uint32_t w, uint32_t h, const Push& pc) {
    VkDescriptorSet set = g_sets[g_set_next];
    g_set_next = (g_set_next + 1) % kSetRing;
    VkDescriptorImageInfo ii{g_smp, src_view, src_layout};
    VkWriteDescriptorSet wds{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    wds.dstSet = set;
    wds.descriptorCount = 1;
    wds.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    wds.pImageInfo = &ii;
    vkUpdateDescriptorSets(g_vk->device(), 1, &wds, 0, nullptr);
    const VkClearValue clear{};  // black, alpha 0 (the swapchain is opaque)
    VkRenderPassBeginInfo rpbi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    rpbi.renderPass = po.rp;
    rpbi.framebuffer = fb;
    rpbi.renderArea = {{0, 0}, fb_ext};
    rpbi.clearValueCount = 1;
    rpbi.pClearValues = &clear;
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    const VkViewport vp{static_cast<float>(ox), static_cast<float>(oy), static_cast<float>(w), static_cast<float>(h),
                        0.0f, 1.0f};
    const VkRect2D sc{{ox, oy}, {w, h}};
    vkCmdSetViewport(cmd, 0, 1, &vp);
    vkCmdSetScissor(cmd, 0, 1, &sc);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, po.pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_layout, 0, 1, &set, 0, nullptr);
    vkCmdPushConstants(cmd, g_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(cmd);
}

// Records the upscale of `src` (sw x sh) into swapchain image `view` at (ox, oy) dw x dh. Returns false when the
// upscaler cannot run (the caller then blits). Caller holds g_vk_cmd_mtx.
// `ext`, (ox, oy), dw x dh are in the landscape frame the user sees; `rot` is the swapchain's pre-rotation (the image
// is rotated_extent(rot, ext)). `upscale`: the picture is enlarged and the launcher's upscaler may run. With a
// rotation and no upscaler the picture is drawn with the plain bilinear copy shader (a blit cannot turn it).
bool record(CypMTLCommandBuffer* cb, CypMTLTexture* src, VkImageView swap_view, VkExtent2D ext, int32_t ox, int32_t oy,
            uint32_t dw, uint32_t dh, uint32_t rot, bool upscale) {
    uint32_t mode = upscale ? g_present_mode.load(std::memory_order_relaxed) : 0;
    if (mode != 1 && mode != 2) mode = rot != 0 ? 3 : 0;
    if (mode == 0 || src->array_view == VK_NULL_HANDLE || !ensure_base()) return false;
    const VkExtent2D img_ext = rotated_extent(rot, ext);
    const VkRect2D dst = rotated_rect(rot, ext, ox, oy, dw, dh);
    const float rot_pc[4] = {static_cast<float>(rot), static_cast<float>(img_ext.width),
                             static_cast<float>(img_ext.height), 0.0f};
    const float amount = std::clamp((mode == 1 ? g_present_sharp_fsr : g_present_sharp_sgsr)
                                        .load(std::memory_order_relaxed), 0.0f, 1.0f);
    // FSR 1: RCAS "sharpness" in stops (exp2(-stops) goes to the shader); SGSR 1: its EdgeSharpness.
    const float sharp = mode == 1 ? std::exp2(-kRcasMaxStops * (1.0f - amount)) : kSgsrMinEdgeSharp + amount;
    {
        // The panel's slider sends many values while it is dragged: one line a second at most.
        static float s_logged = -1.0f;
        static uint32_t s_logged_mode = 0;
        static int64_t s_logged_ns = 0;
        const int64_t now = mono_now_ns();
        if (mode != 3 && (amount != s_logged || mode != s_logged_mode) && now - s_logged_ns > 1'000'000'000LL) {
            CYP_LOGI(kTag, "Present upscaler %s: sharpness %.0f%% (%s %.2f)", mode == 1 ? "FSR 1" : "SGSR 1",
                     static_cast<double>(amount) * 100.0, mode == 1 ? "RCAS stops" : "edge sharpness",
                     static_cast<double>(mode == 1 ? kRcasMaxStops * (1.0f - amount) : sharp));
            s_logged = amount;
            s_logged_mode = mode;
            s_logged_ns = now;
        }
    }
    const uint32_t sw = std::max(1u, src->vk_img.width), sh = std::max(1u, src->vk_img.height);
    const VkFormat sc_fmt = g_vk->swapchain_format();
    const bool src_srgb = srgb_to_unorm(src->vk_img.format) != src->vk_img.format;
    const bool dst_srgb = srgb_to_unorm(sc_fmt) != sc_fmt;
    const bool fsr = mode == 1;
    // Bars around the picture (aspect differs from the swapchain's) need the black clear; a full cover does not.
    const bool covers = ox == 0 && oy == 0 && dw == ext.width && dh == ext.height;
    const PassObjs* final_po = pass_objs(fsr ? kFsRcas : mode == 2 ? kFsSgsr : kFsCopy, sc_fmt, true, !covers);
    // Linear values (sRGB drawable) keep 16 bits in the intermediate; gamma-encoded ones fit 8.
    const VkFormat mid_fmt = src_srgb ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    const PassObjs* mid_po = fsr ? pass_objs(kFsEasu, mid_fmt, false, false) : nullptr;
    if (!final_po || (fsr && (!mid_po || !ensure_mid(dw, dh, mid_fmt, mid_po->rp)))) {
        static std::atomic<uint32_t> s_warn{0};
        if (s_warn.fetch_add(1, std::memory_order_relaxed) < 3) {
            CYP_LOGW(kTag, "Present upscaler: pipeline / intermediate creation failed; bilinear blit used");
        }
        return false;
    }
    VkFramebuffer sfb = swap_fb(final_po->rp, swap_view, img_ext);
    if (sfb == VK_NULL_HANDLE) return false;
    {
        static uint64_t s_last = 0;
        const uint64_t key = (static_cast<uint64_t>(sw) << 48) ^ (static_cast<uint64_t>(sh) << 32) ^
                             (static_cast<uint64_t>(dw) << 16) ^ dh ^ (static_cast<uint64_t>(mode) << 60) ^
                             (static_cast<uint64_t>(rot) << 58);
        if (key != s_last) {
            s_last = key;
            CYP_LOGI(kTag, "Present %s: %ux%u -> %ux%u at (%d,%d) in swapchain %ux%u (src VkFormat %d%s, "
                     "swapchain VkFormat %d), swapchain image %s; pre-rotation %u deg (image %ux%u, target rect "
                     "(%d,%d) %ux%u)",
                     fsr ? "upscaler FSR 1 (EASU + RCAS)" : mode == 2 ? "upscaler SGSR 1" : "bilinear copy (shader)",
                     sw, sh, dw, dh, ox, oy, ext.width, ext.height, static_cast<int>(src->vk_img.format),
                     src_srgb ? " sRGB" : "", static_cast<int>(sc_fmt),
                     covers ? "not cleared (fully covered)" : "cleared for the bars", rot * 90, img_ext.width,
                     img_ext.height, dst.offset.x, dst.offset.y, dst.extent.width, dst.extent.height);
        }
    }
    VkCommandBuffer cmd = cb->cmd;
    const VkImageLayout src_home = src->vk_img.current_layout;
    // Every earlier write of the frame into the drawable -> fragment shader reads.
    VkImageMemoryBarrier ib{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    ib.image = src->vk_img.image;
    ib.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, std::max(1u, src->vk_img.mip_levels), 0,
                           std::max(1u, src->vk_img.array_layers)};
    ib.oldLayout = src_home;
    ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ib.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &ib);
    Push pc{};
    pc.srgb = (src_srgb && !dst_srgb) ? 1.0f : 0.0f;
    std::memcpy(pc.rot, rot_pc, sizeof(pc.rot));
    if (fsr) {
        // FsrEasuCon(viewport = input size = sw x sh, output = dw x dh).
        const float isx = 1.0f / static_cast<float>(sw), isy = 1.0f / static_cast<float>(sh);
        const float scx = static_cast<float>(sw) / static_cast<float>(dw);
        const float scy = static_cast<float>(sh) / static_cast<float>(dh);
        const Push e{{scx, scy, 0.5f * scx - 0.5f, 0.5f * scy - 0.5f}, {isx, isy, isx, -isy}, {-isx, 2.0f * isy, isx,
                     2.0f * isy}, {0.0f, 4.0f * isy, 0.0f, 0.0f}, {0.0f, 0.0f}, 0.0f, 0.0f};
        draw_pass(cmd, *mid_po, g_mid_fb, {dw, dh}, src->array_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0, 0, dw,
                  dh, e);
        pc.offset[0] = static_cast<float>(ox);
        pc.offset[1] = static_cast<float>(oy);
        pc.sharp = sharp;
        draw_pass(cmd, *final_po, sfb, img_ext, g_mid_sample_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  dst.offset.x, dst.offset.y, dst.extent.width, dst.extent.height, pc);
    } else {
        pc.con0[0] = 1.0f / static_cast<float>(dw);
        pc.con0[1] = 1.0f / static_cast<float>(dh);
        pc.con1[0] = 1.0f / static_cast<float>(sw);
        pc.con1[1] = 1.0f / static_cast<float>(sh);
        pc.con1[2] = static_cast<float>(sw);
        pc.con1[3] = static_cast<float>(sh);
        pc.offset[0] = static_cast<float>(ox);
        pc.offset[1] = static_cast<float>(oy);
        pc.sharp = sharp;
        // SGSR 1 and the plain copy (con0 = 1 / output size is all the copy reads).
        draw_pass(cmd, *final_po, sfb, img_ext, src->array_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                  dst.offset.x, dst.offset.y, dst.extent.width, dst.extent.height, pc);
    }
    // Drawable back home; the next frame's writes into it wait for these reads.
    ib.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ib.newLayout = src_home;
    ib.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    ib.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    if (ib.newLayout == VK_IMAGE_LAYOUT_UNDEFINED) ib.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr,
                         0, nullptr, 1, &ib);
    src->vk_img.current_layout = ib.newLayout;
    // The game's own descriptor set / pipeline / dynamic state must be re-sent by its next draw.
    cb->graphics_desc_bound = false;
    cb->raster_owner = nullptr;
    return true;
}

}  // namespace present_up

// Presenting a composited drawable: copy the game's frame into the acquired swapchain image, scaled to fit
// (aspect kept) and centered, black elsewhere. Recorded at commit (g_vk_cmd_mtx held), so it follows every
// encoder of this command buffer; cb waits on the acquire semaphore at COLOR_ATTACHMENT_OUTPUT, which the
// first barrier chains to.
//
// `src` is the drawable's offscreen texture, or (frame generation) a generated frame of the same size on its way
// into a swapchain image of its own.
void record_composite_into(CypMTLCommandBuffer* cb, CypMTLTexture* src, uint32_t image_index, VkImage swap_image,
                           VkExtent2D ext, uint64_t drawable_id) {
    if (!cb || cb->cmd == VK_NULL_HANDLE || !src || src->vk_img.image == VK_NULL_HANDLE ||
        swap_image == VK_NULL_HANDLE) {
        return;
    }
    {
        // Swapchain rebuilt since the acquire (surface restored): its old images are gone.
        const auto& imgs = g_vk->swapchain_images();
        if (image_index >= imgs.size() || imgs[image_index] != swap_image) {
            CYP_LOGW(kTag, "Present composite skipped: swapchain was recreated after drawable %llu was acquired",
                     static_cast<unsigned long long>(drawable_id));
            return;
        }
    }
    const uint32_t sw = std::max(1u, src->vk_img.width), sh = std::max(1u, src->vk_img.height);
    uint32_t dw = ext.width, dh = ext.height;
    if (static_cast<uint64_t>(sw) * ext.height <= static_cast<uint64_t>(sh) * ext.width) {
        dw = std::max(1u, static_cast<uint32_t>(static_cast<uint64_t>(sw) * ext.height / sh));
    } else {
        dh = std::max(1u, static_cast<uint32_t>(static_cast<uint64_t>(sh) * ext.width / sw));
    }
    // 854x480 is not exactly 16:9: the fit into 1920x1080 came out as 1920x1079 with a black row (log 204307). A
    // difference of up to two pixels is rounding, not letterboxing: fill the target.
    if (ext.width - dw <= 2) dw = ext.width;
    if (ext.height - dh <= 2) dh = ext.height;
    const int32_t ox = static_cast<int32_t>((ext.width - dw) / 2);
    const int32_t oy = static_cast<int32_t>((ext.height - dh) / 2);
    g_present_src_dst.store((static_cast<uint64_t>(sw & 0xFFFF) << 48) | (static_cast<uint64_t>(sh & 0xFFFF) << 32) |
                                (static_cast<uint64_t>(dw & 0xFFFF) << 16) | (dh & 0xFFFF),
                            std::memory_order_relaxed);
    {
        static uint64_t s_last = 0;
        const uint64_t key = (static_cast<uint64_t>(sw) << 48) ^ (static_cast<uint64_t>(sh) << 32) ^
                             (static_cast<uint64_t>(ext.width) << 16) ^ ext.height;
        if (key != s_last) {
            s_last = key;
            CYP_LOGI(kTag, "Present composite: drawable %ux%u -> %ux%u at (%d,%d) in swapchain %ux%u", sw, sh, dw, dh,
                     ox, oy, ext.width, ext.height);
        }
    }
    const uint32_t rot = g_vk->swapchain_rotation();
    if (dw > sw || dh > sh || rot != 0) {
        // Upscaling: FSR 1 / SGSR 1 when the launcher chose one (falls through to the blit otherwise). A pre-rotated
        // swapchain always takes this path (the shader copy when no upscaler runs): a blit cannot turn the picture.
        const auto& views = g_vk->swapchain_views();
        if (image_index < views.size() &&
            present_up::record(cb, src, views[image_index], ext, ox, oy, dw, dh, rot, dw > sw || dh > sh)) {
            return;
        }
        if (rot != 0) {
            // Nothing can put the picture into the turned image: leave it black (the next frame tries again).
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 3) {
                CYP_LOGE(kTag, "Present composite: the pre-rotated swapchain needs the shader path, which failed "
                         "(drawable %ux%u, sampled view %s): frame left black; marker cyport_no_prerotate turns "
                         "pre-rotation off", sw, sh, src->array_view != VK_NULL_HANDLE ? "present" : "missing");
            }
            VkImageMemoryBarrier sb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
            sb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            sb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            sb.image = swap_image;
            sb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            sb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            sb.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            sb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &sb);
            const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
            vkCmdClearColorImage(cb->cmd, swap_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1,
                                 &sb.subresourceRange);
            sb.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            sb.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
            sb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            sb.dstAccessMask = 0;
            vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                                 nullptr, 0, nullptr, 1, &sb);
            return;
        }
    }
    const VkImageLayout src_home = src->vk_img.current_layout;
    cmd_transition_image(cb->cmd, src->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, src->vk_img.mip_levels,
                         src->vk_img.array_layers, src_home, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);

    VkImageMemoryBarrier bar{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar.image = swap_image;
    bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // previous contents are discarded
    bar.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    bar.srcAccessMask = 0;
    bar.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                         0, nullptr, 0, nullptr, 1, &bar);
    if (dw != ext.width || dh != ext.height) {
        const VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
        vkCmdClearColorImage(cb->cmd, swap_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1,
                             &bar.subresourceRange);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0,
                             nullptr, 0, nullptr);
    }
    const VkFormat sc_fmt = g_vk->swapchain_format();
    if (src->vk_img.format == sc_fmt && dw == sw && dh == sh) {
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstOffset = {ox, oy, 0};
        ic.extent = {sw, sh, 1};
        vkCmdCopyImage(cb->cmd, src->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swap_image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
    } else {
        VkImageBlit ib{};
        ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ib.srcOffsets[1] = {static_cast<int32_t>(sw), static_cast<int32_t>(sh), 1};
        ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ib.dstOffsets[0] = {ox, oy, 0};
        ib.dstOffsets[1] = {ox + static_cast<int32_t>(dw), oy + static_cast<int32_t>(dh), 1};
        vkCmdBlitImage(cb->cmd, src->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, swap_image,
                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib,
                       (dw == sw && dh == sh) ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    }
    // Swapchain image -> present (the render-done semaphore signal waits for all of this submission).
    bar.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    bar.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
    bar.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar.dstAccessMask = 0;
    VkImageMemoryBarrier back{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    back.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    back.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    back.image = src->vk_img.image;
    back.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, std::max(1u, src->vk_img.mip_levels), 0,
                             std::max(1u, src->vk_img.array_layers)};
    back.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    back.newLayout = src_home;
    back.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    back.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    VkImageMemoryBarrier both[2]{bar, back};
    // dst ALL_COMMANDS: the next frame's writes into the offscreen texture wait for this copy.
    vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0,
                         nullptr, 2, both);
    src->vk_img.current_layout = src_home;
}

void record_drawable_composite(CypMTLCommandBuffer* cb, CypCAMetalDrawable* d) {
    record_composite_into(cb, d->texture, d->image_index, d->swap_image, d->swap_extent, d->drawable_id);
}

// --- Frame generation (LSFG) at present ------------------------------------------------------------------------
// With frame generation on (graphics/framegen/lsfg_host.hpp) a presented composited drawable gives two or three
// swapchain images instead of one: the engine takes the game's frame N, builds the frames that lie between N-1 and
// N into storage images of ours, and each of them goes through the same composite / upscaler path into a swapchain
// image of its own, all in the presenting command buffer. present_after_commit then shows the generated frames
// first and frame N itself a fraction of the frame period later (fg_pacer): interpolation costs one output interval
// of latency by construction.
//
// vkAcquireNextImageKHR and vkQueuePresentKHR must not run at once on one swapchain. Presents come from the
// presenting thread and, with frame generation (LSFG or the game's own), from the pacer thread on its own schedule, so
// g_swapchain_op_mtx serialises the two, and the drawable's acquire always polls with a short timeout instead of
// blocking inside the lock: a present waiting for the lock (which is what frees an image) runs between the attempts.
std::mutex g_swapchain_op_mtx;

bool acquire_drawable_image(uint32_t& idx, VkSemaphore sem, VkResult& res) {
    for (;;) {
        {
            std::lock_guard slock(g_swapchain_op_mtx);
            if (g_vk->acquire_next_image(idx, sem, &res, 2'000'000)) return true;
        }
        if (res != VK_TIMEOUT && res != VK_NOT_READY) return false;
        if (g_surface_lost.load(std::memory_order_acquire)) return false;
        std::this_thread::yield();
    }
}

namespace fg_present {

constexpr uint32_t kMaxGen = 2;  // x3: two generated frames per game frame
// One attempt at a swapchain image for a generated frame. The swapchain is FIFO: an image comes free when the
// display takes a queued one, i.e. once per refresh, so the whole wait is one refresh interval plus a margin
// (plan()). It is cut into short attempts because the lock that serialises acquire and present is held during each,
// and the pacer's present of the previous real frame must get in between them. (0.1.100 waited 4 ms in total, under
// the recording lock: on the phone 1334 of 3274 generated frames were left out for lack of an image.)
constexpr uint64_t kAcquireSliceNs = 2'000'000;

struct Target {
    vk::VkAllocatedImage img{};
    CypMTLTexture* tex = nullptr;  // what the composite path samples / blits from
};
Target g_targets[kMaxGen];
uint32_t g_target_w = 0, g_target_h = 0;

// Generated frames of the command buffer being committed: filled by plan() before the recording lock is taken,
// recorded by record() under it.
struct Frame {
    bool engine_fed = false;  // the engine has a chain for this frame: record() must run its passes
    uint32_t planned = 0;     // frames the engine wanted to generate
    uint32_t count = 0;       // swapchain images acquired for them (each one must be drawn and presented)
    uint32_t image_index[kMaxGen]{};
    VkSemaphore acquire_sem[kMaxGen]{};
    VkSemaphore done_sem[kMaxGen]{};
};

// Storage images the engine generates into (R8G8B8A8_UNORM: the format its capability check probed). A new render
// size replaces them once the GPU is idle.
bool ensure_targets(uint32_t w, uint32_t h) {
    if (g_targets[0].img.image != VK_NULL_HANDLE && g_target_w == w && g_target_h == h) return true;
    VkDevice dev = g_vk->device();
    if (g_targets[0].img.image != VK_NULL_HANDLE) {
        std::lock_guard qlock(g_vk->queue_mutex());
        vkDeviceWaitIdle(dev);
    }
    framegen::forget_targets();  // the engine's descriptor sets name the old views
    for (Target& t : g_targets) {
        if (t.tex && t.tex->array_view != VK_NULL_HANDLE) {
            vkDestroyImageView(dev, t.tex->array_view, nullptr);
            t.tex->array_view = VK_NULL_HANDLE;
        }
        if (t.img.image != VK_NULL_HANDLE) g_vk->destroy_image(t.img);
        t.img = {};
    }
    g_target_w = g_target_h = 0;
    for (Target& t : g_targets) {
        if (!g_vk->create_image(w, h, 1, 1, VK_FORMAT_R8G8B8A8_UNORM,
                                VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                    VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, t.img)) {
            CYP_LOGE(kTag, "Frame generation: %ux%u target image creation failed; frames go out without generation",
                     w, h);
            return false;
        }
        if (!t.tex) t.tex = alloc_with_defaults<CypMTLTexture>(g_cls_texture);
        t.tex->vk_img = t.img;
        t.tex->array_view = create_2d_array_view(t.img.image, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
        t.tex->mtl_pixel_format = 70;  // RGBA8Unorm
        t.tex->width = w;
        t.tex->height = h;
        if (t.tex->array_view == VK_NULL_HANDLE) return false;
    }
    g_target_w = w;
    g_target_h = h;
    CYP_LOGI(kTag, "Frame generation: %u target images of %ux%u (R8G8B8A8_UNORM)", kMaxGen, w, h);
    return true;
}

// Before the recording lock (cb_commit, the presenting thread): asks the engine how many frames it will generate
// for the composited drawable this command buffer presents, and acquires a swapchain image for each. The wait for
// an image may take a display refresh, which is why it must not happen under the recording lock (it would stop
// every thread that records). The engine's own state is only ever touched from the presenting thread.
void plan(CypMTLCommandBuffer* cb, Frame& out) {
    CypCAMetalDrawable* d = cb->pending_present;
    if (!d || !d->composite || !framegen::armed()) return;
    {
        // The game's own frame generation is running: its presents already alternate generated and real frames, and
        // generating more from them would make frames out of generated frames. LSFG stays out until it stops, then
        // starts from a fresh history (its last frame is from before the pause).
        static bool s_held = false;
        if (game_fg::active(mono_now_ns())) {
            if (!s_held) {
                s_held = true;
                CYP_LOGI(kTag, "Frame generation (%s): paused while the game's own frame generation runs",
                         framegen::engine_name());
            }
            return;
        }
        if (s_held) {
            s_held = false;
            framegen::reset_history();
            CYP_LOGI(kTag, "Frame generation (%s): resumed (the game's frame generation stopped)",
                     framegen::engine_name());
        }
    }
    CypMTLTexture* src = d->texture;
    if (!src || src->vk_img.image == VK_NULL_HANDLE || cb->cmd == VK_NULL_HANDLE) return;
    if (d->swap_gen != g_swapchain_gen.load(std::memory_order_relaxed)) return;  // its swapchain is gone
    const uint32_t w = src->vk_img.width, h = src->vk_img.height;
    // An sRGB drawable is fed as it is stored (encoded values): the engine works on display-referred colour.
    const VkFormat fmt = srgb_to_unorm(src->vk_img.format);
    uint32_t planned = framegen::begin_frame(g_vk, w, h, fmt, kMaxGen);
    out.engine_fed = framegen::chain_ready();
    if (!out.engine_fed) return;
    if (planned > 0 && !ensure_targets(w, h)) planned = 0;
    out.planned = planned;

    VkDevice dev = g_vk->device();
    const int64_t budget_ns = framegen::display_period_ns() + 1'000'000;
    for (uint32_t got = 0; got < planned; ++got) {
        VkSemaphoreCreateInfo smci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkSemaphore sem = VK_NULL_HANDLE;
        if (vkCreateSemaphore(dev, &smci, nullptr, &sem) != VK_SUCCESS) break;
        uint32_t idx = 0;
        VkResult res = VK_SUCCESS;
        bool acquired = false;
        const int64_t deadline = mono_now_ns() + budget_ns;
        for (;;) {
            {
                std::lock_guard slock(g_swapchain_op_mtx);
                acquired = g_vk->acquire_next_image(idx, sem, &res, kAcquireSliceNs);
            }
            if (acquired || (res != VK_TIMEOUT && res != VK_NOT_READY) || mono_now_ns() >= deadline) break;
        }
        if (!acquired) {
            vkDestroySemaphore(dev, sem, nullptr);
            static std::atomic<uint64_t> s_miss{0};
            const uint64_t n = s_miss.fetch_add(1, std::memory_order_relaxed) + 1;
            if (n <= 3 || (n & (n - 1)) == 0) {
                CYP_LOGW(kTag, "Frame generation: no swapchain image for a generated frame within %.1f ms (VkResult %d, "
                         "x%llu): the frame is left out", static_cast<double>(budget_ns) / 1e6, static_cast<int>(res),
                         static_cast<unsigned long long>(n));
            }
            break;
        }
        out.image_index[got] = idx;
        out.acquire_sem[got] = sem;
        out.count = got + 1;
    }
}

// Under the recording lock (cb_commit_locked): the engine's passes for drawable `d` (about to be composited by the
// caller) and, for every swapchain image plan() acquired, the generated frame composited into it.
void record(CypMTLCommandBuffer* cb, CypCAMetalDrawable* d, Frame& out) {
    if (!out.engine_fed) return;
    CypMTLTexture* src = d->texture;
    const uint32_t got = out.count;
    const auto& imgs = g_vk->swapchain_images();
    auto swap_image = [&](uint32_t g) {
        return out.image_index[g] < imgs.size() ? imgs[out.image_index[g]] : VkImage{VK_NULL_HANDLE};
    };
    const VkImageLayout home = src->vk_img.current_layout;
    if (home == VK_IMAGE_LAYOUT_UNDEFINED) {
        // Nothing was ever rendered into the drawable: nothing to interpolate. The images plan() acquired still
        // have to be drawn and presented, so they show what the frame itself will show.
        for (uint32_t g = 0; g < got; ++g) {
            record_composite_into(cb, src, out.image_index[g], swap_image(g), d->swap_extent, d->drawable_id);
        }
        framegen::reset_history();
        framegen::note_frame(0, out.planned);
        return;
    }
    const uint32_t w = src->vk_img.width, h = src->vk_img.height;

    // The engine copies the frame out of `src` in GENERAL (and leaves it there).
    cmd_transition_image(cb->cmd, src->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, src->vk_img.mip_levels,
                         src->vk_img.array_layers, home, VK_IMAGE_LAYOUT_GENERAL);
    framegen::process(cb->cmd, src->vk_img.image, w, h, got);
    for (uint32_t g = 0; g < got; ++g) {
        Target& t = g_targets[g];
        // The target: its old contents go; the previous frame's composite (sampling or blit) read it last.
        VkImageMemoryBarrier tb{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        tb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        tb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        tb.image = t.img.image;
        tb.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        tb.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        tb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        tb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT;
        // LSFG and Win-FG write the target from a compute shader, WFG with a blit.
        tb.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        vkCmdPipelineBarrier(cb->cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                             nullptr, 1, &tb);
        framegen::generate(cb->cmd, g, g, t.img.image, t.img.view, w, h);
        t.tex->vk_img.current_layout = VK_IMAGE_LAYOUT_GENERAL;
        // Its writes are waited for by the composite's own first barrier (GENERAL -> read, all stages, shader and
        // transfer writes).
        record_composite_into(cb, t.tex, out.image_index[g], swap_image(g), d->swap_extent, d->drawable_id);
    }
    cmd_transition_image(cb->cmd, src->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, src->vk_img.mip_levels,
                         src->vk_img.array_layers, VK_IMAGE_LAYOUT_GENERAL, home);
    framegen::note_frame(got, out.planned - got);
    // The engine bound its own compute pipelines and descriptor sets.
    cb->graphics_desc_bound = false;
    cb->raster_owner = nullptr;
}

}  // namespace fg_present
