// metal_runtime.cpp, part: Vulkan format helpers, render target views, barriers.
// Depth / stencil / sRGB / view-compatibility helpers, render target views, BarrierSite counting and the
// barrier helpers.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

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

// sRGB formats and their UNORM bit-compatible twin (Metal's *_sRGB <-> plain pixel-format views). The same pairs are
// the two-entry format list of vk::VkContext::create_image; R8 / RG8 sRGB are not paired (yet).
VkFormat srgb_to_unorm(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
        case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case VK_FORMAT_BC2_SRGB_BLOCK: return VK_FORMAT_BC2_UNORM_BLOCK;
        case VK_FORMAT_BC3_SRGB_BLOCK: return VK_FORMAT_BC3_UNORM_BLOCK;
        case VK_FORMAT_BC7_SRGB_BLOCK: return VK_FORMAT_BC7_UNORM_BLOCK;
        default: return f;
    }
}
// The other member of `f`'s sRGB / UNORM pair (srgb_to_unorm), or `f` itself when it has none.
VkFormat srgb_twin(VkFormat f) {
    switch (f) {
        case VK_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_SRGB;
        case VK_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_SRGB;
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
        case VK_FORMAT_BC2_UNORM_BLOCK: return VK_FORMAT_BC2_SRGB_BLOCK;
        case VK_FORMAT_BC3_UNORM_BLOCK: return VK_FORMAT_BC3_SRGB_BLOCK;
        case VK_FORMAT_BC7_UNORM_BLOCK: return VK_FORMAT_BC7_SRGB_BLOCK;
        default: return srgb_to_unorm(f);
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
    // a depth/stencil texture has the depth aspect only, an attachment needs every aspect of the format). A view
    // texture of a MUTABLE_FORMAT image shares the image's own view, which is in the image's format, not in the view's
    // (img.format): it gets a view of its own below.
    const bool is_ds = vk_format_is_depth(img.format);
    const bool view_in_image_format = tex->view_levels == 0 || !(tex->mutable_srgb || tex->mutable_any);
    if (tex->is_swapchain_image || (!is_ds && img.mip_levels == 1 && img.array_layers == 1 && view_in_image_format)) {
        return img.view;
    }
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
// Counted per thread (HotStat kHotBarrier0 + site; also kHotXferBarriersSkipped, kHotVbCalls, kHotVbBindings).
static_assert(kBarSiteCount == kHotBarrierSites, "HotStat barrier range must match BarrierSite");
inline void count_barrier(BarrierSite s) { hot_add(kHotBarrier0 + static_cast<uint32_t>(s)); }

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
