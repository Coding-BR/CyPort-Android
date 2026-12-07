// metal_runtime.cpp, part: Render passes and the render command encoder.
// Render pass setup and cache, encoder state setters, raster state, vertex buffers, draw push constants.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

void flush_compute_writes_locked(CypMTLCommandBuffer* cb) CYP_REQUIRES_SHARED(g_vk_cmd_mtx);
void upload_run_close_locked(CypMTLCommandBuffer* cb) CYP_REQUIRES_SHARED(g_vk_cmd_mtx);

// Game frame generation (metal_runtime_mtlfx.inl, fg_snap; 0.1.201): a render pass that writes one of the game
// interpolator's HUD-free colour textures ties that colour to the newest depth / motion snapshot (taken at the MetalFX
// upscaler's encode, or here from the interpolator's depth when there is no upscaler). fg_snap_on(): the game's frame
// generation is running; fg_snap_watched(): `img` is one of its colour textures; fg_snap_tag(): no RecGuard held (it
// may record a snapshot and takes one itself then).
bool fg_snap_on();
bool fg_snap_watched(VkImage img);
void fg_snap_tag(CypMTLCommandBuffer* cb, VkImage color);
void fg_snap_note_velocity(CypMTLTexture* depth, CypMTLTexture* motion);
void fg_snap_note_velocity_viewport(uint32_t cw, uint32_t ch);

// Per-attachment list of one render pass (at most kMaxColorAttachments colours + one depth/stencil attachment), with the
// few std::vector operations cb_render_encoder_impl uses, on the stack.
template <typename T>
struct PassAttList {
    static constexpr size_t kCap = kMaxColorAttachments + 1;
    std::array<T, kCap> items{};
    size_t n = 0;
    void push_back(const T& x) {
        if (n < kCap) items[n++] = x;
    }
    size_t size() const { return n; }
    bool empty() const { return n == 0; }
    T* data() { return items.data(); }
    const T* data() const { return items.data(); }
    T& operator[](size_t i) { return items[i]; }
    const T& operator[](size_t i) const { return items[i]; }
    T* begin() { return items.data(); }
    T* end() { return items.data() + n; }
    const T* begin() const { return items.data(); }
    const T* end() const { return items.data() + n; }
};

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
    if (rpd->color_attachments && rpd->depth_attachment && rpd->depth_attachment->texture) {
        CypMTLTexture* dtex = rpd->depth_attachment->texture;
        for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
            auto* a = rpd->color_attachments->atts[i];
            CypMTLTexture* ctex = a ? a->texture : nullptr;
            if (ctex && ctex->mtl_pixel_format == 65 && ctex->width == dtex->width && ctex->height == dtex->height &&
                ctex->array_view != VK_NULL_HANDLE) {
                enc->is_velocity_pass = true;
                fg_snap_note_velocity(dtex, ctex);
                break;
            }
        }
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
        // dev_new_texture gives attachment usage to every format that can be an attachment; an image without it has a
        // format the device cannot render to (BC and the like), and a framebuffer with it would be invalid.
        // vk_usage 0 = not made by dev_new_texture.
        const VkImageUsageFlags att = vk_format_is_depth(tex->vk_img.format) ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT
                                                                             : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
        if (!tex->is_swapchain_image && tex->vk_usage != 0 && !(tex->vk_usage & att)) {
            static std::atomic<uint32_t> s_warn{0};
            if (s_warn.fetch_add(1, std::memory_order_relaxed) < 16) {
                CYP_LOGW(kTag, "Render pass attachment id=0x%llx %s(%llu) %ux%u (texture usage 0x%llx): VkFormat %d cannot "
                         "be an attachment on this device, attachment skipped",
                         static_cast<unsigned long long>(tex->gpu_id), mtl_pixel_format_name(tex->mtl_pixel_format),
                         static_cast<unsigned long long>(tex->mtl_pixel_format), tex->vk_img.width, tex->vk_img.height,
                         static_cast<unsigned long long>(tex->usage), static_cast<int>(tex->vk_img.format));
            }
            return false;
        }
        // Evidence for a stricter attachment-usage rule (docs/runtime-audit.md, M9): textures the game renders into
        // although it created them without MTLTextureUsageRenderTarget (0x4), once per pixel format and usage value.
        if (!tex->is_swapchain_image && tex->usage != 0 && !(tex->usage & 0x4)) {
            static std::mutex s_mtx;
            static std::unordered_set<uint64_t> s_seen;
            std::lock_guard lock(s_mtx);
            if (s_seen.size() < 64 && s_seen.insert((tex->mtl_pixel_format << 32) | (tex->usage & 0xFFFFFFFFULL)).second) {
                CYP_LOGW(kTag, "Render pass attachment id=0x%llx %s(%llu) %ux%u was created without RenderTarget usage "
                         "(0x%llx): rendered anyway", static_cast<unsigned long long>(tex->gpu_id),
                         mtl_pixel_format_name(tex->mtl_pixel_format), static_cast<unsigned long long>(tex->mtl_pixel_format),
                         tex->vk_img.width, tex->vk_img.height, static_cast<unsigned long long>(tex->usage));
            }
        }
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
    RecOrExclusive lock(cb, probe || swap_tex != nullptr, probe ? kExRpProbe : kExRpSwapchain);
    if (probe) {
        HeldExclusively ex(lock);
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
        HeldExclusively ex(lock);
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

    // Fixed capacity (R10, 2026-11-30: these were four heap allocations per pass begin): n_color colours + depth/stencil.
    PassAttList<VkAttachmentDescription> ads;
    PassAttList<VkImageView> views;
    PassAttList<VkClearValue> clears;
    PassAttList<CypMTLTexture*> att_tex;  // per attachment, for the layout bookkeeping after the pass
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
    VkSubpassDependency deps[3]{};
    deps[2] = kSplitSelfDep;  // used only with g_split_wait (barriers between indexed draw chunks)
    deps[0].srcSubpass = VK_SUBPASS_EXTERNAL;
    deps[0].dstSubpass = 0;
    // Vertex shaders write too (storage buffers): an earlier pass's vertex-shader writes are a source, and data
    // written before the pass may be read here as vertices, indices, indirect arguments or uniforms (until 0.1.214
    // neither was ordered; docs/runtime-audit.md, R7). The masks are the same for every pass, so the render pass cache
    // key (formats, load/store ops, layouts) still tells passes apart.
    deps[0].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT | kDsStages;
    deps[0].dstStageMask = VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                           VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | kDsStages;
    deps[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[0].dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                            VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].srcSubpass = 0;
    deps[1].dstSubpass = VK_SUBPASS_EXTERNAL;
    deps[1].srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | kDsStages;
    deps[1].dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                           VK_PIPELINE_STAGE_TRANSFER_BIT | kDsStages;
    deps[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    deps[1].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT |
                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo rpci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    rpci.attachmentCount = static_cast<uint32_t>(ads.size());
    rpci.pAttachments = ads.data();
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = g_split_wait ? 3u : 2u;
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
        enc->pass_traced.store(true, std::memory_order_release);
    }

    // Flip viewport Y (Vulkan 1.1+ negative height) so Metal top-left NDC matches Vulkan.
    VkViewport vp{0.0f, static_cast<float>(ext.height), static_cast<float>(ext.width),
                  -static_cast<float>(ext.height), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, ext};
    enc->cur_vp = vp;
    enc->cur_sc = sc;
    enc->ubo_pushed.valid = false;  // nothing of this encoder is in set kUboSet yet (command buffers are pooled)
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

// Resolves the pipeline of `pso` for the encoder's pass (and, with g_static_depth_clamp, its depth clip mode) and binds
// it now or leaves it pending for the next draw.
void enc_bind_pso_pipeline(CypMTLRenderCommandEncoder* enc, CypMTLRenderPipelineState* pso) {
    VkPipeline target_pipe = resolve_pso_pipeline(enc, pso);
    // Same pipeline: already bound in rec->cmd if this encoder owns it (or pending, see below), and re-bound by
    // apply_raster_state_locked when the encoder takes ownership back.
    if (target_pipe == enc->bound_pipeline && target_pipe != VK_NULL_HANDLE) return;
    enc->bound_pipeline = target_pipe;
    enc->vb_pipe_rebound = true;
    if (enc->in_render_pass && target_pipe != VK_NULL_HANDLE && enc->rec) {
        if (!legacy_record_paths()) {
            // R5: bound by the next draw under its own recording lock (apply_raster_state_locked) instead of a lock
            // round here; a pipeline replaced before any draw is never bound at all.
            enc->pipe_pending = true;
            return;
        }
        RecGuard rg(enc->rec);
        if (enc->rec->raster_owner == enc) {
            vkCmdBindPipeline(enc->rec->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, target_pipe);
            hot_add(kHotPipeBinds);
            enc->pipe_pending = false;
        }
    }
}

void enc_set_pso(CypMTLRenderCommandEncoder* enc, objc::SEL, CypMTLRenderPipelineState* pso) {
    if (!enc || !enc->cmd_buf || !pso) return;
    enc->active_pso = pso;
    // The pass description (PSO list) is only read for GPU-profiled command buffers and frame-probe passes.
    const bool want_pass_desc = enc->probe_pass || bc_wanted(enc->cmd_buf);
    // Read first (no write while unchanged): parallel sub-encoders of one command buffer share this line.
    const bool new_trace = enc->cmd_buf->last_traced_pso.load(std::memory_order_relaxed) != pso &&
                           enc->cmd_buf->last_traced_pso.exchange(pso, std::memory_order_relaxed) != pso;
    if (new_trace || want_pass_desc) {
        const std::string tag = trace_fn_tag(pso->vertex_fn) + "+" + trace_fn_tag(pso->fragment_fn);
        if (new_trace) trace_cb(enc->cmd_buf, tag);
        if (want_pass_desc) {
            std::lock_guard lock(g_trace_mtx);
            CypMTLRenderCommandEncoder* trace_key = (enc->parallel_child && enc->parallel_root) ? enc->parallel_root : enc;
            std::string& pt = g_pass_trace[trace_key];
            if (pt.size() < 1500 && pt.find(tag) == std::string::npos) pt += (pt.empty() ? "" : " ") + tag;
            trace_key->pass_traced.store(true, std::memory_order_release);
        }
    }
    enc_bind_pso_pipeline(enc, pso);
}
void enc_set_viewport(CypMTLRenderCommandEncoder* enc, objc::SEL, MTLViewport vp) {
    if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE) return;
    CypMTLRenderCommandEncoder* root = (enc->parallel_child && enc->parallel_root) ? enc->parallel_root : enc;
    if (root->is_velocity_pass && vp.width >= 64.0 && vp.height >= 64.0) {
        fg_snap_note_velocity_viewport(static_cast<uint32_t>(std::lround(vp.width)),
                                       static_cast<uint32_t>(std::lround(vp.height)));
    }
    float h = static_cast<float>(vp.height);
    VkViewport v{
        static_cast<float>(vp.originX),
        h > 0.0f ? static_cast<float>(vp.originY + vp.height) : static_cast<float>(vp.originY),
        static_cast<float>(vp.width),
        h > 0.0f ? -h : h,
        static_cast<float>(vp.znear),
        static_cast<float>(vp.zfar)};
    // cur_vp is always either recorded (this encoder owns rec), pending (vp_pending: the next draw records it) or
    // recorded by apply_raster_state_locked when the encoder takes ownership back, so an unchanged viewport needs
    // neither the lock nor a command.
    if (std::memcmp(&enc->cur_vp, &v, sizeof(v)) == 0) return;
    enc->cur_vp = v;
    if (!legacy_record_paths()) {  // R5: recorded by the next draw (apply_raster_state_locked)
        enc->vp_pending = true;
        return;
    }
    RecGuard rg(enc->rec);
    if (enc->rec->raster_owner == enc) {
        vkCmdSetViewport(enc->rec->cmd, 0, 1, &v);
        hot_add(kHotDynCalls);
        enc->vp_pending = false;
    }
}
void enc_set_scissor(CypMTLRenderCommandEncoder* enc, objc::SEL, MTLScissorRect sr) {
    if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE) return;
    VkRect2D r{{static_cast<int32_t>(sr.x), static_cast<int32_t>(sr.y)},
               {static_cast<uint32_t>(sr.width), static_cast<uint32_t>(sr.height)}};
    if (std::memcmp(&enc->cur_sc, &r, sizeof(r)) == 0) return;  // see enc_set_viewport
    enc->cur_sc = r;
    if (!legacy_record_paths()) {  // R5: recorded by the next draw (apply_raster_state_locked)
        enc->sc_pending = true;
        return;
    }
    RecGuard rg(enc->rec);
    if (enc->rec->raster_owner == enc) {
        vkCmdSetScissor(enc->rec->cmd, 0, 1, &r);
        hot_add(kHotDynCalls);
        enc->sc_pending = false;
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
    ubo_slot_set_buffer(enc->vs_ubo, idx, buf);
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

// Applies the encoder's pipeline, viewport and scissor (R5: left pending by the setters) and its depth/stencil/cull/
// winding/bias/blend-color state as dynamic state (caller holds the recording lock of enc->rec). Every game pipeline
// declares the same dynamic set (metal_runtime_pso_library.inl), so the state survives pipeline switches and is only
// looked at when a setter changed it (each encoder starts dirty). Since 2026-11-30 (R4, docs/runtime-audit.md) only
// the values that differ from what this encoder last sent (dyn_sent) go to the driver, and only while that is known
// (dyn_valid). Everything is sent again when it is not known:
// - a new encoder (dyn_valid starts false; cb_render_encoder_impl makes it the raster owner after its pass begin);
// - rec->raster_owner is not this encoder: another encoder or an internal pass recorded into rec->cmd since. Every
//   event that disturbs a target's dynamic state clears the owner: vkBeginCommandBuffer (queue_command_buffer), a
//   split into a fresh VkCommandBuffer (split_cmd_buf_after_heavy_compute_locked), a parallel sub-encoder's secondary
//   start and the vkCmdExecuteCommands that runs the secondaries, a parallel root's pass begin, and the internal passes
//   that bind graphics pipelines or dynamic state (drawable composite, frame generation, MetalFX upscaling and its
//   copy). Dispatches, ray tracing and probe copies bind no graphics state;
// - legacy_record_paths: all of it on any change, as up to 0.1.224.
// A sub-encoder's secondary command buffer starts with no state at all (raster_owner == nullptr): its first draw sends
// everything.
void apply_raster_state_locked(CypMTLRenderCommandEncoder* enc) CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
    EncoderRasterState& r = enc->raster;
    VkCommandBuffer cmd = enc->rec->cmd;
    const bool owner_changed = (enc->rec->raster_owner != enc);
    uint32_t calls = 0;  // dynamic-state commands (kHotDynCalls)
    if (owner_changed) {
        // Another encoder (or an internal pass) recorded into rec->cmd since: its buffer bindings, pipeline and dynamic
        // state replaced ours.
        enc->vb_cache_valid = false;
        enc->ib_cache_valid = false;
        enc->dyn_valid = false;
        if (enc->bound_pipeline != VK_NULL_HANDLE) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, enc->bound_pipeline);
            hot_add(kHotPipeBinds);
        }
        vkCmdSetViewport(cmd, 0, 1, &enc->cur_vp);
        vkCmdSetScissor(cmd, 0, 1, &enc->cur_sc);
        calls += 2;
        enc->pipe_pending = enc->vp_pending = enc->sc_pending = false;
    } else {
        // R5: what the setters left for this draw. Flushed in either mode, so a mode switch leaves nothing behind.
        if (enc->pipe_pending) {
            if (enc->bound_pipeline != VK_NULL_HANDLE) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, enc->bound_pipeline);
                hot_add(kHotPipeBinds);
            }
            enc->pipe_pending = false;
        }
        if (enc->vp_pending) {
            vkCmdSetViewport(cmd, 0, 1, &enc->cur_vp);
            ++calls;
            enc->vp_pending = false;
        }
        if (enc->sc_pending) {
            vkCmdSetScissor(cmd, 0, 1, &enc->cur_sc);
            ++calls;
            enc->sc_pending = false;
        }
    }
    enc->rec->raster_owner = enc;
    if (!g_dyn_ds.ok || (!r.dirty && !owner_changed && enc->dyn_valid)) {
        if (calls) hot_add(kHotDynCalls, calls);
        return;
    }
    r.dirty = false;
    const RtSignature& sig = enc->active_sig;
    const bool has_d = vk_format_has_depth(sig.ds);
    const bool has_s = vk_format_has_stencil(sig.ds);
    const DepthStencilValues& ds = r.ds;
    // The values to be in rec->cmd. Metal always runs the depth test (Always + no write == off); Vulkan only writes
    // depth with the test on. MTLCullMode None/Front/Back; MTLWinding Clockwise/CounterClockwise: facing is evaluated
    // in window coordinates on both APIs and the flipped viewport keeps Metal's window positions, so they map 1:1.
    DynRasterValues v{};
    v.depth_test = (has_d && (ds.depth_cmp != 7 || ds.depth_write)) ? 1 : 0;
    v.depth_write = (has_d && ds.depth_write) ? 1 : 0;
    v.depth_cmp = static_cast<uint8_t>(ds.depth_cmp & 7);
    v.stencil_test = (has_s && (ds.front.active() || ds.back.active())) ? 1 : 0;
    const StencilFace* faces[2] = {&ds.front, &ds.back};
    const uint32_t refs[2] = {r.stencil_ref_front, r.stencil_ref_back};
    for (uint32_t f = 0; f < 2; ++f) {
        v.st_op[f][0] = faces[f]->fail;
        v.st_op[f][1] = faces[f]->pass;
        v.st_op[f][2] = faces[f]->depth_fail;
        v.st_op[f][3] = faces[f]->cmp;
        v.st_cmp_mask[f] = faces[f]->read_mask;
        v.st_write_mask[f] = faces[f]->write_mask;
        v.st_ref[f] = refs[f];
    }
    v.cull = static_cast<uint8_t>(r.cull == 1 ? VK_CULL_MODE_FRONT_BIT : (r.cull == 2 ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE));
    v.front_face = static_cast<uint8_t>(r.winding == 1 ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE);
    v.bias_enable = (has_d && (r.bias != 0.0f || r.bias_slope != 0.0f)) ? 1 : 0;
    v.bias[0] = r.bias;
    v.bias[1] = g_vk->depth_bias_clamp_enabled() ? r.bias_clamp : 0.0f;
    v.bias[2] = r.bias_slope;
    std::memcpy(v.blend, r.blend_color, sizeof(v.blend));
    v.clamp = (r.depth_clip_mode == 1 && g_depth_clamp_allowed.load(std::memory_order_relaxed)) ? 1 : 0;

    const bool all = !enc->dyn_valid || legacy_record_paths();
    const DynRasterValues& o = enc->dyn_sent;
    if (all || v.depth_test != o.depth_test) {
        g_dyn_ds.depth_test(cmd, v.depth_test ? VK_TRUE : VK_FALSE);
        ++calls;
    }
    if (all || v.depth_write != o.depth_write) {
        g_dyn_ds.depth_write(cmd, v.depth_write ? VK_TRUE : VK_FALSE);
        ++calls;
    }
    if (all || v.depth_cmp != o.depth_cmp) {
        g_dyn_ds.depth_cmp(cmd, static_cast<VkCompareOp>(v.depth_cmp));
        ++calls;
    }
    if (all) {  // constant
        g_dyn_ds.depth_bounds(cmd, VK_FALSE);
        ++calls;
    }
    if (all || v.stencil_test != o.stencil_test) {
        g_dyn_ds.stencil_test(cmd, v.stencil_test ? VK_TRUE : VK_FALSE);
        ++calls;
    }
    for (uint32_t f = 0; f < 2; ++f) {
        const VkStencilFaceFlags ff = f == 0 ? VK_STENCIL_FACE_FRONT_BIT : VK_STENCIL_FACE_BACK_BIT;
        if (all || std::memcmp(v.st_op[f], o.st_op[f], sizeof(v.st_op[f])) != 0) {
            g_dyn_ds.stencil_op(cmd, ff, static_cast<VkStencilOp>(v.st_op[f][0]), static_cast<VkStencilOp>(v.st_op[f][1]),
                                static_cast<VkStencilOp>(v.st_op[f][2]), static_cast<VkCompareOp>(v.st_op[f][3]));
            ++calls;
        }
        if (all || v.st_cmp_mask[f] != o.st_cmp_mask[f]) {
            vkCmdSetStencilCompareMask(cmd, ff, v.st_cmp_mask[f]);
            ++calls;
        }
        if (all || v.st_write_mask[f] != o.st_write_mask[f]) {
            vkCmdSetStencilWriteMask(cmd, ff, v.st_write_mask[f]);
            ++calls;
        }
        if (all || v.st_ref[f] != o.st_ref[f]) {
            vkCmdSetStencilReference(cmd, ff, v.st_ref[f]);
            ++calls;
        }
    }
    if (all || v.cull != o.cull) {
        g_dyn_ds.cull(cmd, static_cast<VkCullModeFlags>(v.cull));
        ++calls;
    }
    if (all || v.front_face != o.front_face) {
        g_dyn_ds.front_face(cmd, static_cast<VkFrontFace>(v.front_face));
        ++calls;
    }
    if (all || v.bias_enable != o.bias_enable) {
        g_dyn_ds.depth_bias_enable(cmd, v.bias_enable ? VK_TRUE : VK_FALSE);
        ++calls;
    }
    if (all || std::memcmp(v.bias, o.bias, sizeof(v.bias)) != 0) {
        vkCmdSetDepthBias(cmd, v.bias[0], v.bias[1], v.bias[2]);
        ++calls;
    }
    if (all || std::memcmp(v.blend, o.blend, sizeof(v.blend)) != 0) {
        vkCmdSetBlendConstants(cmd, v.blend);
        ++calls;
    }
    if (r.depth_clip_mode == 1) hot_add(kHotDepthClampStates);
    if (g_dyn_ds.depth_clamp_enable && (all || v.clamp != o.clamp)) {
        g_dyn_ds.depth_clamp_enable(cmd, v.clamp ? VK_TRUE : VK_FALSE);
        ++calls;
    }
    enc->dyn_sent = v;
    enc->dyn_valid = true;
    if (calls) hot_add(kHotDynCalls, calls);
}

// Binds the vertex buffers the active PSO's vertex input reads (caller holds g_vk_cmd_mtx). Bindings without a
// buffer get the zero-filled null buffer, so a missing setVertexBuffer: reads zeros instead of faulting.
void bind_vertex_buffers_locked(CypMTLRenderCommandEncoder* enc) CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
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
        ThreadStatSlot* ts = thread_stat();
        ts->add(ts->hot[kHotVbBindings], static_cast<uint64_t>(__builtin_popcount(changed)));
        // Calls: one per run of consecutive set bits (a run starts at every set bit whose lower neighbour is clear).
        ts->add(ts->hot[kHotVbCalls], static_cast<uint64_t>(__builtin_popcount(changed & ~(changed << 1))));
    }
    while (changed) {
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
void bind_index_buffer_locked(CypMTLRenderCommandEncoder* enc, VkBuffer buf, VkDeviceSize off, VkIndexType type)
    CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
    if (enc->ib_cache_valid && enc->ib_last_buf == buf && enc->ib_last_off == off && enc->ib_last_type == type) return;
    vkCmdBindIndexBuffer(enc->rec->cmd, buf, off, type);
    enc->ib_cache_valid = true;
    enc->ib_last_buf = buf;
    enc->ib_last_off = off;
    enc->ib_last_type = type;
}

void resolve_draw_push_constants(CypMTLRenderCommandEncoder* enc, PushConstantsData& pc) {
    if (enc->vs_args_dirty || enc->vs_args_bda == 0) {
        enc->vs_args_bda = alloc_stage_args(enc->rec, enc->cmd_buf, &enc->vs_args);
        enc->vs_args_dirty = false;
    }
    if (enc->fs_args_dirty || enc->fs_args_bda == 0) {
        enc->fs_args_bda = alloc_stage_args(enc->rec, enc->cmd_buf, &enc->fs_args);
        enc->fs_args_dirty = false;
    }
    pc.vs_args_bda = enc->vs_args_bda;
    pc.fs_args_bda = enc->fs_args_bda;
    std::memcpy(pc.bufs_a, enc->vs_args.buffers, sizeof(pc.bufs_a));
    std::memcpy(pc.bufs_b, enc->fs_args.buffers, sizeof(pc.bufs_b));
}

// EXP kExpQcomUboCbuffers (metal_shaders.hpp kUboSet): pushes the uniform buffers a pipeline's shaders read. `mask`
// bit b = binding b; bindings 0-7 are slots 0-7 of `lo` (vertex or compute stage, addresses `lo_bda`), 8-15 those of
// `hi` (fragment stage). Each is bound at its address rounded down to kUboAlign, as the shaders expect. A slot whose
// buffer is unknown or not bound gets the null buffer (reads zero, like a nil pointer through the address guard).
// `cache` (render encoders): skip the push when it would write what this encoder last pushed into `cmd`; the caller
// clears cache->valid when it is not known what set kUboSet holds.
void push_ubo_descriptors_locked(VkCommandBuffer cmd, VkPipelineBindPoint bp, uint32_t mask, const UboSlot* lo,
                                 const uint64_t* lo_bda, const UboSlot* hi, const uint64_t* hi_bda,
                                 UboPushCache* cache = nullptr) {
    if (mask == 0 || cmd == VK_NULL_HANDLE || !g_vk->push_descriptor_set()) return;
    VkDescriptorBufferInfo infos[2 * kPcInlineBufs];
    VkWriteDescriptorSet writes[2 * kPcInlineBufs];
    uint32_t n = 0;
    for (uint32_t m = mask; m != 0; m &= m - 1) {
        const uint32_t b = static_cast<uint32_t>(__builtin_ctz(m));
        if (b >= 2 * kPcInlineBufs) break;
        const bool frag = b >= kPcInlineBufs;
        const uint32_t s = frag ? b - kPcInlineBufs : b;
        const UboSlot& u = frag ? hi[s] : lo[s];
        const uint64_t bda = frag ? hi_bda[s] : lo_bda[s];
        const uint64_t aligned = bda & ~static_cast<uint64_t>(kUboAlign - 1);
        VkDescriptorBufferInfo& di = infos[n];
        if (bda != 0 && u.buf != VK_NULL_HANDLE && aligned >= u.start && bda < u.start + u.size) {
            di.buffer = u.buf;
            di.offset = aligned - u.start;
            di.range = std::min<VkDeviceSize>(kUboWords * 4ull, u.size - di.offset);
        } else {
            if (bda != 0) {
                g_stat_ubo_unknown.fetch_add(1, std::memory_order_relaxed);
                if (g_ubo_unknown_warn.fetch_add(1, std::memory_order_relaxed) < 16) {
                    CYP_LOGW(kTag, "Constant buffers as UBOs: %s slot %u at 0x%llx has %s; the null buffer is bound "
                             "(the shader reads zeros)", frag ? "fragment" : "vertex/compute", s,
                             static_cast<unsigned long long>(bda),
                             u.buf == VK_NULL_HANDLE ? "no known VkBuffer"
                                                     : (aligned < u.start ? "a start that is not 256-byte aligned"
                                                                          : "an address outside its VkBuffer"));
                }
            }
            di.buffer = g_null_buf.buffer;
            di.offset = 0;
            di.range = std::min<VkDeviceSize>(kUboWords * 4ull, g_null_buf.size);
        }
        VkWriteDescriptorSet& w = writes[n];
        w = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        w.dstBinding = b;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        w.pBufferInfo = &di;
        ++n;
    }
    if (n == 0) return;
    ThreadStatSlot* ts = thread_stat();
    if (cache) {
        bool same = cache->valid && cache->cmd == cmd && cache->mask == mask;
        for (uint32_t i = 0; same && i < n; ++i) {
            const uint32_t b = writes[i].dstBinding;
            same = cache->buf[b] == infos[i].buffer && cache->off[b] == infos[i].offset &&
                   cache->range[b] == infos[i].range;
        }
        if (same) {
            ts->add(ts->hot[kHotUboSkipped], 1);
            return;
        }
        cache->valid = true;
        cache->cmd = cmd;
        cache->mask = mask;
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t b = writes[i].dstBinding;
            cache->buf[b] = infos[i].buffer;
            cache->off[b] = infos[i].offset;
            cache->range[b] = infos[i].range;
        }
    }
    g_vk->push_descriptor_set()(cmd, bp, g_shared_pipeline_layout, kUboSet, n, writes);
    // Per-thread counters (several recording threads push per draw; one shared atomic kept its line moving).
    ts->add(ts->hot[kHotUboPushes], 1);
    ts->add(ts->hot[kHotUboBindings], n);
}

void bind_graphics_push_and_desc_locked(CypMTLCommandBuffer* cb, const PushConstantsData& pc,
                                        const CypMTLRenderCommandEncoder* enc = nullptr)
    CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
    vkCmdPushConstants(cb->cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
    if (enc && enc->active_pso && ubo_cbuffers()) {
        const CypMTLFunction* vf = enc->active_pso->vertex_fn;
        const CypMTLFunction* ff = enc->active_pso->fragment_fn;
        const uint32_t mask = ((vf ? vf->ubo_mask : 0u) & 0xFFu) | ((ff ? ff->ubo_mask : 0u) & 0xFF00u);
        // Called before apply_raster_state_locked takes the target over: another owner since the last draw (another
        // encoder, an internal pass) may have replaced set kUboSet.
        auto* e = const_cast<CypMTLRenderCommandEncoder*>(enc);
        if (cb->raster_owner != enc || legacy_record_paths()) e->ubo_pushed.valid = false;
        push_ubo_descriptors_locked(cb->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, mask, enc->vs_ubo, pc.bufs_a,
                                    enc->fs_ubo, pc.bufs_b, &e->ubo_pushed);
    }
    if (!cb->graphics_desc_bound) {
        vkCmdBindDescriptorSets(cb->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                g_shared_pipeline_layout, 0, 1, &g_bindless_set, 0, nullptr);
        cb->graphics_desc_bound = true;
    }
}
