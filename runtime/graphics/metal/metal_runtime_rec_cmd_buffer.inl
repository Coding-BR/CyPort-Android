// metal_runtime.cpp, part: MTLCommandQueue -> MTLCommandBuffer, pipeline state variants.
// Command buffer creation, render pipeline state variants and their release, late store-action notes.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

// --- CommandQueue -> CommandBuffer -> RenderCommandEncoder ---
void* queue_command_buffer(CypMTLCommandQueue*, objc::SEL) {
    auto* cb = static_cast<CypMTLCommandBuffer*>(objc::alloc_object(g_cls_cmd_buf, sizeof(CypMTLCommandBuffer)));
    cb->created_ns = mono_now_ns();
    // +0 like -[MTLCommandQueue commandBuffer]: the caller's pool owns the creation reference; from commit to
    // completion the completion queue holds one of its own (enqueue_completion).
    objc::set_object_dtor(cb, &cmd_buffer_dtor);
    objc::autorelease_object(cb);
    if (g_cb_trace_used.load(std::memory_order_relaxed) || g_breadcrumb_buf.buffer != VK_NULL_HANDLE) {
        // The allocation may reuse a never-committed command buffer's address: drop its stale traces. Since 2026-11-30
        // (R10) only where such entries can exist: the fault trace lives in the command buffer itself
        // (CypMTLCommandBuffer::trace, freed with it) unless legacy_record_paths was on at some point of the run,
        // breadcrumbs only with their buffer.
        std::lock_guard tlock(g_trace_mtx);
        g_cb_trace.erase(cb);
        g_cb_bc.erase(cb);
    }
    if (g_vk && g_vk->device() != VK_NULL_HANDLE) {
        // No recording lock since 2026-11-30 (R1 step 2.2; g_vk_cmd_mtx exclusively until then, and still in legacy
        // lock mode): the new command buffer is not published yet, its pool and fence come from lists with locks of
        // their own (g_cmd_pool_mtx, g_cmd_book_mtx), g_cmd_handles has g_cmd_book_mtx, and the reaping takes what it
        // needs itself.
        LegacyExclusive legacy(kExCmdBufCreate);
        VkDevice dev = g_vk->device();
        reap_completed_cmds();
        VkCommandBuffer spare = VK_NULL_HANDLE;  // R6: a reset command buffer that came with the pool
        cb->pool = cmd_pool_acquire_locked(VK_COMMAND_BUFFER_LEVEL_PRIMARY, &spare);
        CmdOwnedHandles stale;
        bool had_stale = false;
        {
            std::lock_guard lock(g_cmd_book_mtx);
            if (auto it = g_cmd_handles.find(cb); it != g_cmd_handles.end()) {
                stale = std::move(it->second);
                had_stale = true;
                g_cmd_handles.erase(it);
            }
            if (cb->pool != VK_NULL_HANDLE) g_cmd_handles[cb].pool = cb->pool;
        }
        if (had_stale) {
            for (VkFramebuffer fb : stale.fbs) {
                if (fb != VK_NULL_HANDLE) vkDestroyFramebuffer(dev, fb, nullptr);
            }
            for (VkRenderPass rp : stale.rps) {
                if (rp != VK_NULL_HANDLE) vkDestroyRenderPass(dev, rp, nullptr);
            }
            // A never-committed command buffer whose memory was reused: its primary handle is gone with the object.
            cmd_pools_release_locked(stale.pool, VK_NULL_HANDLE, stale.prior_cmds, stale.secondaries,
                                     /*abandoned=*/true);
        }
        if (cb->pool == VK_NULL_HANDLE) {
            CYP_LOGE(kTag, "commandBuffer: vkCreateCommandPool failed; the command buffer records nothing");
            return cb;
        }
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = cb->pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (spare != VK_NULL_HANDLE) {
            cb->cmd = spare;
        } else if (vkAllocateCommandBuffers(g_vk->device(), &cbai, &cb->cmd) != VK_SUCCESS) {
            cb->cmd = VK_NULL_HANDLE;
            CYP_LOGE(kTag, "commandBuffer: vkAllocateCommandBuffers failed; the command buffer records nothing");
            return cb;
        } else {
            hot_add(kHotCmdBufAllocs);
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
        cb->fence = acquire_fence(dev);
    }
    return cb;
}

struct PsoVariantKey {
    CypMTLRenderPipelineState* pso = nullptr;
    RtSignature sig;
    VkPipeline pipe = VK_NULL_HANDLE;
    bool debug_vs = false;  // built with the fullscreen debug vertex stub
    bool clamp = false;     // static depthClampEnable (g_static_depth_clamp)
};
std::vector<PsoVariantKey> g_pso_variant_list;

// Render PSO released by the game: drop its functions and its pass-format variants (a later PSO allocated at the
// same address must not inherit them). Its VkPipelines go once command buffers in flight are done with them.
void render_pso_dtor(objc::ObjcObject* o) {
    auto* pso = static_cast<CypMTLRenderPipelineState*>(o);
    render_pso_cancel_compile(pso);  // a queued compile is dropped, a running one finishes first
    bg_cancel_owner(pso);            // the same for its background full compile (metal_runtime_pso_gpl.inl)
    std::vector<VkPipeline> pipes{pso->pipeline};
    pso->pipeline = VK_NULL_HANDLE;
    if (const VkPipeline opt = pso->optimized.exchange(VK_NULL_HANDLE, std::memory_order_acq_rel)) pipes.push_back(opt);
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
// unused get no writes (writeMask 0), like Metal. `clamp`: the static depth-clamp variant (g_static_depth_clamp).
VkPipeline resolve_pso_variant(CypMTLRenderCommandEncoder* enc, CypMTLRenderPipelineState* pso, bool debug_vs,
                               bool clamp) {
    const RtSignature sig = (enc->active_render_pass != VK_NULL_HANDLE) ? enc->active_sig : pso->sig;
    {
        std::lock_guard lock(g_pso_variant_mtx);
        for (const auto& v : g_pso_variant_list) {
            if (v.pso == pso && v.sig == sig && v.debug_vs == debug_vs && v.clamp == clamp) return v.pipe;
        }
    }
    BlendStates blend = pso->blend;
    for (uint32_t i = 0; i < kMaxColorAttachments; ++i) {
        if (pso->sig.color[i] == VK_FORMAT_UNDEFINED) blend[i] = VkPipelineColorBlendAttachmentState{};
    }
    static std::atomic<uint32_t> s_log{0};
    if (clamp) {
        const uint64_t n = g_clamp_variants_built.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 8 || (n & (n - 1)) == 0) {
            CYP_LOGI(kTag, "PSO variant #%llu with static depth clamp (setDepthClipMode:Clamp, no dynamic depth clamp "
                     "on this driver): vs=%s fs=%s", static_cast<unsigned long long>(n), fn_tag(pso->vertex_fn),
                     fn_tag(pso->fragment_fn));
        }
    } else if (!debug_vs && s_log.fetch_add(1, std::memory_order_relaxed) < 16) {
        CYP_LOGI(kTag, "PSO variant for pass formats: pso c0=%d c1=%d c2=%d c3=%d ds=%d -> pass c0=%d c1=%d c2=%d c3=%d ds=%d "
                 "(fs=%s)", pso->sig.color[0], pso->sig.color[1], pso->sig.color[2], pso->sig.color[3], pso->sig.ds,
                 sig.color[0], sig.color[1], sig.color[2], sig.color[3], sig.ds, fn_name_or(pso->fragment_fn, "none"));
    }
    // Built on the render thread at its first use: from the cache, or linked from libraries (0.1.270,
    // metal_runtime_pso_gpl.inl; the full compile then only fills the cache for the next run), else compiled in full.
    VkPipeline built = VK_NULL_HANDLE;
    if (!debug_vs) {
        bool linked = false;
        built = gpl_fast_pipeline(pso->vertex_fn, pso->fragment_fn, pso->rasterization_enabled, sig, blend,
                                  pso->pipeline_layout, compat_render_pass(sig), pso->vertex_input, clamp, &linked);
        if (linked) {
            gpl_queue_cache_fill(pso->vertex_fn, pso->fragment_fn, pso->rasterization_enabled, sig, blend,
                                 pso->pipeline_layout, compat_render_pass(sig), pso->vertex_input, clamp);
        }
    }
    if (built == VK_NULL_HANDLE) {
        built = compile_graphics_pipeline_for_rp(pso->vertex_fn, pso->fragment_fn, pso->rasterization_enabled, sig,
                                                 blend, pso->pipeline_layout, compat_render_pass(sig),
                                                 pso->vertex_input, debug_vs, clamp);
    }
    std::lock_guard lock(g_pso_variant_mtx);
    for (const auto& v : g_pso_variant_list) {
        if (v.pso == pso && v.sig == sig && v.debug_vs == debug_vs && v.clamp == clamp) {
            if (built != VK_NULL_HANDLE && g_vk && g_vk->device() != VK_NULL_HANDLE) {
                vkDestroyPipeline(g_vk->device(), built, nullptr);
            }
            return v.pipe;
        }
    }
    g_pso_variant_list.push_back({pso, sig, built, debug_vs, clamp});
    return built;
}

VkPipeline resolve_pso_pipeline(CypMTLRenderCommandEncoder* enc, CypMTLRenderPipelineState* pso) {
    if (!pso) return VK_NULL_HANDLE;
    // Static depth clamp: the encoder's setDepthClipMode: picks the pipeline (enc_bind_pso_pipeline runs again when it
    // changes). Drivers with the dynamic state never get here with clamp set.
    const bool clamp = g_static_depth_clamp && enc->raster.depth_clip_mode == 1 && pso->rasterization_enabled &&
                       g_depth_clamp_allowed.load(std::memory_order_relaxed);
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
            return resolve_pso_variant(enc, pso, true, clamp);
        }
    }
    if (clamp) return resolve_pso_variant(enc, pso, false, true);
    if (enc->active_render_pass == VK_NULL_HANDLE || enc->active_sig == pso->sig) return render_pso_main_pipeline(pso);
    return resolve_pso_variant(enc, pso, false, false);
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
