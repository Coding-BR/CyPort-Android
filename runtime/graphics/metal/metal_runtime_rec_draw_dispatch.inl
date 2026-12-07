// metal_runtime.cpp, part: Draws, end of encoding, the compute encoder and dispatches.
// Draw calls, endEncoding, compute encoder state, dispatches, compute write flushes, heavy-compute splits.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

// Per-draw breadcrumb (g_draw_bc_on, see metal_runtime_diag_gpu.inl): right after the draw command, under the
// recording lock of enc->rec. Records what the dump needs to name the draw (pipeline, counts, the vertex / fragment
// buffer arguments and the index range) and has the GPU write the draw's number once everything before it finished.
// `ib` null for non-indexed draws.
void draw_breadcrumb_locked(CypMTLRenderCommandEncoder* enc, const char* kind, uint64_t count, uint64_t inst,
                            int64_t base_vertex, uint64_t first, const CypMTLBuffer* ib, uint64_t ib_off,
                            uint32_t ib_type_bytes) {
    if (!g_draw_bc_on || !enc->cmd_buf || !bc_wanted(enc->cmd_buf)) return;
    const PFN_vkCmdWriteBufferMarkerAMD mark = g_vk->write_buffer_marker();
    if (!mark && !g_draw_bc_record_only) return;  // Mali: records without the GPU marker (g_draw_bc_record_only)
    uint32_t seq = g_draw_bc_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    if (seq == 0) seq = g_draw_bc_seq.fetch_add(1, std::memory_order_relaxed) + 1;  // 0 means "never written"
    DrawBcInfo info;
    {
        const CypMTLRenderPipelineState* pso = enc->active_pso;
        char d[224];
        std::snprintf(d, sizeof(d), "%s %s+%s count=%llu inst=%llu %s=%lld%s", kind,
                      pso ? trace_fn_tag(pso->vertex_fn).c_str() : "-", pso ? trace_fn_tag(pso->fragment_fn).c_str() : "-",
                      static_cast<unsigned long long>(count), static_cast<unsigned long long>(inst),
                      ib ? "baseVertex" : "vertexStart", static_cast<long long>(ib ? base_vertex : static_cast<int64_t>(first)),
                      pso && !pso->rasterization_enabled ? " (no raster)" : "");
        info.desc = d;
    }
    info.frame = g_present_count.load(std::memory_order_relaxed);
    for (uint8_t i = 0; i < 32; ++i) {
        if (enc->vs_args.buffers[i]) info.bufs.push_back({0, i, enc->vs_buf_base[i], enc->vs_args.buffers[i]});
    }
    for (uint8_t i = 0; i < 32; ++i) {
        if (enc->fs_args.buffers[i]) info.bufs.push_back({1, i, enc->fs_buf_base[i], enc->fs_args.buffers[i]});
    }
    if (ib) {
        info.ib_base = ib->vk_buf.device_address;
        info.ib_size = ib->vk_buf.size;
        info.ib_off = ib_off;
        info.ib_count = count;
        info.ib_type_bytes = ib_type_bytes;
        info.base_vertex = base_vertex;
    }
    {
        std::lock_guard lock(g_draw_bc_mtx);
        (*g_draw_bc_info)[seq % kDrawBcSlots] = std::move(info);
    }
    if (mark) {
        mark(enc->rec->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, g_draw_bc_buf.buffer,
             static_cast<VkDeviceSize>(seq % kDrawBcSlots) * 4, seq);
    }
    if (!enc->bc_draws) enc->bc_draws = new std::vector<uint32_t>();
    enc->bc_draws->push_back(seq);
}

// Vertex source statistics (g_stat_draws_vin / g_stat_draws_pulled).
void count_vertex_source(const CypMTLRenderCommandEncoder* enc, uint64_t verts) {
    if (!enc->active_pso) return;
    if (enc->active_pso->vertex_input) {
        g_stat_draws_vin.fetch_add(1, std::memory_order_relaxed);
        g_stat_verts_vin.fetch_add(verts, std::memory_order_relaxed);
    } else {
        g_stat_draws_pulled.fetch_add(1, std::memory_order_relaxed);
        g_stat_verts_pulled.fetch_add(verts, std::memory_order_relaxed);
    }
}

void enc_draw_primitives_impl(
    CypMTLRenderCommandEncoder* enc,
    uint64_t prim,
    uint64_t vstart,
    uint64_t vcount,
    uint64_t inst_count,
    uint64_t base_inst) {
    if (!enc || !enc->rec || enc->rec->cmd == VK_NULL_HANDLE || !enc->in_render_pass) return;
    VkPipeline pipe = enc->bound_pipeline ? enc->bound_pipeline : render_pso_main_pipeline(enc->active_pso);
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
            bind_graphics_push_and_desc_locked(enc->rec, pc, enc);
        }
        if (!cmd_set_primitive_type(enc->rec, prim, enc->active_pso && !enc->active_pso->rasterization_enabled)) return;
        apply_raster_state_locked(enc);
        bind_vertex_buffers_locked(enc);
        vkCmdDraw(enc->rec->cmd, static_cast<uint32_t>(vcount),
                  static_cast<uint32_t>(std::max<uint64_t>(1, inst_count)),
                  static_cast<uint32_t>(vstart), static_cast<uint32_t>(base_inst));
        draw_breadcrumb_locked(enc, "draw", vcount, std::max<uint64_t>(1, inst_count), 0, vstart, nullptr, 0, 0);
    }
    ++enc->prof_draws;  // added to g_total_draw_count when the pass ends (enc_end_encoding)
    enc->prof_verts += vcount * std::max<uint64_t>(1, inst_count);
    skin_stats::count_draw(enc, vcount * std::max<uint64_t>(1, inst_count));
    count_vertex_source(enc, vcount * std::max<uint64_t>(1, inst_count));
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
// Mesa issue 17166 (indexed_draw_split.hpp): a direct indexed draw above g_split_threshold indices, recorded as chunks
// of the same index buffer binding (firstIndex advances; vertexOffset, instanceCount and firstInstance unchanged).
// With g_split_wait an execution-only barrier VERTEX_SHADER -> VERTEX_SHADER separates the chunks (the render pass's
// self-dependency kSplitSelfDep makes it legal; Turnip emits it as CP_WAIT_FOR_IDLE before the next draw). An instanced
// draw is cut chunk-major: every instance of chunk 0, then of chunk 1, ... -- the same primitives, but their order
// across instances differs from the whole draw (counted as kHotSplitInstanced). Strips with primitive restart (every
// Metal strip) are not cut: a cut could split a primitive and the restart indices are only in GPU memory.
void draw_indexed_split_locked(CypMTLRenderCommandEncoder* enc, uint64_t prim, bool no_raster, uint32_t count,
                               uint32_t inst, int32_t base_vertex, uint32_t base_inst) {
    VkCommandBuffer cmd = enc->rec->cmd;
    bool restart = false;
    const draw_split::Topology topo = draw_topology(prim, no_raster, &restart);
    const draw_split::Plan p = draw_split::plan(topo, restart, count, g_split_threshold);
    if (p.kind != draw_split::Kind::Split) {
        hot_add(kHotSplitKept);
        static std::atomic<uint32_t> s_kept_log{0};
        if (s_kept_log.fetch_add(1, std::memory_order_relaxed) < 5) {
            CYP_LOGW(kTag, "Indexed draw split: draw of %u indices x %u instances left WHOLE (%s, MTLPrimitiveType %llu) "
                     "-- it may still hang Adreno 830", count, inst,
                     p.kind == draw_split::Kind::KeptRestart ? "strip with primitive restart" : "topology not handled",
                     static_cast<unsigned long long>(prim));
        }
        vkCmdDrawIndexed(cmd, count, inst, 0, base_vertex, base_inst);
        return;
    }
    const bool wait = g_split_wait;
    bool first = true;
    draw_split::for_each_chunk(p, count, [&](uint32_t start, uint32_t n) {
        if (!first && wait) {
            vkCmdPipelineBarrier(cmd, kSplitWaitStages, kSplitWaitStages, 0, 0, nullptr, 0, nullptr, 0, nullptr);
        }
        first = false;
        vkCmdDrawIndexed(cmd, n, inst, start, base_vertex, base_inst);
    });
    hot_add(kHotSplitDraws);
    hot_add(kHotSplitChunks, p.chunks);
    if (wait) hot_add(kHotSplitBarriers, p.chunks - 1);
    if (inst > 1) hot_add(kHotSplitInstanced);
    static std::atomic<uint32_t> s_log{0};
    if (s_log.fetch_add(1, std::memory_order_relaxed) < 5) {
        CYP_LOGI(kTag, "Indexed draw split: %u indices x %u instances (MTLPrimitiveType %llu%s) -> %u chunks of %u%s",
                 count, inst, static_cast<unsigned long long>(prim), no_raster ? ", no rasterization" : "", p.chunks,
                 p.step, wait ? " with a vertex-stage barrier between them" : ", no barrier");
    }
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
    VkPipeline pipe = enc->bound_pipeline ? enc->bound_pipeline : render_pso_main_pipeline(enc->active_pso);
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
            bind_graphics_push_and_desc_locked(enc->rec, pc, enc);
        }
        const bool no_raster = enc->active_pso && !enc->active_pso->rasterization_enabled;
        if (!cmd_set_primitive_type(enc->rec, prim, no_raster)) return;
        apply_raster_state_locked(enc);
        bind_index_buffer_locked(enc, idx_buf->vk_buf.buffer, idx_off, vk_it);
        bind_vertex_buffers_locked(enc);
        if (__builtin_expect(g_split_threshold != 0 && idx_count > g_split_threshold, 0)) {
            draw_indexed_split_locked(enc, prim, no_raster, static_cast<uint32_t>(idx_count),
                                      static_cast<uint32_t>(std::max<uint64_t>(1, inst_count)),
                                      static_cast<int32_t>(base_vertex), static_cast<uint32_t>(base_inst));
        } else {
            vkCmdDrawIndexed(enc->rec->cmd, static_cast<uint32_t>(idx_count),
                             static_cast<uint32_t>(std::max<uint64_t>(1, inst_count)),
                             0, static_cast<int32_t>(base_vertex), static_cast<uint32_t>(base_inst));
        }
        draw_breadcrumb_locked(enc, "drawIndexed", idx_count, std::max<uint64_t>(1, inst_count), base_vertex, 0, idx_buf,
                               idx_off, vk_it == VK_INDEX_TYPE_UINT16 ? 2u : 4u);
    }
    ++enc->prof_draws;  // added to g_total_draw_count when the pass ends (enc_end_encoding)
    enc->prof_verts += idx_count * std::max<uint64_t>(1, inst_count);
    skin_stats::count_draw(enc, idx_count * std::max<uint64_t>(1, inst_count));
    count_vertex_source(enc, idx_count * std::max<uint64_t>(1, inst_count));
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
        // R10: only an encoder that has an entry (pass_traced) takes g_trace_mtx; all of them with legacy_record_paths.
        if (enc->pass_traced.load(std::memory_order_acquire) || legacy_record_paths()) {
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
                           "render pass: " + (pass_desc.empty() ? std::string("(no draws)") : pass_desc), 0,
                           enc->bc_draws);
            }
        };
        // Frame-probe pass, after end_pass: the probe's shared staging / readback state needs the exclusive lock.
        auto probe_after = [&]() CYP_REQUIRES(g_vk_cmd_mtx) {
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
        };
        if (!enc->parallel_child && enc->cmd_buf->cmd != VK_NULL_HANDLE) {
            if (enc->probe_pass) {
                ExclusiveRec lock(g_vk_cmd_mtx, kExRpProbe);
                end_pass();
                probe_after();
            } else {
                RecGuard rg(enc->cmd_buf);
                end_pass();
            }
        }
        // Per-draw breadcrumbs: the pass breadcrumb took the list's contents. A sub-encoder keeps its list until the
        // parallel encoder ends and appends it to the root's.
        if (!enc->parallel_child) {
            delete enc->bc_draws;
            enc->bc_draws = nullptr;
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

// Common prologue for all dispatch forms, in two parts. cenc_prepare_dispatch_args (no lock): picks the variant for
// `tg` and uploads StageArgs (with the given dispatchThreads grid, zero = no clip); VK_NULL_HANDLE = the dispatch is
// dropped. cenc_dispatch_prologue_locked (the caller holds enc->cmd_buf's recording lock): binds the variant, pushes the
// constants and orders the dispatch against earlier work; false = dropped. Since 2026-11-30 (R5) the callers record the
// prologue and the dispatch under one RecGuard; legacy_record_paths takes one for each, as before.
bool cenc_dispatch_prologue_locked(CypMTLComputeCommandEncoder* enc, VkPipeline pipe, const PushConstantsData& pc,
                                   bool indirect) CYP_REQUIRES_SHARED(g_vk_cmd_mtx);
VkPipeline cenc_prepare_dispatch_args(CypMTLComputeCommandEncoder* enc, MTLSize tg, const uint32_t grid[3],
                                      PushConstantsData& pc) {
    static std::atomic<uint32_t> s_drop_warn{0};
    if (!enc || !enc->cmd_buf || enc->cmd_buf->cmd == VK_NULL_HANDLE || !enc->active_pso) {
        if (s_drop_warn.fetch_add(1, std::memory_order_relaxed) < 32) {
            CYP_LOGE(kTag, "Dispatch DROPPED at frame %llu: %s", static_cast<unsigned long long>(g_present_count.load()),
                     !enc ? "no encoder" : !enc->cmd_buf || enc->cmd_buf->cmd == VK_NULL_HANDLE ? "no command buffer"
                                                                                           : "no compute pipeline state set");
        }
        return VK_NULL_HANDLE;
    }
    if (!ensure_bindless_infra()) return VK_NULL_HANDLE;
    // Read first: the command buffer's sub-encoders on other threads share this line, and the PSO rarely changes.
    if (enc->cmd_buf->last_traced_pso.load(std::memory_order_relaxed) != enc->active_pso &&
        enc->cmd_buf->last_traced_pso.exchange(enc->active_pso, std::memory_order_relaxed) != enc->active_pso) {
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
        return VK_NULL_HANDLE;
    }
    const uint32_t grid_size[4] = {grid[0], grid[1], grid[2], 0};
    if (std::memcmp(enc->cs_args.grid_size, grid_size, sizeof(grid_size)) != 0) {
        std::memcpy(enc->cs_args.grid_size, grid_size, sizeof(grid_size));
        enc->cs_args_dirty = true;
    }
    pc = PushConstantsData{};
    if (enc->cs_args_dirty || enc->cs_args_bda == 0) {
        enc->cs_args_bda = alloc_stage_args(enc->cmd_buf, enc->cmd_buf, &enc->cs_args);
        // A failed ring allocation hands out the null buffer: the next dispatch tries again.
        enc->cs_args_dirty = enc->cs_args_bda == g_null_bda;
    }
    pc.cs_args_bda = enc->cs_args_bda;
    if (pc.cs_args_bda == 0) return VK_NULL_HANDLE;
    std::memcpy(pc.bufs_a, enc->cs_args.buffers, sizeof(pc.bufs_a));
    hot_add(kHotDispatches);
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
    return pipe;
}

bool cenc_dispatch_prologue_locked(CypMTLComputeCommandEncoder* enc, VkPipeline pipe, const PushConstantsData& pc,
                                   bool indirect) CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
    // A blit encoder that was never ended may have left an uploaded image in TRANSFER_DST: the dispatch may sample it.
    upload_run_close_locked(enc->cmd_buf);
    VkCommandBuffer cmd = enc->cmd_buf->cmd;
    if (enc->bound_pipeline != pipe) {
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        enc->bound_pipeline = pipe;
    }
    vkCmdPushConstants(cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), &pc);
    // EXP kExpQcomUboCbuffers: the constant buffers this kernel reads as UBOs (ray tracing kernels never do).
    if (ubo_cbuffers() && !enc->active_pso->rt_linked && enc->active_pso->fn) {
        push_ubo_descriptors_locked(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, enc->active_pso->fn->ubo_mask & 0xFFu,
                                    enc->cs_ubo, pc.bufs_a, nullptr, nullptr);
    }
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
        // Vertex-shader storage writes of an earlier render pass as well (R7, docs/runtime-audit.md).
        src_stages |= VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                      VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                      VK_PIPELINE_STAGE_HOST_BIT;
        mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_HOST_WRITE_BIT;
    } else if (enc->cmd_buf->xfer_pending) {
        // Deferred blit copies (xfer_begin_locked) are only ordered before the compute stage by the first dispatch's
        // barrier: a later indirect dispatch may read arguments one of them wrote.
        src_stages |= VK_PIPELINE_STAGE_TRANSFER_BIT;
        mb.srcAccessMask |= VK_ACCESS_TRANSFER_WRITE_BIT;
    }
    VkPipelineStageFlags dst_stages = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    // UNIFORM_READ: constant buffers read as UBOs (EXP kExpQcomUboCbuffers).
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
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
// compute -> compute ordering (cenc_dispatch_prologue_locked). A dispatch marks the command buffer instead, and the full
// barrier is recorded once before the next non-compute command: at the compute encoder's endEncoding, and (in case
// an encoder was never ended) when a render / blit encoder starts and at commit. Blit-encoder buffer copies are
// deferred the same way (xfer_pending, xfer_begin_locked); when both are pending one barrier covers them.
// Caller holds g_vk_cmd_mtx (or the target's RecGuard).
//
// It also closes an open run of texture uploads (upload_run_close_locked): every command that is not another upload
// into the same image comes through here first, or through the two other places that close it (the blit encoder's
// endEncoding and cenc_dispatch_prologue_locked).

// Ends the command buffer's run of buffer -> texture uploads: the image returns to its home layout. One transition
// for the whole run (0.1.102 and earlier: one after every upload; log 221611 had 40 uploads a frame, 30 of them into
// the image of the upload before). Caller holds g_vk_cmd_mtx or the target's RecGuard.
void upload_run_close_locked(CypMTLCommandBuffer* cb) CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
    if (!cb || cb->upload_image == VK_NULL_HANDLE) return;
    if (cb->cmd != VK_NULL_HANDLE) {
        cmd_transition_image(cb->cmd, cb->upload_image, VK_IMAGE_ASPECT_COLOR_BIT, cb->upload_mips, cb->upload_layers,
                             VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, cb->upload_home);
        g_stat_layout_site[kLaySiteUpload].fetch_add(1, std::memory_order_relaxed);
    }
    cb->upload_image = VK_NULL_HANDLE;
    cb->upload_n = 0;
}

void flush_compute_writes_locked(CypMTLCommandBuffer* cb) CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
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
void xfer_begin_locked(CypMTLCommandBuffer* cb, uint64_t rd_b, uint64_t rd_e, uint64_t wr_b, uint64_t wr_e)
    CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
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
            hot_add(kHotXferBarriersSkipped);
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
void split_cmd_buf_after_heavy_compute_locked(CypMTLCommandBuffer* cb) CYP_REQUIRES_SHARED(g_vk_cmd_mtx) {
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
    hot_add(kHotCmdBufAllocs);
    upload_run_close_locked(cb);  // an uploaded image returns to its home layout inside the chunk that moved it
    vkEndCommandBuffer(cb->cmd);
    {
        std::lock_guard hlock(g_cmd_book_mtx);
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
    // Unreadable constants (a buffer without a host mapping: Private since M2, or gone) are logged 1, 2, 4, 8 ...
    // times, not on every dispatch; the guard then lets the dispatch run, as it always did.
    static std::atomic<uint64_t> s_unreadable{0};
    bool log_it = num_lights > 16384u ||
                  (g_debug_opts.perf_diagnostics && s_logs.fetch_add(1, std::memory_order_relaxed) < 8);
    uint64_t n_unreadable = 0;
    if (!ok) {
        n_unreadable = s_unreadable.fetch_add(1, std::memory_order_relaxed) + 1;
        log_it = log_it || (n_unreadable & (n_unreadable - 1)) == 0;
    }
    if (log_it) {
        CYP_LOGI(kTag, "53F4DIAG frame=%llu groups=%ux%ux%u ok=%d cbuf=0x%llx probeOff=%u numLights=%u (0x%x)%s",
                 static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)),
                 gx, gy, gz, ok ? 1 : 0, static_cast<unsigned long long>(cbuf7), probe_off, num_lights, num_lights,
                 ok ? "" : (" unreadable #" + std::to_string(n_unreadable) +
                            (top ? " (" + describe_gpu_address(top) + ")" : std::string(" (no args)"))).c_str());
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

// Group counts of a direct dispatch. Two cases above the device's maxComputeWorkGroupCount (65535 on Adreno):
//  * Plausible work: the game's own large copies go above it in X (CopyBufferCompute 71455 x 1 x 1 with 32-thread
//    groups, a 2.3 MB copy, log 231713). Strictly that is outside the Vulkan limit (VUID-vkCmdDispatch-groupCountX-
//    00386), but both Adreno drivers take 32-bit group counts (Turnip's CP_EXEC_CS) and ran such copies in every build
//    before 0.1.238; dropping one loses the copy. They go to the driver as before and are logged (first 10).
//  * Impossible work: more than 2^22 groups in one dimension or 2^26 in all (a 8K x 8K image in 8x8 groups is 2^20).
//    Those come from a pass whose sizes were never set: FSR 3 frame generation without its upscaler dispatched
//    67108864 x 67108864 groups in 0.1.151 and hung the GPU. They are dropped and logged with the function, so the run
//    continues and the log names the pass (docs/workarounds.md, item 43).
bool dispatch_groups_plausible(CypMTLComputeCommandEncoder* enc, uint64_t gx, uint64_t gy, uint64_t gz,
                               const MTLSize& tg) {
    const ComputeLimits& lim = compute_limits();
    if (gx <= lim.max_groups[0] && gy <= lim.max_groups[1] && gz <= lim.max_groups[2]) return true;
    constexpr uint64_t kMaxDim = 1ULL << 22, kMaxTotal = 1ULL << 26;
    const bool impossible = gx > kMaxDim || gy > kMaxDim || gz > kMaxDim || gx * gy > kMaxTotal ||
                            gx * gy * gz > kMaxTotal;
    static std::atomic<uint32_t> s_dropped{0}, s_over_limit{0};
    const uint32_t n = (impossible ? s_dropped : s_over_limit).fetch_add(1, std::memory_order_relaxed) + 1;
    if (impossible ? (n <= 20 || n % 1000 == 0) : n <= 10) {
        char thread_name[32] = "?";
        pthread_getname_np(pthread_self(), thread_name, sizeof(thread_name));
        const CypMTLFunction* fn = enc->active_pso ? enc->active_pso->fn : nullptr;
        ::cyport::log_msg(impossible ? ::cyport::LogLevel::Error : ::cyport::LogLevel::Info, kTag,
                          "%s (#%u in the run): groups %llux%llux%llu, maxComputeWorkGroupCount %ux%ux%u | tg "
                          "%llux%llux%llu, fn %s (%s), frame %llu, thread %s",
                          impossible ? "Dispatch dropped, impossible group counts"
                                     : "Dispatch above maxComputeWorkGroupCount passed to the driver",
                          n, static_cast<unsigned long long>(gx), static_cast<unsigned long long>(gy),
                          static_cast<unsigned long long>(gz), lim.max_groups[0], lim.max_groups[1], lim.max_groups[2],
                          static_cast<unsigned long long>(tg.width), static_cast<unsigned long long>(tg.height),
                          static_cast<unsigned long long>(tg.depth), fn ? fn->meta.name.c_str() : "?",
                          fn ? trace_fn_tag(fn).c_str() : "?",
                          static_cast<unsigned long long>(g_present_count.load(std::memory_order_relaxed)), thread_name);
    }
    return !impossible;
}

// dispatchThreadgroups:threadsPerThreadgroup:
void cenc_dispatch(CypMTLComputeCommandEncoder* enc, objc::SEL, MTLSize groups, MTLSize tg) {
    if (!dispatch_groups_plausible(enc, groups.width, groups.height, groups.depth, tg)) return;
    uint32_t gx = static_cast<uint32_t>(std::max<uint64_t>(1, groups.width));
    uint32_t gy = static_cast<uint32_t>(std::max<uint64_t>(1, groups.height));
    uint32_t gz = static_cast<uint32_t>(std::max<uint64_t>(1, groups.depth));
    if (!check_surfel_gi_dispatch(enc, gx, gy, gz)) return;
    static const uint32_t no_grid[3] = {0, 0, 0};
    PushConstantsData pc{};
    const VkPipeline pipe = cenc_prepare_dispatch_args(enc, tg, no_grid, pc);
    if (pipe == VK_NULL_HANDLE) return;
    const bool legacy = legacy_record_paths();
    if (legacy) {  // legacy_record_paths: the prologue under a recording lock of its own, as up to 0.1.224
        RecGuard rg(enc->cmd_buf);
        if (!cenc_dispatch_prologue_locked(enc, pipe, pc, false)) return;
    }
    RecGuard rg(enc->cmd_buf);
    if (!legacy && !cenc_dispatch_prologue_locked(enc, pipe, pc, false)) return;
    cs_tg_stats::count_direct(gx, gy, gz, tg);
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
    // Only the first ten dispatches are logged; after that the counter is only read (as for draws).
    if (g_dispatch_log_count.load(std::memory_order_relaxed) < 10 &&
        g_dispatch_log_count.fetch_add(1, std::memory_order_relaxed) < 10) {
        CYP_LOGI(kTag, "Dispatch groups=%ux%ux%u tg=%llux%llux%llu fn=%s", gx, gy, gz,
                 static_cast<unsigned long long>(tg.width), static_cast<unsigned long long>(tg.height),
                 static_cast<unsigned long long>(tg.depth),
                 enc->active_pso->fn ? enc->active_pso->fn->meta.name.c_str() : "?");
    }
}

// dispatchThreads:threadsPerThreadgroup: (non-uniform grid; the shader clips threads >= grid).
void cenc_dispatch_threads(CypMTLComputeCommandEncoder* enc, objc::SEL, MTLSize threads, MTLSize tg) {
    if (threads.width == 0 || threads.height == 0 || threads.depth == 0) return;
    {
        const auto groups_of = [](uint64_t n, uint64_t t) { return (n + std::max<uint64_t>(1, t) - 1) / std::max<uint64_t>(1, t); };
        if (!dispatch_groups_plausible(enc, groups_of(threads.width, tg.width), groups_of(threads.height, tg.height),
                                           groups_of(threads.depth, tg.depth), tg)) {
            return;
        }
    }
    const uint32_t grid[3] = {static_cast<uint32_t>(threads.width), static_cast<uint32_t>(threads.height),
                              static_cast<uint32_t>(threads.depth)};
    PushConstantsData pc{};
    const VkPipeline pipe = cenc_prepare_dispatch_args(enc, tg, grid, pc);
    if (pipe == VK_NULL_HANDLE) return;
    const bool legacy = legacy_record_paths();
    if (legacy) {  // see cenc_dispatch
        RecGuard rg(enc->cmd_buf);
        if (!cenc_dispatch_prologue_locked(enc, pipe, pc, false)) return;
    }
    auto groups_for = [](uint64_t n, uint64_t t) {
        t = std::max<uint64_t>(1, t);
        return static_cast<uint32_t>(std::max<uint64_t>(1, (n + t - 1) / t));
    };
    uint32_t gx = groups_for(threads.width, tg.width);
    uint32_t gy = groups_for(threads.height, tg.height);
    uint32_t gz = groups_for(threads.depth, tg.depth);
    RecGuard rg(enc->cmd_buf);
    if (!legacy && !cenc_dispatch_prologue_locked(enc, pipe, pc, false)) return;
    cs_tg_stats::count_direct(gx, gy, gz, tg);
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
    if (g_dispatch_log_count.load(std::memory_order_relaxed) < 10 &&
        g_dispatch_log_count.fetch_add(1, std::memory_order_relaxed) < 10) {
        CYP_LOGI(kTag, "DispatchThreads%ux%ux%u -> groups=%ux%ux%u tg=%llux%llux%llu fn=%s", grid[0], grid[1], grid[2],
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
    ExclusiveRec lock(g_vk_cmd_mtx, kExProbeCompute);  // frame probe snapshot: shared probe state
    flush_compute_writes_locked(enc->cmd_buf);
    frame_probe::after_compute(enc->cmd_buf, enc->probe_cs, enc->probe_tags, enc->probe_ndisp);
    enc->probe_ndisp = 0;
    enc->probe_cs = 0;
    enc->probe_tags[0] = '\0';
}
