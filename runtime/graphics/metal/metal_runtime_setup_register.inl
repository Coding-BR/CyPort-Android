// metal_runtime.cpp, part: register_metal_framework.
// Class and selector registration and the start-up of the Metal runtime.
// Included by metal_runtime.cpp inside namespace cyport::gfx::metal, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

void register_metal_framework(loader::SymbolResolver& resolver, vk::VkContext* vk_ctx) {
    g_vk = vk_ctx;
    // Before any render pass exists: with barriers between chunks every render pass carries a self-dependency.
    init_indexed_draw_split(g_debug_opts);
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
            __atomic_fetch_add(&h->used_size, len, __ATOMIC_RELAXED);  // heaps are thread-safe (no std::atomic_ref in NDK 26)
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
                // Until 0.1.214 usedSize counted the heap's buffers only.
                __atomic_fetch_add(&h->used_size, t->vk_img.alloc_bytes, __ATOMIC_RELAXED);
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
                        // sample_compare is translated with an explicit Lod 0 (cache v46, runtime-audit S11): a bias
                        // would move it off level 0, which the zero gradient before it never did.
                        cmp.mipLodBias = 0.0f;
                        if (vkCreateSampler(vk_dev, &cmp, nullptr, &s->vk_sampler_cmp) != VK_SUCCESS) {
                            s->vk_sampler_cmp = VK_NULL_HANDLE;
                            CYP_LOGW(kTag, "compare twin of sampler id=0x%llx failed; sample_compare uses the fallback",
                                     static_cast<unsigned long long>(s->gpu_id));
                        }
                    }
                    register_bindless_sampler_id(s->gpu_id, s->vk_sampler, s->vk_sampler_cmp);
                    CachedSampler winner{};
                    bool lost = false;
                    {
                        std::lock_guard clk(s_cache_mtx);
                        if (s_cached_dev == vk_dev) {
                            auto [it, inserted] =
                                s_cache.try_emplace(skey, CachedSampler{s->gpu_id, s->vk_sampler, s->vk_sampler_cmp});
                            if (!inserted) {
                                winner = it->second;
                                lost = true;
                            }
                        }
                    }
                    if (lost) {
                        // Another thread created the same configuration meanwhile (both missed the cache): use its
                        // sampler. This slot was not handed out yet; it is pointed at the winner's samplers before
                        // ours are destroyed (until 0.1.214 ours were kept: one more VkSampler per race).
                        const uint64_t my_id = s->gpu_id;
                        const VkSampler mine = s->vk_sampler, mine_cmp = s->vk_sampler_cmp;
                        register_bindless_sampler_id(my_id, winner.vk_sampler, winner.vk_sampler_cmp);
                        s->gpu_id = winner.gpu_id;
                        s->vk_sampler = winner.vk_sampler;
                        s->vk_sampler_cmp = winner.vk_sampler_cmp;
                        vkDestroySampler(vk_dev, mine, nullptr);
                        // Binding 7 at this slot still names ours when the winner has no compare twin: kept then.
                        if (mine_cmp != VK_NULL_HANDLE && winner.vk_sampler_cmp != VK_NULL_HANDLE) {
                            vkDestroySampler(vk_dev, mine_cmp, nullptr);
                        }
                        static std::atomic<uint32_t> s_races{0};
                        const uint32_t n = s_races.fetch_add(1, std::memory_order_relaxed) + 1;
                        if (n <= 4 || (n & (n - 1)) == 0) {
                            CYP_LOGI(kTag, "Sampler cache race #%u: id=0x%llx unused (same state as id=0x%llx), its "
                                     "VkSampler destroyed", n, static_cast<unsigned long long>(my_id),
                                     static_cast<unsigned long long>(winner.gpu_id));
                        }
                        g_stat_samplers_reused.fetch_add(1, std::memory_order_relaxed);
                        return s;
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
        return h ? __atomic_load_n(&h->used_size, __ATOMIC_RELAXED) : 0;
    }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "currentAllocatedSize", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> uint64_t { return h ? h->size : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "maxAvailableSizeWithAlignment:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL, uint64_t) -> uint64_t {
        const uint64_t used = h ? __atomic_load_n(&h->used_size, __ATOMIC_RELAXED) : 0;
        const uint64_t r = (h && h->size > used) ? (h->size - used) : 0;
        if (h) stage0::note_max_available(h, h->size, r);
        return r;
    }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "type", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> uint64_t { return h ? h->type : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "storageMode", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL) -> uint64_t { return h ? h->storage_mode : 0; }));
    objc::register_method(ExtraMetalTypes::cls_heap(), "setPurgeableState:", reinterpret_cast<objc::IMP>(+[](ExtraMetalTypes::Heap* h, objc::SEL, uint64_t s) -> uint64_t { return note_set_purgeable(2, h, s); }));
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
    objc::register_method(g_cls_buffer, "allocatedSize", reinterpret_cast<objc::IMP>(&buf_allocated_size));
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
    objc::register_method(g_cls_buffer, "setPurgeableState:", reinterpret_cast<objc::IMP>(+[](CypMTLBuffer* b, objc::SEL, uint64_t s) -> uint64_t { return note_set_purgeable(0, b, s); }));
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
        // BC texture stored decoded (driver without BC, metal_runtime_bcn.inl): one staging buffer holds the blocks
        // and, after them, the decoded texels; the decode is recorded into the init batch now, its copy is queued
        // like every replaceRegion copy (the batch's pre-copy barrier orders the shader's writes before it).
        if (bcn::Kind bk; bcn::upload_kind(t, bk)) {
            const bool is3d = t->vk_img.depth > 1;
            const uint32_t dn = is3d ? static_cast<uint32_t>(std::max<uint64_t>(1, region.size.depth)) : 1u;
            bcn::Job job;
            uint64_t in_bytes = 0;
            // Planned with address 0 for the checks; the staging address is filled in below.
            const uint64_t out_bytes = bcn::plan(bk, 0, bytes_per_row, is3d ? bytes_per_image : 0, region.size.width,
                                                 region.size.height, dn, job, in_bytes);
            const VkPipeline pipe = out_bytes ? bcn::pipeline() : VK_NULL_HANDLE;
            if (pipe == VK_NULL_HANDLE) return;  // logged
            const uint64_t out_off = (in_bytes + 255) & ~uint64_t(255);
            vk::VkAllocatedBuffer staging{};
            if (!staging_acquire(out_off + out_bytes, staging) || staging.device_address == 0) {
                if (staging.buffer != VK_NULL_HANDLE) staging_recycle(staging);
                bcn::g_stat_skipped.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            std::memcpy(staging.mapped, bytes, static_cast<size_t>(in_bytes));
            job.src_addr = staging.device_address;
            job.dst_addr = staging.device_address + out_off;
            VkBufferImageCopy bic{};
            bic.bufferOffset = out_off;
            bic.bufferRowLength = job.blocks_x * 4u;
            bic.bufferImageHeight = job.blocks_y * 4u;
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->view_base_mip + static_cast<uint32_t>(level),
                                    is3d ? 0u : t->view_base_layer + static_cast<uint32_t>(slice), 1};
            bic.imageOffset = {static_cast<int32_t>(region.origin.x), static_cast<int32_t>(region.origin.y),
                               is3d ? static_cast<int32_t>(region.origin.z) : 0};
            bic.imageExtent = {static_cast<uint32_t>(region.size.width), static_cast<uint32_t>(region.size.height), dn};
            {
                SharedOrExclusive rec_lock(legacy_recording_lock(), kExReplaceRegion);
                std::lock_guard init_lock(g_init_mtx);
                const VkCommandBuffer ic = init_cmd_locked();
                if (ic == VK_NULL_HANDLE) {  // logged by init_begin_locked
                    g_init_staging.push_back(staging);
                    return;
                }
                bcn::record(ic, pipe, job);
                init_image_upload_locked(t->vk_img.image, VK_IMAGE_ASPECT_COLOR_BIT, t->vk_img.mip_levels,
                                         t->vk_img.array_layers, layout_now(t->vk_img), tex_home_layout(t),
                                         staging.buffer, bic);
                g_init_staging.push_back(staging);
                set_layout(t->vk_img, tex_home_layout(t));
            }
            bcn::note("replaceRegion", bk, job, in_bytes, out_bytes,
                      bcn::g_stat_replace.fetch_add(1, std::memory_order_relaxed) + 1);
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
        // Depth / stencil textures (Shared ones on Apple silicon): the copy addresses the depth aspect (stencil for
        // Stencil8), the layout transitions every aspect of the format. Until 0.1.214 both used the color aspect.
        const VkImageAspectFlags bar_aspect = vk_attachment_aspect(t->vk_img.format);
        const VkImageAspectFlags copy_aspect = !vk_format_is_depth(t->vk_img.format) ? VK_IMAGE_ASPECT_COLOR_BIT
                                               : vk_format_has_depth(t->vk_img.format) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                                                       : VK_IMAGE_ASPECT_STENCIL_BIT;
        bic.imageSubresource = {copy_aspect, t->view_base_mip + static_cast<uint32_t>(level),
                                is_3d_img ? 0u : t->view_base_layer + static_cast<uint32_t>(slice), 1};
        bic.imageOffset = {
            static_cast<int32_t>(region.origin.x), static_cast<int32_t>(region.origin.y),
            is_3d_img ? static_cast<int32_t>(region.origin.z) : 0};
        bic.imageExtent = {
            static_cast<uint32_t>(region.size.width), static_cast<uint32_t>(region.size.height),
            static_cast<uint32_t>(depth_n)};

        {
            // Recorded into the init batch: no vkQueueWaitIdle; the staging buffer is freed once the
            // batch's fence signals. The init batch has g_init_mtx since 2026-11-30 (docs/runtime-audit.md step 2.3;
            // g_vk_cmd_mtx exclusively until then, and still in legacy lock mode). The recording lock is held shared
            // (no recording target): only exclusive sections move a tracked layout away from the home layout
            // (blit_needs_exclusive), so the layout read here is the one every recorder sees. It is read and set
            // atomically: recording-mode threads (render pass begin, blits) read it at the same time; until 0.1.214 it
            // was set after the lock with a plain store.
            SharedOrExclusive rec_lock(legacy_recording_lock(), kExReplaceRegion);
            std::lock_guard init_lock(g_init_mtx);
            init_image_upload_locked(t->vk_img.image, bar_aspect, t->vk_img.mip_levels,
                                     t->vk_img.array_layers, layout_now(t->vk_img), tex_home_layout(t),
                                     staging.buffer, bic);
            g_init_staging.push_back(staging);
            set_layout(t->vk_img, tex_home_layout(t));
        }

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
    objc::register_method(g_cls_texture, "setPurgeableState:", reinterpret_cast<objc::IMP>(+[](CypMTLTexture* t, objc::SEL, uint64_t s) -> uint64_t { return note_set_purgeable(1, t, s); }));
    objc::register_method(g_cls_texture, "allocatedSize", reinterpret_cast<objc::IMP>(&tex_allocated_size));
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
            // The translator models Metal's 32-lane SIMD-group inside the 64/128-lane wave (air_lower_builtins.cpp,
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
        // Shared recording mode on pe->cmd_buf: pool list has g_cmd_pool_mtx, g_cmd_handles has g_cmd_book_mtx,
        // and pe->cmd_buf->rec_mtx serializes pe->subs without stalling sibling recording threads on g_vk_cmd_mtx.
        {
            RecGuard rg(pe->cmd_buf);
            VkCommandBuffer sec = VK_NULL_HANDLE;  // R6: a reset secondary that came with the pool, if any
            const VkCommandPool sec_pool = cmd_pool_acquire_locked(VK_COMMAND_BUFFER_LEVEL_SECONDARY, &sec);
            VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            cbai.commandPool = sec_pool;
            cbai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
            cbai.commandBufferCount = 1;
            if (sec == VK_NULL_HANDLE && sec_pool != VK_NULL_HANDLE) {
                if (vkAllocateCommandBuffers(g_vk->device(), &cbai, &sec) != VK_SUCCESS) sec = VK_NULL_HANDLE;
                if (sec != VK_NULL_HANDLE) hot_add(kHotCmdBufAllocs);
            }
            if (sec_pool == VK_NULL_HANDLE || sec == VK_NULL_HANDLE) {
                static std::atomic<uint32_t> s_warn{0};
                if (s_warn.fetch_add(1, std::memory_order_relaxed) < 4) {
                    CYP_LOGE(kTag, "Parallel render encoder: secondary command buffer allocation failed, sub-encoder dropped");
                }
                if (sec_pool != VK_NULL_HANDLE) {
                    cmd_pool_release_locked(sec_pool, nullptr, 0, VK_COMMAND_BUFFER_LEVEL_SECONDARY);
                }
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
                std::lock_guard hlock(g_cmd_book_mtx);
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
                if (sub->bc_draws) {  // per-draw breadcrumbs, in the order vkCmdExecuteCommands runs the sub-encoders
                    if (root) {
                        if (!root->bc_draws) root->bc_draws = new std::vector<uint32_t>();
                        root->bc_draws->insert(root->bc_draws->end(), sub->bc_draws->begin(), sub->bc_draws->end());
                    }
                    delete sub->bc_draws;
                    sub->bc_draws = nullptr;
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
    // memory barrier); a value only the CPU will set later cannot be waited for on the GPU here. Since 0.1.242 the
    // present of such a command buffer is held until the value is reached (PresentGate, ev_order::on_commit).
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
                         "relying on queue order (a present behind it waits for the value)", static_cast<void*>(ev),
                         static_cast<unsigned long long>(val),
                         static_cast<unsigned long long>(ev->signaled_value.load(std::memory_order_relaxed)));
            }
        }
    }));
    objc::register_method(g_cls_cmd_buf, "status", reinterpret_cast<objc::IMP>(&cb_status));
    objc::register_method(g_cls_cmd_buf, "setLabel:", reinterpret_cast<objc::IMP>(+[](CypMTLCommandBuffer*, objc::SEL, void*) {}));

    ExtraMetalTypes::cls_blit_enc() = objc::register_class("CypMTLBlitCommandEncoder", nsobj, sizeof(ExtraMetalTypes::BlitEncoder));
    // Buffer blits run on the GPU in command order (earlier builds did them with memcpy/memset at encode
    // time: before the GPU work that produces the source, and racing with in-flight readers of the
    // destination). Caller records into `cmd` under g_vk_cmd_mtx (either mode).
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
        // Recording mode (blit_needs_exclusive): only this command buffer is touched.
        RecOrExclusive cmd_lock(be->cmd_buf, blit_needs_exclusive(nullptr), kExBlitTexBuf);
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
        // BC texture stored decoded (driver without BC, metal_runtime_bcn.inl): the blocks are decoded into a
        // temporary Private buffer first, which then is the source of the copy below (texels, not blocks).
        if (bcn::Kind bk; bcn::upload_kind(dst, bk)) {
            const uint32_t dn = dst->vk_img.depth > 1 ? static_cast<uint32_t>(std::max<uint64_t>(1, ssize.depth)) : 1u;
            bcn::Job job;
            uint64_t in_bytes = 0;
            const uint64_t out_bytes = bcn::plan(bk, src->vk_buf.device_address + soff, sbpr, sbpi, ssize.width,
                                                 ssize.height, dn, job, in_bytes);
            if (out_bytes == 0) return;  // logged
            if (soff + in_bytes > src->vk_buf.size) {
                bcn::g_stat_skipped.fetch_add(1, std::memory_order_relaxed);
                static std::atomic<uint32_t> s_warn{0};
                if (s_warn.fetch_add(1, std::memory_order_relaxed) < 10) {
                    CYP_LOGW(kTag, "blit copyFromBuffer->Tex (BC decode): %llu bytes at +%llu past the buffer (%llu), "
                             "skipped", static_cast<unsigned long long>(in_bytes),
                             static_cast<unsigned long long>(soff), static_cast<unsigned long long>(src->vk_buf.size));
                }
                return;
            }
            const VkPipeline pipe = bcn::pipeline();
            // Private, not zeroed (the shader writes every byte). zero_from != 0 keeps a host mapping (new_mtl_buffer);
            // on the phones this path is for (Mali) that memory type is device-local as well.
            CypMTLBuffer* dec = pipe != VK_NULL_HANDLE ? new_mtl_buffer(dst->device, out_bytes, 0x20, out_bytes)
                                                       : nullptr;
            if (!dec || dec->vk_buf.buffer == VK_NULL_HANDLE || dec->vk_buf.device_address == 0) {
                if (dec) objc::release_object(dec);
                bcn::g_stat_skipped.fetch_add(1, std::memory_order_relaxed);
                return;  // pipeline failure logged; a failed allocation is logged by new_mtl_buffer
            }
            job.dst_addr = dec->vk_buf.device_address;
            {
                RecOrExclusive cmd_lock(be->cmd_buf, blit_needs_exclusive(dst), kExBlitUpload);
                flush_compute_writes_locked(be->cmd_buf);  // closes an open upload run, flushes deferred work
                bcn::record(be->cmd_buf->cmd, pipe, job);
                adopt_cb_transient(be->cmd_buf, dec, /*returned_to_game=*/false);  // freed once the buffer completed
            }
            bcn::note("blit", bk, job, in_bytes, out_bytes,
                      bcn::g_stat_blits.fetch_add(1, std::memory_order_relaxed) + 1);
            src = dec;
            soff = 0;
            sbpr = job.dst_row;
            sbpi = job.dst_slice;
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
            // Recording mode unless dst is a swapchain image (blit_needs_exclusive).
            RecOrExclusive cmd_lock(be->cmd_buf, blit_needs_exclusive(dst), kExBlitUpload);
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
                                     dst->vk_img.array_layers, layout_now(dst->vk_img),
                                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                g_stat_layout_site[kLaySiteUpload].fetch_add(1, std::memory_order_relaxed);
                cb->upload_image = dst->vk_img.image;
                cb->upload_home = tex_home_layout(dst);
                cb->upload_mips = dst->vk_img.mip_levels;
                cb->upload_layers = dst->vk_img.array_layers;
                cb->upload_n = 0;
                // What the image is in once this command buffer has run (the run is always closed inside it).
                set_layout(dst->vk_img, cb->upload_home);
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
        if (bcn::refuse_readback(src, "blit copyFromTexture:toBuffer:")) return;  // decoded BC texture (logged)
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
        // Recording mode unless src is a swapchain image (blit_needs_exclusive).
        RecOrExclusive cmd_lock(be->cmd_buf, blit_needs_exclusive(src), kExBlitReadback);
        g_stat_layout_site[kLaySiteReadback].fetch_add(2, std::memory_order_relaxed);
        flush_compute_writes_locked(be->cmd_buf);  // deferred buffer copies: ordered like before
        VkCommandBuffer cmd = be->cmd_buf->cmd;
        transfer_barrier_in(cmd);
        cmd_transition_image(cmd, src->vk_img.image, bar_aspect, src->vk_img.mip_levels, src->vk_img.array_layers,
                             layout_now(src->vk_img), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        vkCmdCopyImageToBuffer(cmd, src->vk_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst->vk_buf.buffer, 1, &bic);
        const VkImageLayout back = tex_home_layout(src);
        cmd_transition_image(cmd, src->vk_img.image, bar_aspect, src->vk_img.mip_levels, src->vk_img.array_layers,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, back);
        set_layout(src->vk_img, back);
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

        // Recording mode unless either texture is a swapchain image (blit_needs_exclusive).
        RecOrExclusive cmd_lock(be->cmd_buf, blit_needs_exclusive(src, dst), kExBlitTexCopy);
        if (dst->is_swapchain_image) {
            // A command buffer field: set under the lock (up to 0.1.214 before taking it).
            be->cmd_buf->swapchain_transitioned = true;
        }
        VkCommandBuffer cmd = be->cmd_buf->cmd;
        g_stat_layout_site[kLaySiteTexCopy].fetch_add(same_image ? 2 : 4, std::memory_order_relaxed);
        flush_compute_writes_locked(be->cmd_buf);  // deferred buffer copies: ordered like before
        cmd_transition_image(cmd, si.image, saspect, si.mip_levels, si.array_layers, layout_now(si), src_xfer);
        if (!same_image) {
            cmd_transition_image(cmd, di.image, daspect, di.mip_levels, di.array_layers, layout_now(di), dst_xfer);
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
        set_layout(si, src_after);
        set_layout(di, dst_after);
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
            // Recording mode unless t is a swapchain image (blit_needs_exclusive).
            RecOrExclusive cmd_lock(be->cmd_buf, blit_needs_exclusive(t), kExMipmap);
            g_stat_layout_site[kLaySiteMipmap].fetch_add(1, std::memory_order_relaxed);
            flush_compute_writes_locked(be->cmd_buf);  // deferred buffer copies: ordered like before
            VkCommandBuffer cmd = be->cmd_buf->cmd;
            transfer_barrier_in(cmd);
            cmd_transition_image(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT, img.mip_levels, layers, layout_now(img),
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
            set_layout(t->vk_img, home);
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
            // Static depth clamp: the clamp is part of the pipeline, so the bound PSO is resolved again.
            if (g_static_depth_clamp && e->cmd_buf && e->active_pso) enc_bind_pso_pipeline(e, e->active_pso);
        }
        if (mode != 0 && !g_dyn_ds.depth_clamp_enable && !g_static_depth_clamp) {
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
            uint64_t bda = alloc_args_ring(enc->rec, enc->cmd_buf, bytes, static_cast<size_t>(len), &vb, &vo);
            enc->vs_buf_base[idx] = bda;
            enc->vs_args.buffers[idx] = bda;
            if (stage_args_slot_in_table(idx)) enc->vs_args_dirty = true;
            ubo_slot_set_ring(enc->vs_ubo, idx, vb, bda, vo, kArgsRingBytes);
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
            uint64_t bda = alloc_args_ring(enc->rec, enc->cmd_buf, bytes, static_cast<size_t>(len), &vb, &vo);
            enc->vs_buf_base[idx] = bda;
            enc->vs_args.buffers[idx] = bda;
            if (stage_args_slot_in_table(idx)) enc->vs_args_dirty = true;
            ubo_slot_set_ring(enc->vs_ubo, idx, vb, bda, vo, kArgsRingBytes);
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
            ubo_slot_set_buffer(enc->fs_ubo, idx, buf);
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
                ubo_slot_set_buffer(enc->fs_ubo, idx, b);
                if (enc->fs_args.buffers[idx] != bda) {
                    enc->fs_args.buffers[idx] = bda;
                    if (stage_args_slot_in_table(idx)) enc->fs_args_dirty = true;
                }
            }
        }));
    objc::register_method(g_cls_render_enc, "setFragmentBytes:length:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLRenderCommandEncoder* enc, objc::SEL, const void* bytes, uint64_t len, uint64_t idx) {
            if (!enc || idx >= 32 || !bytes || len == 0) return;
            VkBuffer vb = VK_NULL_HANDLE;
            VkDeviceSize vo = 0;
            uint64_t bda = alloc_args_ring(enc->rec, enc->cmd_buf, bytes, static_cast<size_t>(len), &vb, &vo);
            enc->fs_buf_base[idx] = bda;
            ubo_slot_set_ring(enc->fs_ubo, idx, vb, bda, vo, kArgsRingBytes);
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
            VkPipeline pipe = enc->bound_pipeline ? enc->bound_pipeline : render_pso_main_pipeline(enc->active_pso);
            if (pipe == VK_NULL_HANDLE) return;
            bool ready = ensure_bindless_infra();
            PushConstantsData pc{};
            if (ready) {
                resolve_draw_push_constants(enc, pc);
            }
            probe_log_draw(enc, "drawIndirect");
            RecGuard rg(enc->rec);
            if (ready) {
                bind_graphics_push_and_desc_locked(enc->rec, pc, enc);
            }
            if (!cmd_set_primitive_type(enc->rec, prim, enc->active_pso && !enc->active_pso->rasterization_enabled)) return;
            apply_raster_state_locked(enc);
            bind_vertex_buffers_locked(enc);
            vkCmdDrawIndirect(enc->rec->cmd, ibuf->vk_buf.buffer, ioff, 1, 16);
            draw_breadcrumb_locked(enc, "drawIndirect", 0, 0, 0, 0, nullptr, 0, 0);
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
            VkPipeline pipe = enc->bound_pipeline ? enc->bound_pipeline : render_pso_main_pipeline(enc->active_pso);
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
                bind_graphics_push_and_desc_locked(enc->rec, pc, enc);
            }
            if (!cmd_set_primitive_type(enc->rec, prim, enc->active_pso && !enc->active_pso->rasterization_enabled)) return;
            apply_raster_state_locked(enc);
            bind_index_buffer_locked(enc, ibuf->vk_buf.buffer, ioff, vk_it);
            bind_vertex_buffers_locked(enc);
            vkCmdDrawIndexedIndirect(enc->rec->cmd, indbuf->vk_buf.buffer, indoff, 1, 20);
            // Count 0: the index count is in the indirect arguments; the dump still checks the index buffer is live.
            draw_breadcrumb_locked(enc, "drawIndexedIndirect", 0, 0, 0, 0, ibuf, ioff,
                                   vk_it == VK_INDEX_TYPE_UINT16 ? 2u : 4u);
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
            ubo_slot_set_buffer(enc->cs_ubo, idx, buf);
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
                ubo_slot_set_buffer(enc->cs_ubo, idx, b);
                cenc_set_buffer_slot(enc, idx, base ? (base + off) : 0);
            }
        }));
    objc::register_method(g_cls_compute_enc, "setBytes:length:atIndex:",
        reinterpret_cast<objc::IMP>(+[](CypMTLComputeCommandEncoder* enc, objc::SEL, const void* bytes, uint64_t len, uint64_t idx) {
            if (!enc || idx >= 32 || !bytes || len == 0) return;
            VkBuffer vb = VK_NULL_HANDLE;
            VkDeviceSize vo = 0;
            uint64_t bda = alloc_args_ring(enc->cmd_buf, enc->cmd_buf, bytes, static_cast<size_t>(len), &vb, &vo);
            enc->cs_buf_base[idx] = bda;
            ubo_slot_set_ring(enc->cs_ubo, idx, vb, bda, vo, kArgsRingBytes);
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
            const VkPipeline pipe = cenc_prepare_dispatch_args(enc, tg, no_grid, pc);
            if (pipe == VK_NULL_HANDLE) return;
            const bool legacy = legacy_record_paths();
            if (legacy) {  // see cenc_dispatch
                RecGuard rg(enc->cmd_buf);
                if (!cenc_dispatch_prologue_locked(enc, pipe, pc, /*indirect=*/true)) return;
            }
            RecGuard rg(enc->cmd_buf);
            if (!legacy && !cenc_dispatch_prologue_locked(enc, pipe, pc, /*indirect=*/true)) return;
            cs_tg_stats::count_indirect(tg);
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
