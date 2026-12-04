// metal_runtime.cpp, part: MTLLibrary and MTLFunction, shader diagnostics.
// Libraries and functions, stub and null shaders, fallback tagging, SPIR-V / AIR dumps, translation stats.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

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
// Whether pipelines can be compiled from the function: it has a VkShaderModule, or one can be made from the SPIR-V
// disk cache for each compile (CypMTLFunction::module_on_disk).
inline bool fn_has_module(const CypMTLFunction* fn) {
    return fn && (fn->module != VK_NULL_HANDLE || fn->module_on_disk);
}

// Ray tracing hooks, defined in metal_runtime_raytracing.inl.
namespace rt {
VkPipelineLayout pipeline_layout();
bool bind_top_level_locked(VkCommandBuffer cmd) CYP_REQUIRES_SHARED(g_vk_cmd_mtx);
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
