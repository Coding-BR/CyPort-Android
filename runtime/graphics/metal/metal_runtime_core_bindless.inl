// metal_runtime.cpp, part: Driver self-test, bindless infrastructure and the args ring.
// The u64 bitcast self-test, the shared bindless descriptor layout, texture buffers, sampler ids, the args
// ring (StageArgs tables) and the null-page buffer.
// Included by metal_runtime.cpp inside its anonymous namespace, at this point of the file: one translation unit,
// so everything above in metal_runtime.cpp and its earlier parts is visible here (docs/runtime-audit.md,
// phase 5: split without changing the compiled code).

// --- Driver self-test ----------------------------------------------------------------------------------------
// One compute dispatch (shaders/driver_selftest.comp) before the first shader is translated: does the driver's
// compiler split a u64 into its two 32-bit words correctly through OpBitcast? The address guard of every translated
// shader does exactly that. Mesa Turnip does; Qualcomm's proprietary compiler returns the low word with its upper
// 16 bits cleared when the value was loaded from a push constant or from memory, and the game lost the GPU device
// in its first frames (0.1.106-0.1.119). A wrong answer switches the translator to convert + shift
// (set_u64_split_by_bitcast_ok). The result is measured, not assumed from the driver's name, so a driver that
// fixes or shares the defect is handled without a new build.
const uint32_t kDriverSelftestSpv[] = {
#include "shaders/driver_selftest.spv.inc"
};

void run_driver_selftest() {
    const VkDevice dev = g_vk->device();
    const uint64_t kValue = 0x0000004012345678ULL, kMemValue = 0x00000040FEDCBA98ULL;
    vk::VkAllocatedBuffer buf{};
    VkShaderModule mod = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    const char* failed = nullptr;
    uint64_t r[8] = {};
    std::unique_lock pool_lock(g_ctx_pool_mtx);  // VkContext's one-time command pool (cmd is allocated from it)
    do {
        if (!g_vk->create_buffer(256, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buf) ||
            !buf.mapped || buf.device_address == 0) {
            failed = "buffer";
            break;
        }
        auto* words = static_cast<uint64_t*>(buf.mapped);
        std::memset(words, 0, 256);
        words[16] = kMemValue;
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = sizeof(kDriverSelftestSpv);
        smci.pCode = kDriverSelftestSpv;
        if (vkCreateShaderModule(dev, &smci, nullptr, &mod) != VK_SUCCESS) {
            failed = "shader module";
            break;
        }
        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = g_shared_pipeline_layout;
        if (vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, nullptr, &pipe) != VK_SUCCESS) {
            failed = "pipeline";
            break;
        }
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = g_vk->command_pool();
        cai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cai.commandBufferCount = 1;
        if (vkAllocateCommandBuffers(dev, &cai, &cmd) != VK_SUCCESS) {
            failed = "command buffer";
            break;
        }
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(cmd, &bi);
        uint64_t pc[sizeof(PushConstantsData) / sizeof(uint64_t)] = {};
        pc[0] = buf.device_address;        // results
        pc[1] = buf.device_address + 128;  // words[16]
        pc[2] = kValue;
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushConstants(cmd, g_shared_pipeline_layout, VK_SHADER_STAGE_ALL, 0, sizeof(pc), pc);
        vkCmdDispatch(cmd, 1, 1, 1);
        vkEndCommandBuffer(cmd);
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        VkResult res;
        {
            std::lock_guard qlock(g_vk->queue_mutex());
            res = vkQueueSubmit(g_vk->graphics_queue(), 1, &si, VK_NULL_HANDLE);
            if (res == VK_SUCCESS) res = vkQueueWaitIdle(g_vk->graphics_queue());
        }
        if (res != VK_SUCCESS) {
            failed = "submit";
            break;
        }
        std::memcpy(r, words, sizeof(r));
        if (r[7] != 0x600DC0DEu) failed = "the shader did not write its results";
    } while (false);
    if (cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(dev, g_vk->command_pool(), 1, &cmd);
    pool_lock.unlock();
    if (pipe != VK_NULL_HANDLE) vkDestroyPipeline(dev, pipe, nullptr);
    if (mod != VK_NULL_HANDLE) vkDestroyShaderModule(dev, mod, nullptr);
    if (buf.buffer != VK_NULL_HANDLE) g_vk->destroy_buffer(buf);
    if (failed) {
        // Nothing measured: keep the form that is right on the driver the runtime was developed on.
        CYP_LOGW(kTag, "Driver self-test did not run (%s): the translator keeps its default 64-bit split", failed);
        return;
    }
    const bool bitcast_ok = r[0] == (kValue & 0xFFFFFFFFu) && r[1] == (kValue >> 32) &&
                            r[2] == (kMemValue & 0xFFFFFFFFu) && r[3] == (kMemValue >> 32);
    const bool convert_ok = r[4] == (kValue & 0xFFFFFFFFu) && r[5] == (kValue >> 32) && r[6] == kMemValue;
    set_u64_split_by_bitcast_ok(bitcast_ok && !(g_force_shader_quirks.load(std::memory_order_relaxed) & 2u));
    if (bitcast_ok) {
        CYP_LOGI(kTag, "Driver self-test: u64 -> 2 x u32 by OpBitcast is correct");
    } else {
        CYP_LOGW(kTag, "Driver self-test: OpBitcast u64 -> uvec2 is WRONG on this driver (words 0x%llx / 0x%llx of "
                 "0x%llx, 0x%llx / 0x%llx of 0x%llx from memory): the translator splits with convert + shift instead",
                 static_cast<unsigned long long>(r[0]), static_cast<unsigned long long>(r[1]),
                 static_cast<unsigned long long>(kValue), static_cast<unsigned long long>(r[2]),
                 static_cast<unsigned long long>(r[3]), static_cast<unsigned long long>(kMemValue));
        if (!convert_ok) {
            CYP_LOGE(kTag, "Driver self-test: convert + shift is wrong as well (0x%llx / 0x%llx, joined 0x%llx): "
                     "translated shaders cannot guard their addresses on this driver",
                     static_cast<unsigned long long>(r[4]), static_cast<unsigned long long>(r[5]),
                     static_cast<unsigned long long>(r[6]));
        }
    }
}

bool ensure_bindless_infra() {
    if (g_bindless_ready.load(std::memory_order_acquire)) return true;
    if (!g_vk || g_vk->device() == VK_NULL_HANDLE) return false;
    std::lock_guard lock(g_bindless_mtx);
    if (g_bindless_ready.load(std::memory_order_relaxed)) return true;

    VkDevice dev = g_vk->device();
    // Storage images (binding 2) share the sampled-texture slot numbering; clamp to device limits.
    {
        VkPhysicalDeviceDescriptorIndexingProperties dip{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_PROPERTIES};
        VkPhysicalDeviceProperties2 pp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        pp2.pNext = &dip;
        vkGetPhysicalDeviceProperties2(g_vk->physical_device(), &pp2);
        uint32_t lim = std::min(dip.maxPerStageDescriptorUpdateAfterBindStorageImages,
                                dip.maxDescriptorSetUpdateAfterBindStorageImages);
        g_max_bindless_storage = std::min(kMaxBindlessTextures, lim);
        CYP_LOGI(kTag, "Bindless storage images: %u slots (device limit %u)", g_max_bindless_storage, lim);
        // Bindings 0 (2D array), 3 (3D) and 4 (cube array) are all sampled images.
        uint32_t slim = std::min(dip.maxPerStageDescriptorUpdateAfterBindSampledImages,
                                 dip.maxDescriptorSetUpdateAfterBindSampledImages);
        // Binding 6 (depth-compare views) must cover the full slot range: shaders mask slots with
        // kBindlessTextureSlots - 1 and nothing narrower.
        g_max_bindless_depth = slim >= 2 * kMaxBindlessTextures ? kMaxBindlessTextures : 0;
        const uint32_t used = kMaxBindlessTextures + g_max_bindless_depth;
        g_max_bindless_extra = slim > used ? std::min(kMaxBindlessTextures, (slim - used) / 2) : 0;
        CYP_LOGI(kTag, "Bindless 3D/cube textures: %u slots each, depth-compare: %u (sampled-image limit %u)",
                 g_max_bindless_extra, g_max_bindless_depth, slim);
        if (g_max_bindless_depth == 0) {
            CYP_LOGE(kTag, "Sampled-image limit %u < %u: no depth-compare table, sample_compare shaders are invalid",
                     slim, 2 * kMaxBindlessTextures);
        }
    }
    const uint32_t binding_count = 8;
    VkDescriptorSetLayoutBinding bindings[8]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[0].descriptorCount = kMaxBindlessTextures;
    bindings[0].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    bindings[1].descriptorCount = kMaxBindlessSamplers;
    bindings[1].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[2].binding = 2;
    bindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[2].descriptorCount = g_max_bindless_storage;
    bindings[2].stageFlags = VK_SHADER_STAGE_ALL;
    for (uint32_t b = 3; b <= 4; ++b) {
        bindings[b].binding = b;
        bindings[b].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        bindings[b].descriptorCount = g_max_bindless_extra;
        bindings[b].stageFlags = VK_SHADER_STAGE_ALL;
    }
    // Binding 5: 3D storage images (compute-written LUTs / volumes), same slot numbering.
    bindings[5].binding = 5;
    bindings[5].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    bindings[5].descriptorCount = std::min(g_max_bindless_storage, g_max_bindless_extra);
    bindings[5].stageFlags = VK_SHADER_STAGE_ALL;
    // Binding 6: depth-compare 2D-array views; binding 7: compareEnable samplers (same slot numbering).
    bindings[6].binding = 6;
    bindings[6].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    bindings[6].descriptorCount = g_max_bindless_depth;
    bindings[6].stageFlags = VK_SHADER_STAGE_ALL;
    bindings[7].binding = 7;
    bindings[7].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
    bindings[7].descriptorCount = kMaxBindlessSamplers;
    bindings[7].stageFlags = VK_SHADER_STAGE_ALL;

    constexpr VkDescriptorBindingFlags kBindlessFlags =
        VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT | VK_DESCRIPTOR_BINDING_UPDATE_AFTER_BIND_BIT;
    VkDescriptorBindingFlags bflags[8] = {kBindlessFlags, kBindlessFlags, kBindlessFlags, kBindlessFlags,
                                          kBindlessFlags, kBindlessFlags, kBindlessFlags, kBindlessFlags};
    VkDescriptorSetLayoutBindingFlagsCreateInfo bfci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO};
    bfci.bindingCount = binding_count;
    bfci.pBindingFlags = bflags;

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.pNext = &bfci;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_UPDATE_AFTER_BIND_POOL_BIT;
    dslci.bindingCount = binding_count;
    dslci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(dev, &dslci, nullptr, &g_bindless_set_layout) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkCreateDescriptorSetLayout (bindless) failed");
        return false;
    }

    VkDescriptorPoolSize pool_sizes[3]{};
    pool_sizes[0] = {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                     kMaxBindlessTextures + 2 * g_max_bindless_extra + g_max_bindless_depth};
    pool_sizes[1] = {VK_DESCRIPTOR_TYPE_SAMPLER, 2 * kMaxBindlessSamplers};
    pool_sizes[2] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                     std::max(1u, g_max_bindless_storage + std::min(g_max_bindless_storage, g_max_bindless_extra))};
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_UPDATE_AFTER_BIND_BIT;
    dpci.maxSets = 1;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = pool_sizes;
    if (vkCreateDescriptorPool(dev, &dpci, nullptr, &g_bindless_pool) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkCreateDescriptorPool (bindless) failed");
        return false;
    }

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = g_bindless_pool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &g_bindless_set_layout;
    if (vkAllocateDescriptorSets(dev, &dsai, &g_bindless_set) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkAllocateDescriptorSets (bindless) failed");
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_ALL;
    pcr.offset = 0;
    pcr.size = sizeof(PushConstantsData);
    {
        VkPhysicalDeviceProperties pdp{};
        vkGetPhysicalDeviceProperties(g_vk->physical_device(), &pdp);
        if (pdp.limits.maxPushConstantsSize < pcr.size) {
            // Translated shaders read buffer(0..7) addresses from push constants past this limit: nothing works.
            CYP_LOGE(kTag, "maxPushConstantsSize %u < %u bytes of PushConstantsData: shaders will read garbage "
                     "buffer addresses (lower kPcInlineBufs)", pdp.limits.maxPushConstantsSize, pcr.size);
        } else {
            CYP_LOGI(kTag, "Push constants: %u of %u bytes (%u inline buffer addresses per stage)", pcr.size,
                     pdp.limits.maxPushConstantsSize, kPcInlineBufs);
        }
    }
    {
        // What the device's subgroups can do decides how Metal's SIMD-group operations are translated. Turnip has
        // every operation the translator uses; Qualcomm's driver has no clustered ones (and its compiler crashes on
        // them), so those are emulated there. Must be known before the first shader is translated.
        VkPhysicalDeviceSubgroupProperties sgp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &sgp;
        vkGetPhysicalDeviceProperties2(g_vk->physical_device(), &p2);
        const bool clustered = (sgp.supportedOperations & VK_SUBGROUP_FEATURE_CLUSTERED_BIT) != 0;
        const uint32_t forced = g_force_shader_quirks.load(std::memory_order_relaxed);
        set_subgroup_clustered_supported(clustered && !(forced & 1u));
        set_subgroup_inactive_source_unsafe(!g_vk->is_mesa_turnip() || (forced & 8u) != 0);
        if (forced != 0) {
            CYP_LOGW(kTag, "SHADER QUIRKS forced (cyport_shader_quirks, mask %u): %s%s%s -- shaders are translated as "
                     "for Qualcomm's driver (own cache variant, the first start translates them again); diagnostic, "
                     "remove the file afterwards", forced, (forced & 1u) ? "no clustered subgroup ops; " : "",
                     (forced & 2u) ? "u64 split by OpUConvert; " : "",
                     (forced & 8u) ? "broadcasts never read a lane that is not running" : "");
        }
        constexpr VkSubgroupFeatureFlags kUsed =
            VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT | VK_SUBGROUP_FEATURE_BALLOT_BIT |
            VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
        constexpr VkShaderStageFlags kStages = VK_SHADER_STAGE_FRAGMENT_BIT | VK_SHADER_STAGE_COMPUTE_BIT;
        CYP_LOGI(kTag, "Subgroups: size %u, stages 0x%x, operations 0x%x; clustered reductions %s",
                 sgp.subgroupSize, sgp.supportedStages, sgp.supportedOperations,
                 clustered ? "native" : "emulated with two whole-wave reductions (the device has none)");
        // The size translated shaders run at: the device's subgroupSize, or 64 where the pipelines pin it (Adreno
        // 6xx / 7xx report 128; vk_context.cpp "Wave size" line).
        const uint32_t wave = g_vk->translated_subgroup_size();
        if ((sgp.supportedOperations & kUsed) != kUsed || (sgp.supportedStages & kStages) != kStages ||
            wave != vk::VkContext::kTranslatorWave) {
            // The translation models a 64-lane wave as two 32-lane SIMD-groups and uses these operations in
            // fragment and compute shaders; nothing replaces them yet.
            CYP_LOGE(kTag, "Subgroups: the translator needs size 64 (shaders run %u), operations 0x%x and stages "
                     "0x%x; shaders with SIMD-group operations may be miscompiled or rejected on this driver", wave,
                     kUsed, kStages);
        }
    }

    // EXP kExpQcomUboCbuffers (metal_shaders.hpp kUboSet): set 2 = push-descriptor UBOs of [[buffer(0..7)]] (vertex /
    // compute: bindings 0-7, fragment: 8-15); set 1 stays empty (ray tracing layouts use it for structures, and their
    // kernels get no UBOs). Must be known before the first shader is translated (its own cache variant).
    set_ubo_cbuffers(g_vk->ubo_cbuffers());
    set_clip_distance_emulated(g_vk->clip_distance_emulated());  // Mali: no shaderClipDistance
    VkDescriptorSetLayout set_layouts[3] = {g_bindless_set_layout, VK_NULL_HANDLE, VK_NULL_HANDLE};
    uint32_t n_set_layouts = 1;
    if (g_vk->ubo_cbuffers()) {
        VkDescriptorSetLayoutCreateInfo empty{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        VkDescriptorSetLayoutBinding ub[2 * kPcInlineBufs]{};
        for (uint32_t i = 0; i < 2 * kPcInlineBufs; ++i) {
            ub[i].binding = i;
            ub[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            ub[i].descriptorCount = 1;
            ub[i].stageFlags = i < kPcInlineBufs ? (VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_COMPUTE_BIT)
                                                 : VK_SHADER_STAGE_FRAGMENT_BIT;
        }
        VkDescriptorSetLayoutCreateInfo pdl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        pdl.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR;
        pdl.bindingCount = 2 * kPcInlineBufs;
        pdl.pBindings = ub;
        if (vkCreateDescriptorSetLayout(dev, &empty, nullptr, &set_layouts[1]) == VK_SUCCESS &&
            vkCreateDescriptorSetLayout(dev, &pdl, nullptr, &set_layouts[2]) == VK_SUCCESS) {
            n_set_layouts = 3;
            CYP_LOGI(kTag, "Constant buffers as UBOs (EXP): pipeline layout set %u = %u push-descriptor uniform "
                     "buffers; constant [[buffer(0..7)]] loads at constant offsets read them", kUboSet,
                     2 * kPcInlineBufs);
        } else {
            CYP_LOGE(kTag, "Constant buffers as UBOs: descriptor set layouts failed; experiment off");
            set_ubo_cbuffers(false);
        }
    }
    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = n_set_layouts;
    plci.pSetLayouts = set_layouts;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (vkCreatePipelineLayout(dev, &plci, nullptr, &g_shared_pipeline_layout) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkCreatePipelineLayout (shared bindless) failed");
        return false;
    }

    if (!g_vk->create_buffer(
            kArgsRingBytes,
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            g_args_ring)) {
        CYP_LOGE(kTag, "create_buffer (args ring) failed");
        return false;
    }
    register_buffer_range(g_args_ring.device_address, g_args_ring.size, "args-ring");
    // The shader pointer guard (air_lower_memory.cpp guard_addr) adds the redirect offset (< 512 KiB) to the LOW 32
    // bits of null_bda only, so null_bda must be kNullBufAlign-aligned: the buffer is over-allocated by one alignment
    // unit and null_bda points at the first aligned address inside it.
    constexpr VkDeviceSize kNullBufAlign = 1024 * 1024;
    if (g_vk->create_buffer(kNullBufBytes + kNullBufAlign, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                                VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, g_null_buf) &&
        g_null_buf.mapped && g_null_buf.device_address) {
        std::memset(g_null_buf.mapped, 0, kNullBufBytes + kNullBufAlign);
        g_null_bda = (g_null_buf.device_address + kNullBufAlign - 1) & ~(kNullBufAlign - 1);
        register_buffer_range(g_null_buf.device_address, kNullBufBytes + kNullBufAlign, "null-guard");
        CYP_LOGI(kTag, "Null-pointer guard buffer at 0x%llx (%llu KiB)", static_cast<unsigned long long>(g_null_bda),
                 static_cast<unsigned long long>(kNullBufBytes / 1024));
    } else {
        CYP_LOGW(kTag, "Null-pointer guard buffer unavailable: nil Metal buffer pointers will fault the GPU");
    }
    if (g_vk->create_buffer(sizeof(TexBufEntry) * kMaxBindlessTextures, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, g_tbuf_table) &&
        g_tbuf_table.mapped && g_tbuf_table.device_address) {
        std::memset(g_tbuf_table.mapped, 0, sizeof(TexBufEntry) * kMaxBindlessTextures);
        g_tbuf_table_bda = g_tbuf_table.device_address;
        register_buffer_range(g_tbuf_table_bda, sizeof(TexBufEntry) * kMaxBindlessTextures, "texture-buffer-table");
    } else {
        CYP_LOGW(kTag, "Texture-buffer table unavailable: texture_buffer shader access reads zero");
    }
    if (!g_vk->create_buffer(kBcSlots * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                             g_breadcrumb_buf) || !g_breadcrumb_buf.mapped) {
        CYP_LOGW(kTag, "GPU breadcrumb buffer unavailable; DEVICE_LOST reports will lack the faulting dispatch");
        g_breadcrumb_buf = {};
    } else {
        std::memset(g_breadcrumb_buf.mapped, 0, kBcSlots * 4);
        // Adreno 830 (Odin3 / 8 Elite shadow-pass DEVICE_LOST at a random time, docs/workarounds.md): every run is a
        // forensic run, so the first crash already names the draw (the user's wish: no second run to reproduce it).
        if (!g_bc_forensic && device::gpu_model_code() == 0x830) {
            g_bc_forensic = true;
            CYP_LOGI(kTag, "GPU breadcrumbs: forensic in every run on Adreno 830 (open DEVICE_LOST hunt; slower)");
        }
        if (g_perf_diag || g_bc_forensic) {
            init_gpu_timestamps(dev);
        } else {
            CYP_LOGI(kTag, "GPU timestamps off (launcher: performance diagnostics disabled): no GPU profile in the log");
        }
        // Per-draw breadcrumbs (metal_runtime_diag_gpu.inl): forensic runs on drivers with VK_AMD_buffer_marker.
        if (g_bc_forensic) {
            if (!g_vk->write_buffer_marker() && device::gpu_vendor_id() == 0x13B5 && g_debug_opts.mali_draw_records) {
                // ARM Mali (metal_runtime_diag_gpu.inl, g_draw_bc_record_only): CPU records only.
                g_draw_bc_info = new std::vector<DrawBcInfo>(kDrawBcSlots);
                g_draw_bc_on = true;
                g_draw_bc_record_only = true;
                CYP_LOGI(kTag, "Per-draw records: on, CPU only (ARM Mali has no VK_AMD_buffer_marker, %u slots): a "
                               "DEVICE_LOST report lists the suspect pass's pipelines and the draws whose buffers held a "
                               "bad pointer (marker cyport_no_mali_draw_records turns this off)", kDrawBcSlots);
            } else if (!g_vk->write_buffer_marker()) {
                CYP_LOGI(kTag, "Per-draw GPU breadcrumbs: unavailable (the driver has no VK_AMD_buffer_marker): a "
                               "DEVICE_LOST report names the render pass, not the draw");
            } else if (!g_vk->create_buffer(kDrawBcSlots * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                            g_draw_bc_buf) || !g_draw_bc_buf.mapped) {
                CYP_LOGW(kTag, "Per-draw GPU breadcrumbs: buffer unavailable");
                g_draw_bc_buf = {};
            } else {
                std::memset(g_draw_bc_buf.mapped, 0, kDrawBcSlots * 4);
                g_draw_bc_info = new std::vector<DrawBcInfo>(kDrawBcSlots);
                g_draw_bc_on = true;
                CYP_LOGI(kTag, "Per-draw GPU breadcrumbs: on (VK_AMD_buffer_marker after every draw, %u slots): a "
                               "DEVICE_LOST report names the first unfinished draw of the suspect render pass and its "
                               "buffers", kDrawBcSlots);
                // Adreno 830 (Odin3 / 8 Elite shadow-pass DEVICE_LOST, docs/workarounds.md): Private buffers get a host
                // mapping for this forensic run, so the report can read the faulting draw's indices (largest index) even if
                // mapping on demand after the loss fails. Only this run; normal runs keep Private buffers unmapped.
                if (device::gpu_model_code() == 0x830 && !g_legacy_private_mapped.load(std::memory_order_relaxed)) {
                    g_legacy_private_mapped.store(true, std::memory_order_relaxed);
                    CYP_LOGI(kTag, "Per-draw GPU breadcrumbs on Adreno 830: Private MTLBuffers are host-mapped in this run "
                                   "(index buffers readable in the DEVICE_LOST report)");
                }
            }
        }
    }

    // Fallback resources: EVERY slot of every bindless binding starts out holding a valid descriptor
    // (zeroed 1x1 images, default sampler). Shaders mask their slot index into the table, so nil or
    // unregistered handles read black instead of touching an unwritten descriptor (GPU fault).
    auto make_fallback = [&](uint32_t depth, uint32_t layers, VkImageCreateFlags flags, VkImageUsageFlags usage,
                             vk::VkAllocatedImage& img) -> bool {
        if (!g_vk->create_image(1, 1, 1, layers, VK_FORMAT_R8G8B8A8_UNORM, usage | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                VK_IMAGE_ASPECT_COLOR_BIT, img, depth, flags)) {
            return false;
        }
        LegacyExclusive legacy(kExFallbackImage);
        std::lock_guard pool_lock(g_ctx_pool_mtx);  // VkContext's one-time command pool
        VkCommandBuffer cmd = g_vk->begin_one_time_commands();
        cmd_transition_image(cmd, img.image, VK_IMAGE_ASPECT_COLOR_BIT, 1, img.array_layers,
                             VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkClearColorValue zero{};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, img.array_layers};
        vkCmdClearColorImage(cmd, img.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &rng);
        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                             1, &mb, 0, nullptr, 0, nullptr);
        g_vk->end_one_time_commands(cmd);
        img.current_layout = VK_IMAGE_LAYOUT_GENERAL;
        return true;
    };
    const VkImageUsageFlags kFbUsage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    VkImageView fb_cube_view = VK_NULL_HANDLE;
    if (make_fallback(1, 1, 0, kFbUsage, g_fallback_img)) {
        g_fallback_view = create_2d_array_view(
            g_fallback_img.image, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT, 1, 1);
    }
    if (make_fallback(2, 1, 0, kFbUsage, g_fallback_img3d)) {
        g_fallback_view3d = g_fallback_img3d.view;  // VK_IMAGE_VIEW_TYPE_3D
    }
    if (make_fallback(1, 6, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_IMAGE_USAGE_SAMPLED_BIT, g_fallback_imgcube)) {
        fb_cube_view = create_2d_array_view(g_fallback_imgcube.image, VK_FORMAT_R8G8B8A8_UNORM,
                                            VK_IMAGE_ASPECT_COLOR_BIT, 1, 6, 0, 0, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
        g_fallback_view_cube = fb_cube_view;
    }

    VkSamplerCreateInfo sci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 16.0f;
    vkCreateSampler(dev, &sci, nullptr, &g_fallback_sampler);
    VkSamplerCreateInfo cmp_sci = sci;
    cmp_sci.compareEnable = VK_TRUE;
    cmp_sci.compareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    vkCreateSampler(dev, &cmp_sci, nullptr, &g_fallback_cmp_sampler);

    // Depth-compare fallback: 1x1 single-layer D32 cleared to 1.0 (far plane: unregistered shadow maps
    // compare as unoccluded under LESS_OR_EQUAL) in a format that supports Dref sampling.
    if (g_max_bindless_depth > 0) {
        const VkFormat fb_depth_fmt =
            format_supports_depth_compare(VK_FORMAT_D32_SFLOAT) ? VK_FORMAT_D32_SFLOAT : VK_FORMAT_D16_UNORM;
        if (g_vk->create_image(1, 1, 1, 1, fb_depth_fmt, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                               VK_IMAGE_ASPECT_DEPTH_BIT, g_fallback_img_depth)) {
            {
                LegacyExclusive legacy(kExFallbackImage);
                std::lock_guard pool_lock(g_ctx_pool_mtx);  // VkContext's one-time command pool
                VkCommandBuffer cmd = g_vk->begin_one_time_commands();
                cmd_transition_image(cmd, g_fallback_img_depth.image, VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1,
                                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
                VkClearDepthStencilValue far_depth{1.0f, 0};
                VkImageSubresourceRange rng{VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
                vkCmdClearDepthStencilImage(cmd, g_fallback_img_depth.image, VK_IMAGE_LAYOUT_GENERAL, &far_depth, 1, &rng);
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
                mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                     1, &mb, 0, nullptr, 0, nullptr);
                g_vk->end_one_time_commands(cmd);
            }
            g_fallback_img_depth.current_layout = VK_IMAGE_LAYOUT_GENERAL;
            g_fallback_view_depth = create_2d_array_view(g_fallback_img_depth.image, fb_depth_fmt,
                                                         VK_IMAGE_ASPECT_DEPTH_BIT, 1, 1);
        } else {
            CYP_LOGE(kTag, "Depth-compare fallback image (VkFormat %u) creation failed", static_cast<unsigned>(fb_depth_fmt));
        }
    }

    {
        struct FillSpec {
            uint32_t binding;
            VkDescriptorType type;
            uint32_t count;
            VkImageView view;
            VkSampler sampler;
        };
        const FillSpec specs[] = {
            {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kMaxBindlessTextures, g_fallback_view, VK_NULL_HANDLE},
            {1, VK_DESCRIPTOR_TYPE_SAMPLER, kMaxBindlessSamplers, VK_NULL_HANDLE, g_fallback_sampler},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, g_max_bindless_storage, g_fallback_view, VK_NULL_HANDLE},
            {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_extra, g_fallback_view3d, VK_NULL_HANDLE},
            {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_extra, fb_cube_view, VK_NULL_HANDLE},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, std::min(g_max_bindless_storage, g_max_bindless_extra),
             g_fallback_view3d, VK_NULL_HANDLE},
            {6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, g_max_bindless_depth, g_fallback_view_depth, VK_NULL_HANDLE},
            {7, VK_DESCRIPTOR_TYPE_SAMPLER, kMaxBindlessSamplers, VK_NULL_HANDLE, g_fallback_cmp_sampler},
        };
        uint32_t filled = 0;
        for (const auto& sp : specs) {
            if (sp.count == 0 || (sp.view == VK_NULL_HANDLE && sp.sampler == VK_NULL_HANDLE)) {
                CYP_LOGW(kTag, "Bindless binding %u: no fallback descriptor (count=%u); unwritten slots stay undefined",
                         sp.binding, sp.count);
                continue;
            }
            VkDescriptorImageInfo info{};
            info.imageView = sp.view;
            info.sampler = sp.sampler;
            info.imageLayout = sp.view ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_UNDEFINED;
            std::vector<VkDescriptorImageInfo> infos(sp.count, info);
            VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
            w.dstSet = g_bindless_set;
            w.dstBinding = sp.binding;
            w.dstArrayElement = 0;
            w.descriptorCount = sp.count;
            w.descriptorType = sp.type;
            w.pImageInfo = infos.data();
            vkUpdateDescriptorSets(dev, 1, &w, 0, nullptr);
            filled += sp.count;
        }
        if (g_max_bindless_extra < kMaxBindlessTextures || g_max_bindless_storage < kMaxBindlessTextures) {
            CYP_LOGW(kTag, "Bindless 3D/cube/storage tables smaller than %u slots: shader slot masking does not cover them",
                     kMaxBindlessTextures);
        }
        CYP_LOGI(kTag, "Bindless fallback descriptors written: %u", filled);
    }

    run_driver_selftest();  // before the first translation: it decides how shaders split 64-bit addresses
    init_dynamic_topology();
    g_bindless_ready.store(true, std::memory_order_release);
    CYP_LOGI(kTag, "Bindless infra ready: args_ring_bda=0x%llx",
             static_cast<unsigned long long>(g_args_ring.device_address));
    return true;
}

// Writes the sampled descriptor (binding 0) and, for ShaderWrite textures, the storage descriptor
// (binding 2) at the same slot. `layout` is the texture's home layout (tex_home_layout()).
void register_bindless_texture_id(uint64_t gpu_id, VkImageView array_view,
                                  VkImageLayout layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VkImageView storage_view = VK_NULL_HANDLE,
                                  uint32_t sampled_binding = 0) {
    if (!ensure_bindless_infra() || array_view == VK_NULL_HANDLE || gpu_id < 0x10000001ULL) return;
    uint32_t slot = static_cast<uint32_t>(gpu_id - 0x10000001ULL);
    const uint32_t table = sampled_binding == 0 ? kMaxBindlessTextures : g_max_bindless_extra;
    if (slot >= table) {
        CYP_LOGW(kTag, "bindless texture slot %u exceeds binding %u table (%u); texture unbound",
                 slot, sampled_binding, table);
        return;
    }
    std::lock_guard lock(g_bindless_mtx);
    VkDescriptorImageInfo di[2]{};
    di[0].imageView = array_view;
    di[0].imageLayout = layout;
    VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    w[0].dstSet = g_bindless_set;
    w[0].dstBinding = sampled_binding;
    w[0].dstArrayElement = slot;
    w[0].descriptorCount = 1;
    w[0].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w[0].pImageInfo = &di[0];
    uint32_t count = 1;
    // 2D/2D-array storage -> binding 2; 3D storage -> binding 5.
    const uint32_t storage_binding = sampled_binding == 3 ? 5u : 2u;
    const uint32_t storage_table = sampled_binding == 3 ? std::min(g_max_bindless_storage, g_max_bindless_extra)
                                                        : g_max_bindless_storage;
    if (storage_view != VK_NULL_HANDLE) {
        if (slot < storage_table) {
            di[1].imageView = storage_view;
            di[1].imageLayout = VK_IMAGE_LAYOUT_GENERAL;
            w[1].dstSet = g_bindless_set;
            w[1].dstBinding = storage_binding;
            w[1].dstArrayElement = slot;
            w[1].descriptorCount = 1;
            w[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            w[1].pImageInfo = &di[1];
            count = 2;
        } else {
            CYP_LOGW(kTag, "storage image slot %u exceeds binding %u table (%u); shader writes dropped",
                     slot, storage_binding, storage_table);
        }
    }
    vkUpdateDescriptorSets(g_vk->device(), count, w, 0, nullptr);
}

// Element layout of a texture-buffer pixel format as understood by the translated shaders
// (air_lower.hpp kTexBufKind*): returns {bytes per element, kind}; kind 0 = unsupported.
std::pair<uint32_t, uint32_t> texture_buffer_layout(uint64_t mtl_fmt) {
    switch (mtl_fmt) {
        case 53: case 54: return {4, 1};   // R32Uint / R32Sint (raw 32-bit)
        case 55: return {4, 2};            // R32Float
        case 10: return {1, 3};            // R8Unorm
        case 13: case 14: return {1, 4};   // R8Uint / R8Sint
        case 70: return {4, 5};            // RGBA8Unorm
        case 73: case 74: return {4, 6};   // RGBA8Uint / RGBA8Sint
        case 20: return {2, 7};            // R16Unorm (seen in 0.1.13 logs: had no access path)
        case 23: case 24: return {2, 8};   // R16Uint / R16Sint (raw 16-bit)
        case 25: return {2, 9};            // R16Float
        default: break;
    }
    return {0, 0};
}

void probe_log_draw(CypMTLRenderCommandEncoder* enc, const char* what);  // frame probe (defined with cenc_dispatch)

// Publishes texture buffer `tex` (backed by GPU memory at `addr`, `bytes` long) in the table.
void register_texture_buffer(CypMTLTexture* tex, uint64_t addr, uint8_t* host, uint64_t bytes) {
    auto [bpp, kind] = texture_buffer_layout(tex->mtl_pixel_format);
    tex->tbuf_addr = addr;
    tex->tbuf_host = host;
    tex->tbuf_bytes = bytes;
    tex->tbuf_bpp = bpp;
    if (kind == 0) {
        CYP_LOGW(kTag, "Texture buffer format %s(%llu) has no shader access path: reads return 0, writes dropped",
                 mtl_pixel_format_name(tex->mtl_pixel_format), static_cast<unsigned long long>(tex->mtl_pixel_format));
    }
    const uint32_t slot = static_cast<uint32_t>(tex->gpu_id - 0x10000001ULL);
    if (!ensure_bindless_infra() || !g_tbuf_table.mapped || tex->gpu_id < 0x10000001ULL || slot >= kMaxBindlessTextures) {
        CYP_LOGW(kTag, "Texture buffer slot %u not published (table full or unavailable)", slot);
        return;
    }
    const uint64_t elems = (bpp && kind) ? std::min<uint64_t>(bytes / bpp, tex->width) : 0;
    TexBufEntry e{addr, static_cast<uint32_t>(std::min<uint64_t>(elems, 0xFFFFFFFFu)), bpp | (kind << 8)};
    std::memcpy(static_cast<uint8_t*>(g_tbuf_table.mapped) + sizeof(TexBufEntry) * slot, &e, sizeof(e));
    static std::atomic<uint32_t> s_logs{0};
    if (s_logs.fetch_add(1, std::memory_order_relaxed) < 16) {
        CYP_LOGI(kTag, "Texture buffer id=0x%llx slot=%u %s x%llu elems at 0x%llx (%llu bytes, kind %u)",
                 static_cast<unsigned long long>(tex->gpu_id), slot, mtl_pixel_format_name(tex->mtl_pixel_format),
                 static_cast<unsigned long long>(elems), static_cast<unsigned long long>(addr),
                 static_cast<unsigned long long>(bytes), kind);
    }
}

// Binding 6 (depth-compare table) at the texture's slot. Only depth-aspect 2D-array views of formats with
// SAMPLED_IMAGE_DEPTH_COMPARISON qualify; other slots keep the D32 fallback, so sample_compare on a color
// texture or a stale handle reads "unoccluded" instead of faulting the GPU.
void register_bindless_depth_texture_id(uint64_t gpu_id, VkImageView array_view, VkFormat fmt,
                                        VkImageAspectFlags aspect, VkImageLayout layout) {
    if (array_view == VK_NULL_HANDLE || aspect != VK_IMAGE_ASPECT_DEPTH_BIT || gpu_id < 0x10000001ULL) return;
    if (!ensure_bindless_infra() || !format_supports_depth_compare(fmt)) return;
    const uint32_t slot = static_cast<uint32_t>(gpu_id - 0x10000001ULL);
    if (slot >= g_max_bindless_depth) {
        CYP_LOGW(kTag, "depth-compare slot %u exceeds binding 6 table (%u); shadow sampling reads the fallback",
                 slot, g_max_bindless_depth);
        return;
    }
    std::lock_guard lock(g_bindless_mtx);
    VkDescriptorImageInfo di{};
    di.imageView = array_view;
    di.imageLayout = layout;
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = g_bindless_set;
    w.dstBinding = 6;
    w.dstArrayElement = slot;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w.pImageInfo = &di;
    vkUpdateDescriptorSets(g_vk->device(), 1, &w, 0, nullptr);
    if (SlotDiag* d = slot_diag_locked(gpu_id)) d->depth_view = 1;
}

// `smp` -> binding 1, `cmp_smp` (compareEnable variant of the same MTLSamplerState) -> binding 7.
void register_bindless_sampler_id(uint64_t gpu_id, VkSampler smp, VkSampler cmp_smp) {
    if (!ensure_bindless_infra() || smp == VK_NULL_HANDLE || gpu_id < 0x20000001ULL) return;
    uint32_t slot = static_cast<uint32_t>(gpu_id - 0x20000001ULL);
    if (slot >= kMaxBindlessSamplers) {
        CYP_LOGW(kTag, "sampler slot %u exceeds bindless sampler table (%u); sampler unbound", slot, kMaxBindlessSamplers);
        return;
    }
    std::lock_guard lock(g_bindless_mtx);
    VkDescriptorImageInfo di[2]{};
    di[0].sampler = smp;
    di[1].sampler = cmp_smp;
    VkWriteDescriptorSet w[2]{{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}, {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET}};
    for (uint32_t i = 0; i < 2; ++i) {
        w[i].dstSet = g_bindless_set;
        w[i].dstBinding = i == 0 ? 1u : 7u;
        w[i].dstArrayElement = slot;
        w[i].descriptorCount = 1;
        w[i].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        w[i].pImageInfo = &di[i];
    }
    vkUpdateDescriptorSets(g_vk->device(), cmp_smp != VK_NULL_HANDLE ? 2u : 1u, w, 0, nullptr);
}

// The args ring (StageArgs / setBytes data read by recorded draws and dispatches) is a list of chunks.
// It used to wrap onto itself unconditionally, overwriting argument tables of work still queued on the
// GPU (frames stay in flight for 0.2-10 s here): shaders then read garbage buffer addresses. A chunk the
// cursor leaves is reused only once its RetireTicket is ready; otherwise another chunk is allocated.
//
// Blocks (R3, docs/runtime-audit.md, 2026-11-30): with ~4900 StageArgs tables and set*Bytes copies a frame, one
// g_bindless_mtx round per allocation was the busiest lock of the recording threads. A recording target (a command
// buffer, or a parallel sub-encoder's recording state) now takes a block of kArgsBlockMin .. kArgsBlockMax bytes from
// the cursor under the lock and fills it without one (CypMTLCommandBuffer::args_*). The command buffer holds a
// reference on every chunk its targets took blocks from (ArgsChunk::open) until it has its submission number; a chunk
// with references is neither reused nor freed, and its RetireTicket is only consulted once they are gone, so the
// ticket's submission target covers every command buffer that wrote into it. legacy_record_paths: one allocation per
// lock round as before, without references.
constexpr size_t kArgsMaxChunks = 16;  // 16 x 16 MiB
constexpr size_t kArgsSpareChunks = 2;  // idle chunks kept for the next burst before the surplus is freed
constexpr uint64_t kArgsTrimIdleFrames = 64;  // presents a chunk must have been out of use before it may be freed
constexpr VkDeviceSize kArgsBlockMin = 16ULL * 1024;   // first block of a recording target
constexpr VkDeviceSize kArgsBlockMax = 256ULL * 1024;  // blocks double up to this size
void unregister_buffer_range(uint64_t base, uint64_t released_frame);  // with the resource lifetime code below
struct ArgsChunk {
    vk::VkAllocatedBuffer buf{};
    RetireTicket ticket{};
    bool retired = false;
    uint32_t open = 0;  // command buffers with blocks in this chunk that do not have their submission number yet
    // Self-check (2026-12-05, Adreno 830 DEVICE_LOST hunt): the highest submission number of a command buffer that
    // took a block here, and copies made without a reference since the cursor last came here. Checked at reuse
    // against the GPU's completed submission, independently of the retire ticket (args_ring_check_reuse).
    uint64_t max_seq = 0;
    uint64_t unreferenced = 0;
};
// Args ring self-check counters, for the periodic "Args ring check" line (args_ring_check_stats).
std::atomic<uint64_t> g_args_reuses{0};          // chunk reuses checked
std::atomic<uint64_t> g_args_reuse_races{0};     // reuses while a command buffer that wrote into the chunk was not done
std::atomic<uint64_t> g_args_unref_copies{0};    // copies without a reference (their command buffer is not tracked)
std::atomic<uint64_t> g_args_delay_frames{0};    // cyport_args_ring_delay: extra presents before a chunk is reused
std::vector<ArgsChunk> g_args_chunks CYP_GUARDED_BY(g_bindless_mtx);  // [0] is g_args_ring
size_t g_args_cur CYP_GUARDED_BY(g_bindless_mtx) = 0;

// A chunk the cursor left may be reused (or freed) once no command buffer holds a reference on it and its ticket is
// ready. The reference count is checked first: the ticket fixes its submission target on its first ready check.
bool args_chunk_idle_locked(ArgsChunk& c) CYP_REQUIRES(g_bindless_mtx) {
    if (!(c.retired && c.open == 0 && retire_ticket_ready(c.ticket))) return false;
    // A/B for the Adreno 830 hunt: keep a retired chunk out of use for N more presents (cyport_args_ring_delay).
    const uint64_t delay = g_args_delay_frames.load(std::memory_order_relaxed);
    return delay == 0 || g_present_count.load(std::memory_order_relaxed) >= c.ticket.present + delay;
}

// Caller holds g_bindless_mtx; `c` is about to be written again. Independent of the retire ticket: every command
// buffer that took a block in it must have completed on the GPU. A failure means queued work reads argument tables
// that are being overwritten (garbage buffer addresses in shaders: a GPU fault on some drivers).
void args_ring_check_reuse(ArgsChunk& c, size_t index, bool forced) CYP_REQUIRES(g_bindless_mtx) {
    g_args_reuses.fetch_add(1, std::memory_order_relaxed);
    const uint64_t done = g_completed_seq.load(std::memory_order_acquire);
    if (c.max_seq > done) {
        const uint64_t n = g_args_reuse_races.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 16 || (n & (n - 1)) == 0) {
            CYP_LOGE(kTag, "ARGS RING RACE (x%llu): chunk %zu is reused while command buffer #%llu that wrote into it "
                     "has not completed (GPU completed #%llu, last submitted #%llu, ticket target #%llu, %s)",
                     static_cast<unsigned long long>(n), index, static_cast<unsigned long long>(c.max_seq),
                     static_cast<unsigned long long>(done),
                     static_cast<unsigned long long>(g_last_submitted_seq.load(std::memory_order_relaxed)),
                     static_cast<unsigned long long>(c.ticket.seq_target),
                     forced ? "forced: every chunk was in flight" : "the ticket said ready");
        }
    }
    c.max_seq = 0;
    c.unreferenced = 0;
}

// Caller holds g_bindless_mtx. Moves the cursor to a chunk the GPU no longer reads. False (cursor unchanged) only when
// every other chunk still has blocks of unnumbered command buffers in it and no chunk can be added.
bool args_ring_next_chunk() CYP_REQUIRES(g_bindless_mtx) {
    if (g_args_chunks.empty()) g_args_chunks.push_back({g_args_ring, {}, false, 0});
    g_args_chunks[g_args_cur].ticket = make_retire_ticket();
    g_args_chunks[g_args_cur].retired = true;
    size_t pick = SIZE_MAX;
    bool forced = false;
    for (size_t i = 0; i < g_args_chunks.size(); ++i) {
        if (i != g_args_cur && args_chunk_idle_locked(g_args_chunks[i])) {
            pick = i;
            break;
        }
    }
    if (pick == SIZE_MAX && g_args_chunks.size() < kArgsMaxChunks) {
        ArgsChunk c;
        if (g_vk->create_buffer(kArgsRingBytes,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, c.buf) &&
            c.buf.mapped && c.buf.device_address) {
            register_buffer_range(c.buf.device_address, c.buf.size,
                                  "args-ring chunk " + std::to_string(g_args_chunks.size()));
            g_args_chunks.push_back(c);
            pick = g_args_chunks.size() - 1;
            CYP_LOGI(kTag, "Args ring grew to %zu chunks (%llu MiB): earlier chunks are still in flight on the GPU",
                     g_args_chunks.size(), static_cast<unsigned long long>(g_args_chunks.size() * (kArgsRingBytes >> 20)));
        } else {
            g_vk->destroy_buffer(c.buf);
        }
    }
    if (pick == SIZE_MAX) {
        // Out of chunks: reuse the one retired longest ago (its data may still be read by queued work). Never one
        // with blocks of unnumbered command buffers: those are being filled right now, so overlapping them would
        // corrupt tables that are still being recorded, not only ones queued on the GPU.
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < g_args_chunks.size(); ++i) {
            if (i != g_args_cur && g_args_chunks[i].open == 0 && g_args_chunks[i].ticket.submits < oldest) {
                oldest = g_args_chunks[i].ticket.submits;
                pick = i;
            }
        }
        if (pick == SIZE_MAX && g_args_chunks[g_args_cur].open == 0) pick = g_args_cur;
        static std::atomic<uint32_t> s_warn{0};
        const uint32_t n = s_warn.fetch_add(1, std::memory_order_relaxed);
        if (n < 8 || (n & (n - 1)) == 0) {
            CYP_LOGW(kTag, "Args ring: all %zu chunks in flight (x%u): %s", g_args_chunks.size(), n + 1,
                     pick != SIZE_MAX ? "IN-FLIGHT DATA MAY BE OVERWRITTEN"
                                      : "every chunk is being recorded into, the allocation FAILS (null arguments)");
        }
        if (pick == SIZE_MAX) {
            g_args_chunks[g_args_cur].retired = false;  // still the cursor's chunk (full)
            return false;
        }
        forced = true;
    }
    args_ring_check_reuse(g_args_chunks[pick], pick, forced);  // a new chunk passes (max_seq 0)
    g_args_chunks[pick].retired = false;
    g_args_cur = pick;
    g_args_ring_cursor = 0;

    // Trim. Chunks are added while the GPU is far behind (loading, pipeline compiles: log 222855 reached 11 chunks,
    // 176 MiB, although a frame fills about a quarter of one) and then stayed for the rest of the run. A chunk whose
    // ticket is ready is read by nothing any more: beyond kArgsSpareChunks of them, one is freed per chunk change.
    // Never chunk 0 (g_args_ring, the bindless set-up refers to it) and never the one just picked.
    // A candidate must also have been idle for kArgsTrimIdleFrames presents: alloc_args_ring copies into its chunk
    // after dropping the lock, and a freed chunk (unlike a reused one) would fault a writer that was still on it
    // (blocks are covered by ArgsChunk::open; the delay is for the legacy path's unreferenced copies).
    const uint64_t presents = g_present_count.load(std::memory_order_relaxed);
    size_t ready = 0, victim = SIZE_MAX;
    for (size_t i = 1; i < g_args_chunks.size(); ++i) {
        if (i != g_args_cur && args_chunk_idle_locked(g_args_chunks[i]) &&
            presents >= g_args_chunks[i].ticket.present + kArgsTrimIdleFrames) {
            ++ready;
            victim = i;
        }
    }
    if (ready > kArgsSpareChunks && victim != SIZE_MAX) {
        unregister_buffer_range(g_args_chunks[victim].buf.device_address, g_present_count.load(std::memory_order_relaxed));
        g_vk->destroy_buffer(g_args_chunks[victim].buf);
        g_args_chunks.erase(g_args_chunks.begin() + static_cast<ptrdiff_t>(victim));
        if (g_args_cur > victim) --g_args_cur;
        static std::atomic<uint32_t> s_trims{0};
        const uint32_t n = s_trims.fetch_add(1, std::memory_order_relaxed) + 1;
        if (n <= 4 || (n & (n - 1)) == 0) {
            CYP_LOGI(kTag, "Args ring trimmed to %zu chunks (%llu MiB): the GPU caught up (x%u)", g_args_chunks.size(),
                     static_cast<unsigned long long>(g_args_chunks.size() * (kArgsRingBytes >> 20)), n);
        }
    }
    return true;
}

// Bytes reserved at the cursor (args_ring_reserve_locked). The chunk's fields are copied out: g_args_chunks may
// reallocate once the lock is dropped.
struct ArgsSpan {
    VkBuffer buffer = VK_NULL_HANDLE;
    uint8_t* host = nullptr;
    uint64_t bda = 0;  // device address of the chunk
    VkDeviceSize off = 0;
};
bool args_ring_reserve_locked(VkDeviceSize bytes, ArgsSpan& out) CYP_REQUIRES(g_bindless_mtx) {
    if (g_args_chunks.empty()) g_args_chunks.push_back({g_args_ring, {}, false, 0});
    if (g_args_ring_cursor + bytes > g_args_chunks[g_args_cur].buf.size && !args_ring_next_chunk()) return false;
    const vk::VkAllocatedBuffer& c = g_args_chunks[g_args_cur].buf;
    out.buffer = c.buffer;
    out.host = static_cast<uint8_t*>(c.mapped);
    out.bda = c.device_address;
    out.off = g_args_ring_cursor;
    g_args_ring_cursor += bytes;
    return true;
}

// A new block for recording target `target` of command buffer `owner` (R3). False: no block (the owner's reference
// list is full, or it was committed meanwhile, or the ring is exhausted): the caller allocates directly.
bool args_take_block(CypMTLCommandBuffer* target, CypMTLCommandBuffer* owner, VkDeviceSize need)
    CYP_EXCLUDES(g_bindless_mtx) {
    hot_add(kHotArgsLocks);
    const VkDeviceSize want = std::max(target->args_next ? target->args_next : kArgsBlockMin, need);
    std::lock_guard lock(g_bindless_mtx);
    // `committed` is set before args_release_refs takes this lock: a reference added after the release would never be
    // dropped (a command buffer still encoding while it is committed breaks Metal's rules; the copy is then unreferenced,
    // as all were before).
    if (owner->committed || owner->args_ref_n >= CypMTLCommandBuffer::kArgsRefs) return false;
    ArgsSpan s;
    if (!args_ring_reserve_locked(want, s)) return false;
    bool listed = false;
    for (uint32_t i = 0; i < owner->args_ref_n; ++i) listed = listed || owner->args_refs[i] == s.buffer;
    if (!listed) {
        owner->args_refs[owner->args_ref_n++] = s.buffer;
        ++g_args_chunks[g_args_cur].open;
    }
    hot_add(kHotArgsBlocks);
    target->args_host = s.host;
    target->args_bda = s.bda;
    target->args_buf = s.buffer;
    target->args_off = s.off;
    target->args_end = s.off + want;
    target->args_next = std::min(want * 2, kArgsBlockMax);
    return true;
}

// Drops the references `cb` holds on args ring chunks (R3): after its submission number was assigned (so every
// chunk's retire ticket, fixed only once no reference is left, waits for this command buffer), or when it dies
// uncommitted. The unused tail of its own block goes back to the ring when nothing was reserved after it.
void args_release_refs(CypMTLCommandBuffer* cb) CYP_EXCLUDES(g_bindless_mtx) {
    // Read without the lock: at commit (or death) nothing records into `cb` or its sub-encoders any more.
    if (!cb || (cb->args_ref_n == 0 && cb->args_buf == VK_NULL_HANDLE)) return;
    hot_add(kHotArgsLocks);
    std::lock_guard lock(g_bindless_mtx);
    for (uint32_t i = 0; i < cb->args_ref_n; ++i) {
        for (ArgsChunk& c : g_args_chunks) {
            if (c.buf.buffer == cb->args_refs[i] && c.open > 0) {
                --c.open;
                c.max_seq = std::max<uint64_t>(c.max_seq, cb->submit_seq);  // 0 when it dies uncommitted
                break;
            }
        }
        cb->args_refs[i] = VK_NULL_HANDLE;
    }
    cb->args_ref_n = 0;
    if (cb->args_buf != VK_NULL_HANDLE && !g_args_chunks.empty() && g_args_chunks[g_args_cur].buf.buffer == cb->args_buf &&
        g_args_ring_cursor == cb->args_end) {
        g_args_ring_cursor = cb->args_off;
    }
    cb->args_host = nullptr;
    cb->args_bda = 0;
    cb->args_buf = VK_NULL_HANDLE;
    cb->args_off = cb->args_end = cb->args_next = 0;
}

// Copies `size` bytes into the args ring; returns their device address (0 = failed). `target` / `owner`: the recording
// target the data is for and its Metal command buffer (nullptr: a direct allocation, as with legacy_record_paths).
uint64_t alloc_args_ring(CypMTLCommandBuffer* target, CypMTLCommandBuffer* owner, const void* data, size_t size,
                         VkBuffer* out_buf = nullptr, VkDeviceSize* out_off = nullptr) {
    if (!data || size == 0 || !ensure_bindless_infra() || !g_args_ring.mapped) return 0;
    VkDeviceSize aligned = (static_cast<VkDeviceSize>(size) + 63ULL) & ~63ULL;
    if (aligned > kArgsRingBytes) return 0;
    ArgsSpan s;
    if (target && owner && !legacy_record_paths() &&
        (target->args_off + aligned <= target->args_end || args_take_block(target, owner, aligned))) {
        // The target's block: only the thread recording into the target touches it.
        s.buffer = target->args_buf;
        s.host = target->args_host;
        s.bda = target->args_bda;
        s.off = target->args_off;
        target->args_off += aligned;
    } else {
        // Only the reservation needs the lock: a chunk is reused only after its retire ticket completes, long
        // after this copy.
        hot_add(kHotArgsLocks);
        std::lock_guard lock(g_bindless_mtx);
        if (!args_ring_reserve_locked(aligned, s)) return 0;
        // A copy for a command buffer that holds no reference on the chunk: if that command buffer is numbered after
        // the chunk's ticket target, the chunk can be reused before it runs. Counted for the self-check line.
        ++g_args_chunks[g_args_cur].unreferenced;
        const uint64_t n = g_args_unref_copies.fetch_add(1, std::memory_order_relaxed) + 1;
        if (owner && !legacy_record_paths() && (n <= 4 || (n & (n - 1)) == 0)) {
            CYP_LOGW(kTag, "Args ring: copy of %zu bytes WITHOUT a chunk reference for a command buffer still being "
                     "recorded (x%llu; committed=%d, references %u of %u)", size, static_cast<unsigned long long>(n),
                     owner->committed ? 1 : 0, owner->args_ref_n, CypMTLCommandBuffer::kArgsRefs);
        }
    }
    std::memcpy(s.host + s.off, data, size);
    if (out_buf) *out_buf = s.buffer;
    if (out_off) *out_off = s.off;
    return s.bda + s.off;
}

// StageArgs tables are read by shaders WITHOUT the null-pointer guard (air_lower_memory.cpp emit_stage_args_load),
// so the push-constant address must never be 0: fall back to the zero-filled null buffer (all bindings
// read as nil / slot 0, the same result the guard produced before).
uint64_t alloc_stage_args(CypMTLCommandBuffer* target, CypMTLCommandBuffer* owner, const StageArgs* args) {
    hot_add(kHotStageArgsUploads);
    uint64_t bda = alloc_args_ring(target, owner, args, sizeof(StageArgs));
    if (bda) return bda;
    static std::atomic<bool> warned{false};
    if (!warned.exchange(true)) {
        CYP_LOGE(kTag, "StageArgs ring allocation failed; binding the null buffer (0x%llx) instead",
                 static_cast<unsigned long long>(g_null_bda));
    }
    return g_null_bda;
}
