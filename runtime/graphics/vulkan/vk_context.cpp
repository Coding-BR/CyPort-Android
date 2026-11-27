#include "vk_context.hpp"

#ifdef __ANDROID__
#include <android/native_window.h>
#include <unistd.h>

#include "vk_driver_loader.hpp"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <string>
#include <unordered_set>

#include "../../core/logger.hpp"

namespace cyport::gfx::vk {
namespace {
constexpr const char* kTag = "CYP_VK";
}

VkContext::~VkContext() {
    shutdown();
}

bool VkContext::create_instance(const std::vector<const char*>& inst_exts, const VkDriverConfig* driver) {
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "CyPort-Android";
    app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = static_cast<uint32_t>(inst_exts.size());
    ici.ppEnabledExtensionNames = inst_exts.empty() ? nullptr : inst_exts.data();

    auto try_create = [&](const char* label) -> bool {
        app.apiVersion = VK_API_VERSION_1_3;
        VkResult r = vkCreateInstance(&ici, nullptr, &instance_);
        if (r != VK_SUCCESS) {
            CYP_LOGW(kTag, "vkCreateInstance(api 1.3) on %s driver failed: %d, retrying api 1.1", label, r);
            app.apiVersion = VK_API_VERSION_1_1;
            r = vkCreateInstance(&ici, nullptr, &instance_);
        }
        if (r != VK_SUCCESS) {
            CYP_LOGE(kTag, "vkCreateInstance on %s driver failed: %d", label, r);
            instance_ = VK_NULL_HANDLE;
            return false;
        }
        return true;
    };

#ifdef __ANDROID__
    if (driver && !driver->driver_lib.empty()) {
        const std::string label = "custom:" + driver->driver_lib;
        void* loader = open_custom_vulkan_loader(*driver);
        if (!loader) {
            CYP_LOGE(kTag, "Custom driver %s/%s not loaded, falling back to the system driver",
                     driver->driver_dir.c_str(), driver->driver_lib.c_str());
        } else if (!load_vulkan_global_functions(loader, label.c_str())) {
            CYP_LOGE(kTag, "Custom loader copy has no usable entry points, falling back to the system driver");
        } else if (try_create(label.c_str())) {
            const std::string status = custom_driver_status();
            CYP_LOGI(kTag, "Custom driver hook status: %s", status.c_str());
            if (custom_driver_hal_loaded()) {
                driver_label_ = label;
                load_vulkan_instance_functions(instance_);
                return true;
            }
            // The loader copy found a HAL, but not through our hook: that is the system driver.
            CYP_LOGE(kTag, "Instance was created but the custom HAL was not loaded by the hook; "
                           "dropping it and using the system driver");
            vkDestroyInstance(instance_, nullptr);
            instance_ = VK_NULL_HANDLE;
        } else {
            CYP_LOGE(kTag, "Custom driver rejected vkCreateInstance (hook status: %s), falling back "
                           "to the system driver", custom_driver_status().c_str());
        }
    }
#else
    (void)driver;
#endif

    void* sys = open_system_vulkan_loader();
    if (!load_vulkan_global_functions(sys, "system")) return false;
    if (!try_create("system")) return false;
    driver_label_ = "system";
    load_vulkan_instance_functions(instance_);
    return true;
}

bool VkContext::init(ANativeWindow* window, uint32_t width, uint32_t height, const VkDriverConfig* driver) {
    if (device_ != VK_NULL_HANDLE) return true;

    std::vector<const char*> inst_exts;
    if (window) {
#ifdef __ANDROID__
        inst_exts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
        inst_exts.push_back(VK_KHR_ANDROID_SURFACE_EXTENSION_NAME);
#endif
    } else {
        has_headless_ = true;
    }

    if (!create_instance(inst_exts, driver)) return false;

    uint32_t gpu_count = 0;
    vkEnumeratePhysicalDevices(instance_, &gpu_count, nullptr);
    if (gpu_count == 0) {
        CYP_LOGE(kTag, "No Vulkan physical devices");
        return false;
    }
    std::vector<VkPhysicalDevice> gpus(gpu_count);
    vkEnumeratePhysicalDevices(instance_, &gpu_count, gpus.data());
    physical_device_ = gpus[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device_, &props);
    vkGetPhysicalDeviceMemoryProperties(physical_device_, &mem_props_);
    max_sampler_aniso_ = props.limits.maxSamplerAnisotropy;
    buffer_image_granularity_ = std::max<VkDeviceSize>(1, props.limits.bufferImageGranularity);
    CYP_LOGI(kTag, "Selected GPU: %s (api %u.%u.%u)",
             props.deviceName,
             VK_VERSION_MAJOR(props.apiVersion),
             VK_VERSION_MINOR(props.apiVersion),
             VK_VERSION_PATCH(props.apiVersion));
    {
        // Which memory a CPU-visible buffer gets (find_memory_type takes the first type that has the flags). Turnip
        // lists a write-combined type first and a cached, IO-coherent one second, the latter only when the kernel
        // supports it.
        std::string types;
        char tb[32];
        for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
            std::snprintf(tb, sizeof(tb), "%s%u=0x%x", i ? ", " : "", i, mem_props_.memoryTypes[i].propertyFlags);
            types += tb;
        }
        const VkMemoryPropertyFlags coh = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        CYP_LOGI(kTag, "Memory types (1 device-local, 2 host-visible, 4 host-coherent, 8 host-cached): %s | mapped "
                 "buffers use type %d, CPU-cached ones type %d (-1 = the driver has none, they stay uncached)",
                 types.c_str(), static_cast<int>(find_memory_type(~0u, coh)),
                 static_cast<int>(find_memory_type(~0u, coh | VK_MEMORY_PROPERTY_HOST_CACHED_BIT)));
    }
    if (props.apiVersion >= VK_API_VERSION_1_2 && vkGetPhysicalDeviceProperties2) {
        VkPhysicalDeviceDriverProperties drv{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES};
        VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        p2.pNext = &drv;
        vkGetPhysicalDeviceProperties2(physical_device_, &p2);
        driver_is_turnip_ = drv.driverID == VK_DRIVER_ID_MESA_TURNIP;
        CYP_LOGI(kTag, "Driver [%s]: id=%d name='%s' info='%s' driverVersion=0x%08x conformance=%u.%u.%u.%u",
                 driver_label_.c_str(), static_cast<int>(drv.driverID), drv.driverName, drv.driverInfo,
                 props.driverVersion, drv.conformanceVersion.major, drv.conformanceVersion.minor,
                 drv.conformanceVersion.subminor, drv.conformanceVersion.patch);
    } else {
        CYP_LOGI(kTag, "Driver [%s]: driverVersion=0x%08x", driver_label_.c_str(), props.driverVersion);
    }

#ifdef __ANDROID__
    if (window) {
        VkAndroidSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
        sci.window = window;
        if (vkCreateAndroidSurfaceKHR(instance_, &sci, nullptr, &surface_) != VK_SUCCESS) {
            CYP_LOGE(kTag, "vkCreateAndroidSurfaceKHR failed");
            return false;
        }
    }
#endif

    uint32_t qf_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    vkGetPhysicalDeviceQueueFamilyProperties(physical_device_, &qf_count, qfs.data());
    graphics_qf_ = UINT32_MAX;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (!(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) continue;
        if (surface_ != VK_NULL_HANDLE) {
            VkBool32 present = VK_FALSE;
            vkGetPhysicalDeviceSurfaceSupportKHR(physical_device_, i, surface_, &present);
            if (!present) continue;
        }
        graphics_qf_ = i;
        break;
    }
    if (graphics_qf_ == UINT32_MAX) {
        CYP_LOGE(kTag, "No suitable graphics queue family");
        return false;
    }

    uint32_t ext_count = 0;
    vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> avail_exts(ext_count);
    vkEnumerateDeviceExtensionProperties(physical_device_, nullptr, &ext_count, avail_exts.data());
    std::unordered_set<std::string> avail_set;
    for (const auto& e : avail_exts) avail_set.insert(e.extensionName);
    {
        // The driver's whole extension list, sorted, in lines of ~900 chars: what could be used directly (pipeline
        // libraries, shading rate, descriptor buffers, QCOM extensions...) is read from here, not guessed.
        std::vector<std::string> names;
        names.reserve(avail_exts.size());
        for (const auto& e : avail_exts) names.emplace_back(e.extensionName);
        std::sort(names.begin(), names.end());
        std::string line;
        uint32_t part = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            line += line.empty() ? "" : " ";
            line += names[i];
            if (line.size() > 900 || i + 1 == names.size()) {
                CYP_LOGI(kTag, "Device extensions (%zu) [%u]: %s", names.size(), ++part, line.c_str());
                line.clear();
            }
        }
    }

    std::vector<const char*> dev_exts;
    if (surface_ != VK_NULL_HANDLE && avail_set.count(VK_KHR_SWAPCHAIN_EXTENSION_NAME)) {
        dev_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
        // When each present reached the screen (Android's own swapchain offers it for every driver): the
        // "Display timing" log line and the swapchain's refresh cycle (0.1.182).
        if (avail_set.count(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME)) {
            dev_exts.push_back(VK_GOOGLE_DISPLAY_TIMING_EXTENSION_NAME);
            has_display_timing_ = true;
        }
    }
    if (avail_set.count(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME)) {
        dev_exts.push_back(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME);
        has_depth_clip_control_ = true;
    }
    if (avail_set.count(VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME)) {
        dev_exts.push_back(VK_EXT_SCALAR_BLOCK_LAYOUT_EXTENSION_NAME);
    }

    VkPhysicalDeviceVulkan12Features vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan13Features vk13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    vk12.pNext = &vk13;
    // VK_EXT_device_fault: GPU fault address / vendor report after DEVICE_LOST.
    const bool fault_ext = avail_set.count(VK_EXT_DEVICE_FAULT_EXTENSION_NAME) != 0;
    VkPhysicalDeviceFaultFeaturesEXT fault_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    const bool eds3_ext = avail_set.count(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) != 0;
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    // VK_KHR_pipeline_executable_properties: the driver's own compile statistics per shader (registers,
    // waves, spills, preamble size), logged next to the GPU profile (docs/performance.md).
    const bool exec_ext = avail_set.count(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME) != 0;
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR exec_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    void** query_tail = &vk13.pNext;
    if (exec_ext) {
        *query_tail = &exec_feat;
        query_tail = &exec_feat.pNext;
    }
    if (fault_ext) {
        *query_tail = &fault_feat;
        query_tail = &fault_feat.pNext;
    }
    if (eds3_ext) {
        *query_tail = &eds3_feat;
        query_tail = &eds3_feat.pNext;
    }
    // Ray tracing (docs/raytracing.md): ray queries over acceleration structures. VK_KHR_deferred_host_operations
    // is a dependency of VK_KHR_acceleration_structure and has to be enabled with it.
    const bool rt_ext = avail_set.count(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME) != 0 &&
                        avail_set.count(VK_KHR_RAY_QUERY_EXTENSION_NAME) != 0 &&
                        avail_set.count(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME) != 0;
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR rq_feat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    if (rt_ext) {
        as_feat.pNext = &rq_feat;
        *query_tail = &as_feat;
        query_tail = &rq_feat.pNext;
    }
    VkPhysicalDeviceFeatures2 feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    feat2.pNext = &vk12;
    vkGetPhysicalDeviceFeatures2(physical_device_, &feat2);

    has_dynamic_rendering_ = (vk13.dynamicRendering == VK_TRUE);
    has_bda_ = (vk12.bufferDeviceAddress == VK_TRUE);

    // Enable supported subset cleanly
    VkPhysicalDeviceFeatures2 enable_feat2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    enable_feat2.features.textureCompressionBC = feat2.features.textureCompressionBC;
    enable_feat2.features.samplerAnisotropy = feat2.features.samplerAnisotropy;
    has_sampler_aniso_ = feat2.features.samplerAnisotropy == VK_TRUE;
    CYP_LOGI(kTag, "Sampler: anisotropy=%u (max %.0f) mirrorClampToEdge=%u", feat2.features.samplerAnisotropy,
             max_sampler_aniso_, vk12.samplerMirrorClampToEdge);
    enable_feat2.features.multiDrawIndirect = feat2.features.multiDrawIndirect;
    enable_feat2.features.independentBlend = feat2.features.independentBlend;
    enable_feat2.features.fillModeNonSolid = feat2.features.fillModeNonSolid;
    enable_feat2.features.shaderInt16 = feat2.features.shaderInt16;
    enable_feat2.features.shaderInt64 = feat2.features.shaderInt64;
    enable_feat2.features.shaderStorageImageWriteWithoutFormat = feat2.features.shaderStorageImageWriteWithoutFormat;
    enable_feat2.features.shaderStorageImageReadWithoutFormat = feat2.features.shaderStorageImageReadWithoutFormat;
    // Frame generation (LSFG, graphics/framegen): its shaders are SPIR-V 1.6 with the Vulkan memory model and write
    // storage images of the extended formats; the engine's capability check assumes that what the device offers
    // here is enabled. None of the three changes how other shaders are compiled.
    enable_feat2.features.shaderStorageImageExtendedFormats = feat2.features.shaderStorageImageExtendedFormats;
    CYP_LOGI(kTag, "Frame generation features: vulkanMemoryModel=%u (deviceScope=%u) storageImageExtendedFormats=%u",
             vk12.vulkanMemoryModel, vk12.vulkanMemoryModelDeviceScope,
             feat2.features.shaderStorageImageExtendedFormats);
    enable_feat2.features.imageCubeArray = feat2.features.imageCubeArray;
    enable_feat2.features.shaderImageGatherExtended = feat2.features.shaderImageGatherExtended;
    enable_feat2.features.fragmentStoresAndAtomics = feat2.features.fragmentStoresAndAtomics;
    enable_feat2.features.vertexPipelineStoresAndAtomics = feat2.features.vertexPipelineStoresAndAtomics;
    enable_feat2.features.depthBiasClamp = feat2.features.depthBiasClamp;  // MTL setDepthBias:slopeScale:clamp:
    enable_feat2.features.depthClamp = feat2.features.depthClamp;          // MTL setDepthClipMode:Clamp
    has_depth_bias_clamp_ = feat2.features.depthBiasClamp == VK_TRUE;
    enable_feat2.features.dualSrcBlend = feat2.features.dualSrcBlend;  // MTLBlendFactorSource1*, [[color(0), index(1)]]
    has_dual_src_blend_ = feat2.features.dualSrcBlend == VK_TRUE;
    CYP_LOGI(kTag, "Blend: dualSrcBlend=%u", feat2.features.dualSrcBlend);
    CYP_LOGI(kTag, "Depth: depthBiasClamp=%u depthClamp=%u", feat2.features.depthBiasClamp, feat2.features.depthClamp);
    // [[clip_distance]] vertex outputs (12592 vertex shaders in the main cache) -> BuiltIn ClipDistance.
    enable_feat2.features.shaderClipDistance = feat2.features.shaderClipDistance;
    CYP_LOGI(kTag, "Clip: shaderClipDistance=%u maxClipDistances=%u; varyings: maxVertexOutputComponents=%u "
             "maxFragmentInputComponents=%u (translator uses Locations <= 30)", feat2.features.shaderClipDistance,
             props.limits.maxClipDistances, props.limits.maxVertexOutputComponents,
             props.limits.maxFragmentInputComponents);
    if (!feat2.features.shaderClipDistance) {
        CYP_LOGW(kTag, "shaderClipDistance unsupported: pipelines with clip-distance vertex shaders will fail");
    }
    CYP_LOGI(kTag, "Features: BC=%u ETC2=%u ASTC=%u cubeArray=%u gatherExt=%u storageWriteNoFmt=%u storageReadNoFmt=%u "
             "fragStores=%u int64=%u int16=%u float16=%u",
             feat2.features.textureCompressionBC, feat2.features.textureCompressionETC2,
             feat2.features.textureCompressionASTC_LDR, feat2.features.imageCubeArray,
             feat2.features.shaderImageGatherExtended, feat2.features.shaderStorageImageWriteWithoutFormat,
             feat2.features.shaderStorageImageReadWithoutFormat, feat2.features.fragmentStoresAndAtomics,
             feat2.features.shaderInt64, feat2.features.shaderInt16, vk12.shaderFloat16);
    VkPhysicalDeviceVulkan12Features en12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    en12.bufferDeviceAddress = vk12.bufferDeviceAddress;
    en12.scalarBlockLayout = vk12.scalarBlockLayout;
    en12.samplerMirrorClampToEdge = vk12.samplerMirrorClampToEdge;
    has_mirror_clamp_ = vk12.samplerMirrorClampToEdge == VK_TRUE;
    en12.descriptorIndexing = vk12.descriptorIndexing;
    en12.timelineSemaphore = vk12.timelineSemaphore;
    en12.shaderFloat16 = vk12.shaderFloat16;
    en12.shaderInt8 = vk12.shaderInt8;
    en12.storageBuffer8BitAccess = vk12.storageBuffer8BitAccess;
    en12.uniformAndStorageBuffer8BitAccess = vk12.uniformAndStorageBuffer8BitAccess;
    en12.descriptorBindingSampledImageUpdateAfterBind = vk12.descriptorBindingSampledImageUpdateAfterBind;
    en12.descriptorBindingStorageImageUpdateAfterBind = vk12.descriptorBindingStorageImageUpdateAfterBind;
    en12.descriptorBindingPartiallyBound = vk12.descriptorBindingPartiallyBound;
    en12.runtimeDescriptorArray = vk12.runtimeDescriptorArray;
    en12.shaderSampledImageArrayNonUniformIndexing = vk12.shaderSampledImageArrayNonUniformIndexing;
    en12.shaderStorageImageArrayNonUniformIndexing = vk12.shaderStorageImageArrayNonUniformIndexing;
    en12.vulkanMemoryModel = vk12.vulkanMemoryModel;  // LSFG shaders (see storageImageExtendedFormats above)
    en12.vulkanMemoryModelDeviceScope = vk12.vulkanMemoryModelDeviceScope;

    VkPhysicalDeviceVulkan13Features en13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    en13.dynamicRendering = vk13.dynamicRendering;
    en13.synchronization2 = vk13.synchronization2;
    // Out-of-bounds image reads/writes (e.g. a shader writing a full-size grid into a 1x1 fallback
    // descriptor) become well defined instead of faulting the GPU.
    en13.robustImageAccess = vk13.robustImageAccess;
    // Fragment discard is translated to OpDemoteToHelperInvocation (air_to_spirv.cpp, demote_fn).
    en13.shaderDemoteToHelperInvocation = vk13.shaderDemoteToHelperInvocation;
    CYP_LOGI(kTag, "shaderDemoteToHelperInvocation=%u", vk13.shaderDemoteToHelperInvocation);
    if (!vk13.shaderDemoteToHelperInvocation) {
        CYP_LOGW(kTag, "shaderDemoteToHelperInvocation unsupported: fragment shaders with discard will fail to build");
    }
    CYP_LOGI(kTag, "robustImageAccess=%u", vk13.robustImageAccess);
    en12.pNext = &en13;
    VkPhysicalDeviceFaultFeaturesEXT en_fault{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FAULT_FEATURES_EXT};
    void** enable_tail = &en13.pNext;
    if (fault_ext && fault_feat.deviceFault) {
        en_fault.deviceFault = VK_TRUE;
        en_fault.deviceFaultVendorBinary = VK_FALSE;
        *enable_tail = &en_fault;
        enable_tail = &en_fault.pNext;
        dev_exts.push_back(VK_EXT_DEVICE_FAULT_EXTENSION_NAME);
        has_device_fault_ = true;
    }
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT en_eds3{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT};
    if (eds3_ext && eds3_feat.extendedDynamicState3DepthClampEnable && feat2.features.depthClamp) {
        en_eds3.extendedDynamicState3DepthClampEnable = VK_TRUE;
        *enable_tail = &en_eds3;
        enable_tail = &en_eds3.pNext;
        dev_exts.push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
        has_dyn_depth_clamp_ = true;
    }
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR en_exec{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR};
    if (exec_ext && exec_feat.pipelineExecutableInfo) {
        en_exec.pipelineExecutableInfo = VK_TRUE;
        *enable_tail = &en_exec;
        enable_tail = &en_exec.pNext;
        dev_exts.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
        has_exec_props_ = true;
    }
    CYP_LOGI(kTag, "VK_EXT_device_fault: available=%u deviceFault=%u | dynDepthClamp=%u | pipelineExecutableInfo=%u",
             fault_ext ? 1u : 0u, fault_ext ? fault_feat.deviceFault : 0u, has_dyn_depth_clamp_ ? 1u : 0u,
             has_exec_props_ ? 1u : 0u);
    VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR};
    VkPhysicalDeviceRayQueryFeaturesKHR en_rq{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
    const bool rt_usable = rt_ext && as_feat.accelerationStructure && rq_feat.rayQuery && vk12.bufferDeviceAddress &&
                           feat2.features.shaderInt64;
    // Turnip offers ray queries on Adreno 8xx, but whether they work depends on the build (tools/qgl_probe/
    // turnip_rt_checks.py on an Adreno 825: v27.0.0-20261123-A8xx hangs for ~10 s in every structure build above
    // 8192 leaves, DD-Turnip v0.9.1 builds them). The driver does not say which kind it is: the caller decides with
    // the self-test (vk_rt_selftest.hpp) and passes on_turnip; without it Turnip stays excluded.
    const bool turnip_excluded = driver_is_turnip_ && !ray_query_on_turnip_;
    if (rt_usable && ray_query_requested_ && turnip_excluded) {
        CYP_LOGW(kTag, "Ray query: requested, but not enabled on Mesa Turnip (no self-test verdict for this build)");
    }
    if (rt_usable && ray_query_requested_ && !turnip_excluded) {
        en_as.accelerationStructure = VK_TRUE;
        en_rq.rayQuery = VK_TRUE;
        en_as.pNext = &en_rq;
        *enable_tail = &en_as;
        enable_tail = &en_rq.pNext;
        dev_exts.push_back(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME);
        dev_exts.push_back(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME);
        dev_exts.push_back(VK_KHR_RAY_QUERY_EXTENSION_NAME);
        has_ray_query_ = true;
    }
    // Logged on every run, requested or not: this line is how a device's ray tracing support is read from a log.
    CYP_LOGI(kTag, "Ray query: extensions=%u (ray_tracing_pipeline=%u position_fetch=%u) accelerationStructure=%u "
             "rayQuery=%u | requested=%u enabled=%u",
             rt_ext ? 1u : 0u, avail_set.count(VK_KHR_RAY_TRACING_PIPELINE_EXTENSION_NAME) ? 1u : 0u,
             avail_set.count("VK_KHR_ray_tracing_position_fetch") ? 1u : 0u,
             rt_ext ? as_feat.accelerationStructure : 0u, rt_ext ? rq_feat.rayQuery : 0u,
             ray_query_requested_ ? 1u : 0u, has_ray_query_ ? 1u : 0u);
    enable_feat2.pNext = &en12;

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = graphics_qf_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &q_prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &enable_feat2;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.empty() ? nullptr : dev_exts.data();

    if (vkCreateDevice(physical_device_, &dci, nullptr, &device_) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkCreateDevice failed");
        return false;
    }
    vkGetDeviceQueue(device_, graphics_qf_, 0, &graphics_queue_);
    if (has_display_timing_) {
        get_refresh_cycle_ = reinterpret_cast<PFN_vkGetRefreshCycleDurationGOOGLE>(
            vkGetDeviceProcAddr(device_, "vkGetRefreshCycleDurationGOOGLE"));
        get_past_timing_ = reinterpret_cast<PFN_vkGetPastPresentationTimingGOOGLE>(
            vkGetDeviceProcAddr(device_, "vkGetPastPresentationTimingGOOGLE"));
        if (!get_refresh_cycle_ || !get_past_timing_) {
            CYP_LOGW(kTag, "VK_GOOGLE_display_timing enabled, but vkGetDeviceProcAddr gave %s / %s: display timing off",
                     get_refresh_cycle_ ? "vkGetRefreshCycleDurationGOOGLE" : "null",
                     get_past_timing_ ? "vkGetPastPresentationTimingGOOGLE" : "null");
            has_display_timing_ = false;
        }
    }
    if (has_ray_query_) {
        if (!load_vulkan_ray_tracing_functions(device_)) {
            CYP_LOGE(kTag, "Ray query: the driver lacks entry points of VK_KHR_acceleration_structure; ray tracing off");
            has_ray_query_ = false;
        } else {
            VkPhysicalDeviceAccelerationStructurePropertiesKHR as_props{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_PROPERTIES_KHR};
            VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
            props2.pNext = &as_props;
            vkGetPhysicalDeviceProperties2(physical_device_, &props2);
            accel_scratch_align_ = std::max(as_props.minAccelerationStructureScratchOffsetAlignment, 1u);
            CYP_LOGI(kTag, "Ray query: maxPrimitiveCount=%llu maxInstanceCount=%llu scratch alignment=%u",
                     static_cast<unsigned long long>(as_props.maxPrimitiveCount),
                     static_cast<unsigned long long>(as_props.maxInstanceCount), accel_scratch_align_);
        }
    }

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = graphics_qf_;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    vkCreateCommandPool(device_, &cpci, nullptr, &command_pool_);

    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    vkCreatePipelineCache(device_, &pcci, nullptr, &pipeline_cache_);

    if (surface_ != VK_NULL_HANDLE) {
        if (!create_swapchain(window, width, height)) {
            return false;
        }
    }
    return true;
}

bool VkContext::create_swapchain(ANativeWindow* /*window*/, uint32_t width, uint32_t height) {
    if (surface_ == VK_NULL_HANDLE || device_ == VK_NULL_HANDLE) return false;
    destroy_swapchain();

    VkSurfaceCapabilitiesKHR caps{};
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &caps);

    uint32_t fmt_cnt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &fmt_cnt, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmt_cnt);
    vkGetPhysicalDeviceSurfaceFormatsKHR(physical_device_, surface_, &fmt_cnt, fmts.data());
    if (fmts.empty()) {
        CYP_LOGE(kTag, "create_swapchain: surface reports no formats (surface lost?)");
        return false;
    }
    VkSurfaceFormatKHR chosen = fmts[0];
    for (const auto& sf : fmts) {
        if (sf.format == VK_FORMAT_B8G8R8A8_UNORM || sf.format == VK_FORMAT_R8G8B8A8_UNORM) {
            chosen = sf;
            break;
        }
    }
    swapchain_format_ = chosen.format;

    VkExtent2D extent = caps.currentExtent;
    if (extent.width == UINT32_MAX) {
        extent.width = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (forced_extent_.width != 0 && forced_extent_.height != 0) {
        // The size the Android surface was just given (recreate_swapchain(w, h)). currentExtent lags behind
        // SurfaceHolder's size change: in log 222855 a swapchain rebuilt right after "surface resized to 1280x720"
        // still came out 2560x1440, and the next resize got the size of the one before.
        if (forced_extent_.width != extent.width || forced_extent_.height != extent.height) {
            CYP_LOGI(kTag, "Swapchain: surface reports %ux%u, using the requested %ux%u", extent.width, extent.height,
                     forced_extent_.width, forced_extent_.height);
        }
        extent.width = std::clamp(forced_extent_.width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(forced_extent_.height, caps.minImageExtent.height, caps.maxImageExtent.height);
        forced_extent_ = {0, 0};
    }
    swapchain_extent_ = extent;

    // Pre-rotation. Android reports currentExtent in the CURRENT (landscape) orientation, while currentTransform is
    // the rotation from the panel's natural (portrait) orientation. With preTransform IDENTITY (up to 0.1.171) the
    // compositor turned every frame: measured with `dumpsys SurfaceFlinger` on the target phone the game layer was
    // "Comp Type CLIENT, Transform ROT_90", i.e. SurfaceFlinger composed the whole screen on the GPU every frame,
    // outside our own GPU time. With preTransform = currentTransform the images are portrait-sized and hold the
    // picture already turned (the present pass draws it so: metal_runtime_present.inl), and the display controller can
    // scan the buffer out as it is.
    VkExtent2D image_extent = extent;
    uint32_t rotation = 0;
    const VkSurfaceTransformFlagBitsKHR cur = caps.currentTransform;
    if (prerotate_ && (caps.supportedTransforms & cur) &&
        (cur == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR || cur == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR ||
         cur == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)) {
        rotation = cur == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ? 1 : cur == VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR ? 2 : 3;
        if (rotation != 2) image_extent = {extent.height, extent.width};
        if (image_extent.width < caps.minImageExtent.width || image_extent.width > caps.maxImageExtent.width ||
            image_extent.height < caps.minImageExtent.height || image_extent.height > caps.maxImageExtent.height) {
            CYP_LOGW(kTag, "Swapchain pre-rotation off: %ux%u outside the surface's image extent range %ux%u..%ux%u",
                     image_extent.width, image_extent.height, caps.minImageExtent.width, caps.minImageExtent.height,
                     caps.maxImageExtent.width, caps.maxImageExtent.height);
            image_extent = extent;
            rotation = 0;
        }
    }
    swapchain_image_extent_ = image_extent;
    swapchain_rotation_ = rotation;
    swapchain_created_for_ = cur;
    rotation_stale_.store(false, std::memory_order_relaxed);

    // extra_swapchain_images_: frame generation presents two or three images per game frame, and each of them is
    // held from its acquire until the display took it.
    uint32_t img_cnt = std::max(caps.minImageCount, 2u) + extra_swapchain_images_;
    if (caps.maxImageCount > 0) img_cnt = std::min(img_cnt, caps.maxImageCount);

    VkSwapchainCreateInfoKHR swci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    swci.surface = surface_;
    swci.minImageCount = img_cnt;
    swci.imageFormat = chosen.format;
    swci.imageColorSpace = chosen.colorSpace;
    swci.imageExtent = image_extent;
    swci.imageArrayLayers = 1;
    swci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    // TRANSFER_SRC lets the present-brightness diagnostic (metal_runtime flash_probe) read a few pixels back.
    swapchain_readable_ = (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) != 0;
    if (swapchain_readable_) swci.imageUsage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    swci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    // Without pre-rotation: IDENTITY lets the compositor do the rotation; present then returns VK_SUBOPTIMAL_KHR on
    // Android 10+, which acquire/present treat as success.
    swci.preTransform = rotation != 0 ? cur
                        : (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR)
                            ? VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR
                            : caps.currentTransform;
    swapchain_pre_transform_ = swci.preTransform;
    // A CAMetalLayer is opaque by default: the game's alpha (its swap passes clear to (0,0,0,0)) must never let the
    // compositor show what is behind the surface. OPAQUE says so explicitly; INHERIT left it to the SurfaceView's
    // format.
    swci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                              ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                              : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    swci.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    swci.clipped = VK_TRUE;

    if (vkCreateSwapchainKHR(device_, &swci, nullptr, &swapchain_) != VK_SUCCESS) {
        CYP_LOGE(kTag, "vkCreateSwapchainKHR failed");
        return false;
    }
    CYP_LOGI(kTag, "Swapchain: %ux%u VkFormat %d, %u images requested, compositeAlpha %s (supported 0x%x), "
             "readable %d", extent.width, extent.height, static_cast<int>(chosen.format), img_cnt,
             swci.compositeAlpha == VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR ? "OPAQUE" : "INHERIT",
             static_cast<unsigned>(caps.supportedCompositeAlpha), swapchain_readable_ ? 1 : 0);

    uint32_t sc_cnt = 0;
    vkGetSwapchainImagesKHR(device_, swapchain_, &sc_cnt, nullptr);
    swapchain_images_.resize(sc_cnt);
    vkGetSwapchainImagesKHR(device_, swapchain_, &sc_cnt, swapchain_images_.data());
    swapchain_views_.resize(sc_cnt);
    for (uint32_t i = 0; i < sc_cnt; ++i) {
        VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        ivci.image = swapchain_images_[i];
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = swapchain_format_;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCreateImageView(device_, &ivci, nullptr, &swapchain_views_[i]);
    }
    CYP_LOGI(kTag, "Swapchain created: %ux%u, fmt=%d, images=%u, currentTransform=0x%x preTransform=0x%x, "
             "pre-rotation %s (images %ux%u)", extent.width, extent.height, static_cast<int>(swapchain_format_), sc_cnt,
             static_cast<unsigned>(caps.currentTransform), static_cast<unsigned>(swci.preTransform),
             rotation == 0 ? (prerotate_ ? "not needed" : "off (marker)")
                           : rotation == 1 ? "90" : rotation == 2 ? "180" : "270",
             image_extent.width, image_extent.height);
    return true;
}

void VkContext::destroy_swapchain() {
    if (device_ == VK_NULL_HANDLE) return;
    for (auto iv : swapchain_views_) {
        if (iv != VK_NULL_HANDLE) vkDestroyImageView(device_, iv, nullptr);
    }
    swapchain_views_.clear();
    swapchain_images_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(device_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
    // Timings of the old swapchain's presents are gone with it: the next interval starts afresh.
    dt_last_id_ = 0;
    dt_last_actual_ns_ = 0;
}

void VkContext::shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        {
            std::lock_guard lock(queue_mtx_);
            vkDeviceWaitIdle(device_);
        }
        destroy_swapchain();
        if (pipeline_cache_ != VK_NULL_HANDLE) {
            vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
            pipeline_cache_ = VK_NULL_HANDLE;
        }
        if (command_pool_ != VK_NULL_HANDLE) {
            vkDestroyCommandPool(device_, command_pool_, nullptr);
            command_pool_ = VK_NULL_HANDLE;
        }
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

bool VkContext::acquire_next_image(uint32_t& out_image_idx, VkSemaphore signal_sem, VkResult* out_result,
                                   uint64_t timeout_ns) {
    if (swapchain_ == VK_NULL_HANDLE) {
        if (out_result) *out_result = VK_ERROR_OUT_OF_DATE_KHR;
        return false;
    }
    // SUBOPTIMAL still returns a usable image (and signals the semaphore). With a finite timeout VK_TIMEOUT /
    // VK_NOT_READY mean "no image yet": nothing was acquired and the semaphore is untouched.
    const VkResult r = vkAcquireNextImageKHR(device_, swapchain_, timeout_ns, signal_sem, VK_NULL_HANDLE, &out_image_idx);
    if (out_result) *out_result = r;
    if (r == VK_SUBOPTIMAL_KHR && prerotate_) {
        // With pre-rotation the swapchain matches the display, so SUBOPTIMAL means the orientation changed (phone
        // turned over: ROTATE_90 <-> ROTATE_270). The picture is still right (the compositor turns the rest) but
        // composed on the GPU again: ask for a rebuild. Surface capabilities are read at most twice a second.
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch()).count();
        if (now - last_transform_check_ns_.load(std::memory_order_relaxed) > 500'000'000LL) {
            last_transform_check_ns_.store(now, std::memory_order_relaxed);
            VkSurfaceCapabilitiesKHR caps{};
            if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(physical_device_, surface_, &caps) == VK_SUCCESS &&
                caps.currentTransform != swapchain_pre_transform_ &&
                // A swapchain built while the display already had this orientation (pre-rotation not possible for
                // it): rebuilding would give the same swapchain again.
                caps.currentTransform != swapchain_created_for_ &&
                !rotation_stale_.exchange(true, std::memory_order_acq_rel)) {
                CYP_LOGI(kTag, "Display orientation changed (currentTransform 0x%x, swapchain preTransform 0x%x): "
                         "swapchain rebuild requested", static_cast<unsigned>(caps.currentTransform),
                         static_cast<unsigned>(swapchain_pre_transform_));
            }
        }
    }
    return r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR;
}

bool VkContext::recreate_swapchain(uint32_t width, uint32_t height) {
    if (surface_ == VK_NULL_HANDLE) return false;
    forced_extent_ = {width, height};  // (0, 0): the size the surface reports
    return create_swapchain(nullptr, swapchain_extent_.width ? swapchain_extent_.width : 1920,
                            swapchain_extent_.height ? swapchain_extent_.height : 1080);
}

bool VkContext::replace_surface(ANativeWindow* window) {
#ifdef __ANDROID__
    if (!window || instance_ == VK_NULL_HANDLE || device_ == VK_NULL_HANDLE) return false;
    destroy_swapchain();
    if (surface_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    VkAndroidSurfaceCreateInfoKHR sci{VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR};
    sci.window = window;
    if (vkCreateAndroidSurfaceKHR(instance_, &sci, nullptr, &surface_) != VK_SUCCESS) {
        CYP_LOGE(kTag, "replace_surface: vkCreateAndroidSurfaceKHR failed");
        surface_ = VK_NULL_HANDLE;
        return false;
    }
    VkBool32 supported = VK_FALSE;
    vkGetPhysicalDeviceSurfaceSupportKHR(physical_device_, graphics_qf_, surface_, &supported);
    if (!supported) CYP_LOGW(kTag, "replace_surface: queue family %u reports no present support", graphics_qf_);
    return create_swapchain(window, swapchain_extent_.width ? swapchain_extent_.width : 1920,
                            swapchain_extent_.height ? swapchain_extent_.height : 1080);
#else
    (void)window;
    return false;
#endif
}

bool VkContext::present(uint32_t image_idx, VkSemaphore wait_sem, VkResult* out_result) {
    if (swapchain_ == VK_NULL_HANDLE) {
        if (out_result) *out_result = VK_ERROR_OUT_OF_DATE_KHR;
        return false;
    }
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    if (wait_sem != VK_NULL_HANDLE) {
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &wait_sem;
    }
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &image_idx;
    // Every present carries an id (no desired time: the pacer decides when to call), so its time on screen can be
    // read back afterwards.
    VkPresentTimeGOOGLE ptime{0, 0};
    VkPresentTimesInfoGOOGLE ptimes{VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE};
    const int64_t call_ns = steady_ns();
    if (has_display_timing_) {
        ptime.presentID = ++dt_present_id_;
        if (ptime.presentID == 0) ptime.presentID = ++dt_present_id_;  // 0 after a wrap-around: not a valid id here
        ptimes.swapchainCount = 1;
        ptimes.pTimes = &ptime;
        pi.pNext = &ptimes;
        dt_calls_[ptime.presentID % kDtCalls] = {ptime.presentID, call_ns};
    }
    const VkResult r = vkQueuePresentKHR(graphics_queue_, &pi);  // caller holds queue_mtx_
    if (out_result) *out_result = r;
    if (has_display_timing_ && (ptime.presentID % 8) == 0) collect_display_timing_locked(call_ns);
    return r == VK_SUCCESS || r == VK_SUBOPTIMAL_KHR;
}

int64_t VkContext::steady_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1'000'000'000LL + ts.tv_nsec;
}

void VkContext::note_alloc_call(AllocKind kind, uint64_t bytes, uint32_t mem_type, int64_t t0, int64_t t1,
                                bool is_free) {
    const uint64_t d = t1 > t0 ? static_cast<uint64_t>(t1 - t0) : 0;
    const int k = kind < kAllocKinds ? kind : kAllocBlock;
    alloc_busy_ns_.fetch_add(d, std::memory_order_relaxed);
    std::lock_guard lk(alloc_stats_mtx_);
    AllocWindow& w = alloc_win_;
    if (is_free) {
        ++w.free_n[k];
        w.free_ns[k] += d;
        w.free_max_ns = std::max(w.free_max_ns, d);
    } else {
        ++w.n[k];
        w.ns[k] += d;
        w.bytes[k] += bytes;
        w.max_ns = std::max(w.max_ns, d);
        static constexpr uint64_t kTimeEdges[kAllocTimeBuckets - 1] = {100'000, 500'000, 2'000'000, 8'000'000,
                                                                       32'000'000};
        int tb = 0;
        while (tb < kAllocTimeBuckets - 1 && d >= kTimeEdges[tb]) ++tb;
        ++w.time_hist[tb];
        static constexpr uint64_t kSizeEdges[kAllocSizeBuckets - 1] = {64ULL << 10, 1ULL << 20, 4ULL << 20,
                                                                       16ULL << 20, 64ULL << 20};
        int sb = 0;
        while (sb < kAllocSizeBuckets - 1 && bytes >= kSizeEdges[sb]) ++sb;
        ++w.size_hist[sb];
        w.size_ns[sb] += d;
    }
    if (d < 2'000'000) return;
    AllocSlow s;
    s.end_ns = t1;
    s.us = static_cast<uint32_t>(std::min<uint64_t>(d / 1000, UINT32_MAX));
    s.bytes = bytes;
    s.kind = static_cast<uint8_t>(k);
    s.mem_type = static_cast<uint8_t>(std::min<uint32_t>(mem_type, 255));
    s.is_free = is_free;
#ifdef __ANDROID__
    s.tid = static_cast<int>(gettid());
#endif
    if (w.slow.size() < kAllocSlowKept) {
        w.slow.push_back(s);
        return;
    }
    // Keep the longest: replace the shortest kept one.
    size_t lo = 0;
    for (size_t i = 1; i < w.slow.size(); ++i) {
        if (w.slow[i].us < w.slow[lo].us) lo = i;
    }
    if (w.slow[lo].us < s.us) w.slow[lo] = s;
}

VkContext::AllocWindow VkContext::take_alloc_window() {
    std::lock_guard lk(alloc_stats_mtx_);
    AllocWindow w = std::move(alloc_win_);
    alloc_win_ = AllocWindow{};
    return w;
}

VkResult VkContext::alloc_memory(const VkMemoryAllocateInfo& mai, VkDeviceMemory& out, AllocKind kind) {
    const int64_t t0 = steady_ns();
    const VkResult r = vkAllocateMemory(device_, &mai, nullptr, &out);
    note_alloc_call(kind, mai.allocationSize, mai.memoryTypeIndex, t0, steady_ns(), false);
    return r;
}

void VkContext::free_memory(VkDeviceMemory mem, VkDeviceSize bytes, AllocKind kind) {
    const int64_t t0 = steady_ns();
    vkFreeMemory(device_, mem, nullptr);
    note_alloc_call(kind, bytes, 255, t0, steady_ns(), true);
}

// Reads back when the last presents reached the screen (VK_GOOGLE_display_timing; on Android the times are
// CLOCK_MONOTONIC, the clock of steady_ns) and logs a summary every 10 s: the interval between consecutive frames on
// screen in refreshes of the swapchain's own refresh cycle, how long a present took from its call to the screen,
// and how many frames were shown later than the compositor could have shown them. Caller holds queue_mtx_.
void VkContext::collect_display_timing_locked(int64_t now) {
    if (swapchain_ == VK_NULL_HANDLE) return;
    if (dt_win_start_ns_ == 0 || now - dt_refresh_checked_ns_ > 2'000'000'000LL) {
        dt_refresh_checked_ns_ = now;
        VkRefreshCycleDurationGOOGLE rc{};
        if (get_refresh_cycle_(device_, swapchain_, &rc) == VK_SUCCESS && rc.refreshDuration > 0) {
            const int64_t prev = refresh_cycle_ns_.exchange(static_cast<int64_t>(rc.refreshDuration),
                                                            std::memory_order_relaxed);
            const int64_t d = static_cast<int64_t>(rc.refreshDuration) - prev;
            if (prev == 0 || d > 100'000 || d < -100'000) {
                CYP_LOGI(kTag, "Display timing: swapchain refresh cycle %.3f -> %.3f ms (%.1f Hz)",
                         static_cast<double>(prev) / 1e6, static_cast<double>(rc.refreshDuration) / 1e6,
                         1e9 / static_cast<double>(rc.refreshDuration));
            }
        }
    }
    VkPastPresentationTimingGOOGLE t[kDtCalls];
    uint32_t n = kDtCalls;
    const VkResult r = get_past_timing_(device_, swapchain_, &n, t);
    if (r != VK_SUCCESS && r != VK_INCOMPLETE) return;
    const int64_t cycle = refresh_cycle_ns_.load(std::memory_order_relaxed);
    if (dt_win_start_ns_ == 0) dt_win_start_ns_ = now;
    for (uint32_t i = 0; i < n; ++i) {
        const VkPastPresentationTimingGOOGLE& p = t[i];
        if (p.actualPresentTime == 0) continue;
        const int64_t actual = static_cast<int64_t>(p.actualPresentTime);
        ++dt_frames_;
        const DtCall& c = dt_calls_[p.presentID % kDtCalls];
        if (c.id == p.presentID && actual > c.call_ns) {
            const double ms = static_cast<double>(actual - c.call_ns) / 1e6;
            dt_lat_sum_ms_ += ms;
            dt_lat_max_ms_ = std::max(dt_lat_max_ms_, ms);
            ++dt_lat_n_;
        }
        // Later than possible: the frame was ready for an earlier refresh than the one it was shown at.
        if (cycle > 0 && p.earliestPresentTime > 0 &&
            actual - static_cast<int64_t>(p.earliestPresentTime) > cycle / 2) {
            ++dt_late_;
        }
        if (dt_last_id_ != 0 && p.presentID == dt_last_id_ + 1 && actual > dt_last_actual_ns_) {
            const int64_t iv = actual - dt_last_actual_ns_;
            const double ms = static_cast<double>(iv) / 1e6;
            dt_iv_sum_ms_ += ms;
            dt_iv_min_ms_ = dt_iv_n_ ? std::min(dt_iv_min_ms_, ms) : ms;
            dt_iv_max_ms_ = std::max(dt_iv_max_ms_, ms);
            ++dt_iv_n_;
            if (cycle > 0) {
                const int64_t k = (iv + cycle / 2) / cycle;
                ++dt_refreshes_[k <= 0 ? 0 : k >= 4 ? 4 : k];
            }
        }
        dt_last_id_ = p.presentID;
        dt_last_actual_ns_ = actual;
    }
    if (now - dt_win_start_ns_ < 10'000'000'000LL) return;
    CYP_LOGI(kTag, "Display timing %.1fs: %llu frames on screen, refresh cycle %.2f ms | between frames on screen avg "
             "%.1f min %.1f max %.1f ms; refreshes 1: %llu, 2: %llu, 3: %llu, 4+: %llu (0: %llu) | present call to screen "
             "avg %.1f max %.1f ms | shown a refresh or more after it could have been %llu",
             static_cast<double>(now - dt_win_start_ns_) / 1e9, static_cast<unsigned long long>(dt_frames_),
             static_cast<double>(cycle) / 1e6, dt_iv_n_ ? dt_iv_sum_ms_ / static_cast<double>(dt_iv_n_) : 0.0,
             dt_iv_min_ms_, dt_iv_max_ms_, static_cast<unsigned long long>(dt_refreshes_[1]),
             static_cast<unsigned long long>(dt_refreshes_[2]), static_cast<unsigned long long>(dt_refreshes_[3]),
             static_cast<unsigned long long>(dt_refreshes_[4]), static_cast<unsigned long long>(dt_refreshes_[0]),
             dt_lat_n_ ? dt_lat_sum_ms_ / static_cast<double>(dt_lat_n_) : 0.0, dt_lat_max_ms_,
             static_cast<unsigned long long>(dt_late_));
    dt_win_start_ns_ = now;
    dt_frames_ = dt_late_ = dt_iv_n_ = dt_lat_n_ = 0;
    for (auto& k : dt_refreshes_) k = 0;
    dt_iv_sum_ms_ = dt_iv_min_ms_ = dt_iv_max_ms_ = dt_lat_sum_ms_ = dt_lat_max_ms_ = 0.0;
}

bool VkContext::load_pipeline_cache(const std::string& path) {
    if (device_ == VK_NULL_HANDLE || path.empty()) return false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
        CYP_LOGI("CYP_VK", "Pipeline cache: no file at %s (cold start)", path.c_str());
        return false;
    }
    std::vector<uint8_t> data;
    std::fseek(f, 0, SEEK_END);
    long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz > 32 && sz < (512L << 20)) {
        data.resize(static_cast<size_t>(sz));
        if (std::fread(data.data(), 1, data.size(), f) != data.size()) data.clear();
    }
    std::fclose(f);
    // Header: u32 length, u32 version, u32 vendorID, u32 deviceID, u8[16] pipelineCacheUUID.
    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(physical_device_, &props);
    if (data.size() < 32) {
        CYP_LOGW("CYP_VK", "Pipeline cache %s ignored (truncated: %zu bytes)", path.c_str(), data.size());
        return false;
    }
    const bool vendor_ok = std::memcmp(data.data() + 8, &props.vendorID, 4) == 0;
    const bool device_ok = std::memcmp(data.data() + 12, &props.deviceID, 4) == 0;
    const bool uuid_ok = std::memcmp(data.data() + 16, props.pipelineCacheUUID, VK_UUID_SIZE) == 0;
    if (!vendor_ok || !device_ok || !uuid_ok) {
        auto hex = [](const uint8_t* b) {
            char s[2 * VK_UUID_SIZE + 1] = {};
            for (uint32_t i = 0; i < VK_UUID_SIZE; ++i) std::snprintf(s + 2 * i, 3, "%02x", static_cast<unsigned>(b[i]));
            return std::string(s);
        };
        uint32_t fv = 0, fd = 0;
        std::memcpy(&fv, data.data() + 8, 4);
        std::memcpy(&fd, data.data() + 12, 4);
        CYP_LOGW("CYP_VK", "Pipeline cache %s ignored (%zu KiB), header mismatch:%s%s%s | file vendor 0x%x device 0x%x "
                 "uuid %s | driver vendor 0x%x device 0x%x uuid %s", path.c_str(), data.size() / 1024,
                 vendor_ok ? "" : " vendorID", device_ok ? "" : " deviceID", uuid_ok ? "" : " pipelineCacheUUID", fv, fd,
                 hex(data.data() + 16).c_str(), props.vendorID, props.deviceID, hex(props.pipelineCacheUUID).c_str());
        return false;
    }
    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pcci.initialDataSize = data.size();
    pcci.pInitialData = data.data();
    VkPipelineCache cache = VK_NULL_HANDLE;
    if (vkCreatePipelineCache(device_, &pcci, nullptr, &cache) != VK_SUCCESS || cache == VK_NULL_HANDLE) {
        CYP_LOGW("CYP_VK", "Pipeline cache %s rejected by driver", path.c_str());
        return false;
    }
    if (pipeline_cache_ != VK_NULL_HANDLE) vkDestroyPipelineCache(device_, pipeline_cache_, nullptr);
    pipeline_cache_ = cache;
    size_t loaded_sz = data.size();
    vkGetPipelineCacheData(device_, pipeline_cache_, &loaded_sz, nullptr);
    last_saved_cache_size_.store(loaded_sz, std::memory_order_relaxed);
    CYP_LOGI("CYP_VK", "Pipeline cache loaded: %s (%zu KiB)", path.c_str(), data.size() / 1024);
    return true;
}

bool VkContext::save_pipeline_cache(const std::string& path) {
    if (device_ == VK_NULL_HANDLE || pipeline_cache_ == VK_NULL_HANDLE || path.empty()) return false;
    size_t sz = 0;
    if (vkGetPipelineCacheData(device_, pipeline_cache_, &sz, nullptr) != VK_SUCCESS || sz == 0) return false;
    if (sz == last_saved_cache_size_.load(std::memory_order_relaxed)) {
        return true;  // Cache binary size unchanged (all created PSOs hit existing cache entries): skip 135 MB disk write
    }
    std::vector<uint8_t> data(sz);
    if (vkGetPipelineCacheData(device_, pipeline_cache_, &sz, data.data()) != VK_SUCCESS) return false;
    data.resize(sz);
    const std::string tmp = path + ".tmp";
    FILE* f = std::fopen(tmp.c_str(), "wb");
    if (!f) {
        CYP_LOGW("CYP_VK", "Pipeline cache: cannot write %s", tmp.c_str());
        return false;
    }
    bool ok = std::fwrite(data.data(), 1, data.size(), f) == data.size();
    ok = (std::fclose(f) == 0) && ok;
    if (!ok || std::rename(tmp.c_str(), path.c_str()) != 0) {
        CYP_LOGW("CYP_VK", "Pipeline cache: write/rename failed for %s", path.c_str());
        std::remove(tmp.c_str());
        return false;
    }
    last_saved_cache_size_.store(data.size(), std::memory_order_relaxed);
    CYP_LOGI("CYP_VK", "Pipeline cache saved: %s (%zu KiB)", path.c_str(), data.size() / 1024);
    return true;
}
uint32_t VkContext::find_memory_type(uint32_t type_filter, VkMemoryPropertyFlags props) const {
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_filter & (1u << i)) && ((mem_props_.memoryTypes[i].propertyFlags & props) == props)) {
            return i;
        }
    }
    return UINT32_MAX;
}

bool VkContext::create_buffer(
    VkDeviceSize size,
    VkBufferUsageFlags usage,
    VkMemoryPropertyFlags mem_props,
    VkAllocatedBuffer& out_buf,
    const MemoryPlacer* placer) {
    if (size == 0) size = 16;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage | (has_bda_ ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0);
    // With ray queries any buffer of the game may be the vertex / index / transform / instance input of an
    // acceleration structure build; Metal has no usage to announce it.
    if (has_ray_query_ && !(usage & VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR)) {
        bci.usage |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

    if (vkCreateBuffer(device_, &bci, nullptr, &out_buf.buffer) != VK_SUCCESS) return false;

    VkMemoryRequirements req{};
    vkGetBufferMemoryRequirements(device_, out_buf.buffer, &req);
    uint32_t mem_type = find_memory_type(req.memoryTypeBits, mem_props);
    if (mem_type == UINT32_MAX) {
        mem_type = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mem_type == UINT32_MAX) {
        vkDestroyBuffer(device_, out_buf.buffer, nullptr);
        out_buf.buffer = VK_NULL_HANDLE;
        return false;
    }

    if (placer && placer->place) {
        MemoryPlaceRequest pr;
        pr.handle = reinterpret_cast<uint64_t>(out_buf.buffer);
        pr.req = req;
        pr.mem_type = mem_type;
        pr.is_buffer = true;
        pr.need_map = (mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0;
        MemoryPlacement pl;
        if (placer->place(placer->ctx, pr, pl)) {
            if ((!pr.need_map || pl.mapped) &&
                vkBindBufferMemory(device_, out_buf.buffer, pl.memory, pl.offset) == VK_SUCCESS) {
                out_buf.memory = VK_NULL_HANDLE;  // the placer's
                out_buf.size = size;
                out_buf.alloc_bytes = req.size;
                out_buf.mapped = pl.mapped;
                if (has_bda_) {
                    VkBufferDeviceAddressInfo bda_info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
                    bda_info.buffer = out_buf.buffer;
                    out_buf.device_address = vkGetBufferDeviceAddress(device_, &bda_info);
                }
                return true;
            }
            if (placer->cancel) placer->cancel(placer->ctx, pr.handle);
            // A failed bind leaves the buffer unbound: a dedicated allocation below.
        }
    }

    VkMemoryAllocateFlagsInfo flags_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = mem_type;
    if (has_bda_) mai.pNext = &flags_info;

    if (alloc_memory(mai, out_buf.memory, kAllocBuffer) != VK_SUCCESS) {
        vkDestroyBuffer(device_, out_buf.buffer, nullptr);
        out_buf.buffer = VK_NULL_HANDLE;
        return false;
    }
    vkBindBufferMemory(device_, out_buf.buffer, out_buf.memory, 0);
    out_buf.size = size;
    out_buf.alloc_bytes = req.size;
    mem_buffers_.fetch_add(req.size, std::memory_order_relaxed);
    if (mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) mem_buffers_mapped_.fetch_add(req.size, std::memory_order_relaxed);

    if (mem_props & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
        vkMapMemory(device_, out_buf.memory, 0, size, 0, &out_buf.mapped);
    }
    if (has_bda_) {
        VkBufferDeviceAddressInfo bda_info{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO};
        bda_info.buffer = out_buf.buffer;
        out_buf.device_address = vkGetBufferDeviceAddress(device_, &bda_info);
    }
    return true;
}

void VkContext::destroy_buffer(VkAllocatedBuffer& buf) {
    if (device_ == VK_NULL_HANDLE) return;
    const VkDeviceSize freed_bytes = buf.memory != VK_NULL_HANDLE ? buf.alloc_bytes : 0;
    if (buf.memory != VK_NULL_HANDLE && buf.alloc_bytes != 0) {
        mem_buffers_.fetch_sub(buf.alloc_bytes, std::memory_order_relaxed);
        if (buf.mapped) mem_buffers_mapped_.fetch_sub(buf.alloc_bytes, std::memory_order_relaxed);
        buf.alloc_bytes = 0;
    }
    if (buf.mapped) {
        // A placed buffer (memory == null) points into its placer's block mapping: nothing of its own to unmap.
        if (buf.memory != VK_NULL_HANDLE) vkUnmapMemory(device_, buf.memory);
        buf.mapped = nullptr;
    }
    if (buf.buffer != VK_NULL_HANDLE) {
        vkDestroyBuffer(device_, buf.buffer, nullptr);
        buf.buffer = VK_NULL_HANDLE;
    }
    if (buf.memory != VK_NULL_HANDLE) {
        free_memory(buf.memory, freed_bytes, kAllocBuffer);
        buf.memory = VK_NULL_HANDLE;
    }
}

bool VkContext::allocate_block(VkDeviceSize size, uint32_t mem_type, VkDeviceMemory& out) {
    out = VK_NULL_HANDLE;
    if (device_ == VK_NULL_HANDLE || size == 0 || mem_type >= mem_props_.memoryTypeCount) return false;
    VkMemoryAllocateFlagsInfo flags_info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO};
    flags_info.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = size;
    mai.memoryTypeIndex = mem_type;
    if (has_bda_) mai.pNext = &flags_info;
    if (alloc_memory(mai, out, kAllocBlock) != VK_SUCCESS) {
        out = VK_NULL_HANDLE;
        return false;
    }
    mem_heaps_.fetch_add(size, std::memory_order_relaxed);
    return true;
}

void* VkContext::map_block(VkDeviceMemory mem, VkDeviceSize size) {
    if (device_ == VK_NULL_HANDLE || mem == VK_NULL_HANDLE) return nullptr;
    void* p = nullptr;
    if (vkMapMemory(device_, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS) return nullptr;
    mem_heaps_mapped_.fetch_add(size, std::memory_order_relaxed);
    return p;
}

void VkContext::free_block(VkDeviceMemory mem, VkDeviceSize size, bool mapped) {
    if (device_ == VK_NULL_HANDLE || mem == VK_NULL_HANDLE) return;
    if (mapped) {
        vkUnmapMemory(device_, mem);
        mem_heaps_mapped_.fetch_sub(size, std::memory_order_relaxed);
    }
    free_memory(mem, size, kAllocBlock);
    mem_heaps_.fetch_sub(size, std::memory_order_relaxed);
}

std::string VkContext::pipeline_executable_stats(VkPipeline pipe) {
    if (!has_exec_props_ || device_ == VK_NULL_HANDLE || pipe == VK_NULL_HANDLE) return {};
    static auto get_props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
    static auto get_stats = reinterpret_cast<PFN_vkGetPipelineExecutableStatisticsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableStatisticsKHR"));
    if (!get_props || !get_stats) return {};

    VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pinfo.pipeline = pipe;
    uint32_t exe_count = 0;
    if (get_props(device_, &pinfo, &exe_count, nullptr) != VK_SUCCESS || exe_count == 0) return {};
    std::vector<VkPipelineExecutablePropertiesKHR> exes(exe_count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (get_props(device_, &pinfo, &exe_count, exes.data()) != VK_SUCCESS) return {};

    auto initials = [](const char* name) {
        std::string s;
        bool word_start = true;
        for (const char* p = name; *p; ++p) {
            const char c = *p;
            const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
            if (!alnum) { word_start = true; continue; }
            if (word_start || (c >= '0' && c <= '9')) s += static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
            word_start = false;
        }
        return s;
    };

    std::string out, legend;
    const bool want_legend = !exec_legend_logged_.exchange(true);
    for (uint32_t i = 0; i < exe_count; ++i) {
        VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        einfo.pipeline = pipe;
        einfo.executableIndex = i;
        uint32_t n = 0;
        if (get_stats(device_, &einfo, &n, nullptr) != VK_SUCCESS || n == 0) continue;
        std::vector<VkPipelineExecutableStatisticKHR> st(n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR});
        if (get_stats(device_, &einfo, &n, st.data()) != VK_SUCCESS) continue;
        if (!out.empty()) out += ' ';
        out += exes[i].name;
        out += '[';
        for (uint32_t k = 0; k < n; ++k) {
            char val[48];
            switch (st[k].format) {
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
                    std::snprintf(val, sizeof(val), "%u", st[k].value.b32 ? 1u : 0u); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
                    std::snprintf(val, sizeof(val), "%lld", static_cast<long long>(st[k].value.i64)); break;
                case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
                    std::snprintf(val, sizeof(val), "%llu", static_cast<unsigned long long>(st[k].value.u64)); break;
                default:
                    std::snprintf(val, sizeof(val), "%.2f", st[k].value.f64); break;
            }
            const std::string key = initials(st[k].name);
            if (k) out += ' ';
            out += key + "=" + val;
            if (want_legend && i == 0) legend += key + "='" + st[k].name + "' ";
        }
        out += ']';
    }
    if (!legend.empty()) CYP_LOGI(kTag, "Driver shader statistics legend: %s", legend.c_str());
    return out;
}

std::vector<VkContext::ExecutableIr> VkContext::pipeline_executable_ir(VkPipeline pipe, const char* ir_filter) {
    std::vector<ExecutableIr> out;
    if (!has_exec_props_ || device_ == VK_NULL_HANDLE || pipe == VK_NULL_HANDLE) return out;
    static auto get_props = reinterpret_cast<PFN_vkGetPipelineExecutablePropertiesKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutablePropertiesKHR"));
    static auto get_ir = reinterpret_cast<PFN_vkGetPipelineExecutableInternalRepresentationsKHR>(
        vkGetDeviceProcAddr(device_, "vkGetPipelineExecutableInternalRepresentationsKHR"));
    if (!get_props || !get_ir) return out;
    VkPipelineInfoKHR pinfo{VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR};
    pinfo.pipeline = pipe;
    uint32_t exe_count = 0;
    if (get_props(device_, &pinfo, &exe_count, nullptr) != VK_SUCCESS || exe_count == 0) return out;
    std::vector<VkPipelineExecutablePropertiesKHR> exes(exe_count, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR});
    if (get_props(device_, &pinfo, &exe_count, exes.data()) != VK_SUCCESS) return out;
    for (uint32_t i = 0; i < exe_count; ++i) {
        VkPipelineExecutableInfoKHR einfo{VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR};
        einfo.pipeline = pipe;
        einfo.executableIndex = i;
        uint32_t n = 0;
        if (get_ir(device_, &einfo, &n, nullptr) != VK_SUCCESS || n == 0) continue;
        std::vector<VkPipelineExecutableInternalRepresentationKHR> irs(
            n, {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INTERNAL_REPRESENTATION_KHR});
        if (get_ir(device_, &einfo, &n, irs.data()) != VK_SUCCESS) continue;  // sizes only
        std::vector<std::string> bufs(n);
        for (uint32_t k = 0; k < n; ++k) {
            bufs[k].assign(irs[k].dataSize, '\0');
            irs[k].pData = irs[k].dataSize ? bufs[k].data() : nullptr;
        }
        const VkResult r = get_ir(device_, &einfo, &n, irs.data());
        if (r != VK_SUCCESS && r != VK_INCOMPLETE) continue;
        for (uint32_t k = 0; k < n; ++k) {
            if (ir_filter && !std::strstr(irs[k].name, ir_filter)) continue;
            std::string text = bufs[k];
            while (!text.empty() && text.back() == '\0') text.pop_back();
            out.push_back({exes[i].name, irs[k].name, std::move(text)});
        }
    }
    return out;
}

std::vector<uint64_t> VkContext::log_device_fault() {
    std::vector<uint64_t> out;
    if (!has_device_fault_ || device_ == VK_NULL_HANDLE) {
        CYP_LOGW(kTag, "Device fault report unavailable (VK_EXT_device_fault not enabled)");
        return out;
    }
    auto get_info = reinterpret_cast<PFN_vkGetDeviceFaultInfoEXT>(vkGetDeviceProcAddr(device_, "vkGetDeviceFaultInfoEXT"));
    if (!get_info) return out;
    VkDeviceFaultCountsEXT counts{VK_STRUCTURE_TYPE_DEVICE_FAULT_COUNTS_EXT};
    if (get_info(device_, &counts, nullptr) != VK_SUCCESS) {
        CYP_LOGW(kTag, "vkGetDeviceFaultInfoEXT(counts) failed");
        return out;
    }
    std::vector<VkDeviceFaultAddressInfoEXT> addrs(counts.addressInfoCount);
    std::vector<VkDeviceFaultVendorInfoEXT> vendors(counts.vendorInfoCount);
    counts.vendorBinarySize = 0;
    VkDeviceFaultInfoEXT info{VK_STRUCTURE_TYPE_DEVICE_FAULT_INFO_EXT};
    info.pAddressInfos = addrs.empty() ? nullptr : addrs.data();
    info.pVendorInfos = vendors.empty() ? nullptr : vendors.data();
    VkResult r = get_info(device_, &counts, &info);
    CYP_LOGE(kTag, "GPU fault report (r=%d): \"%s\" addresses=%u vendor=%u", static_cast<int>(r), info.description,
             counts.addressInfoCount, counts.vendorInfoCount);
    static const char* kAddrType[] = {"none", "read-invalid", "write-invalid", "execute-invalid",
                                      "ip-unknown", "ip-invalid", "ip-fault"};
    for (uint32_t i = 0; i < counts.addressInfoCount && i < addrs.size(); ++i) {
        const auto& a = addrs[i];
        const uint64_t mask = a.addressPrecision ? ~(a.addressPrecision - 1) : ~0ULL;
        CYP_LOGE(kTag, "  fault[%u] %s addr=0x%llx (range 0x%llx..0x%llx)", i,
                 a.addressType < 7 ? kAddrType[a.addressType] : "?",
                 static_cast<unsigned long long>(a.reportedAddress),
                 static_cast<unsigned long long>(a.reportedAddress & mask),
                 static_cast<unsigned long long>((a.reportedAddress & mask) + (a.addressPrecision ? a.addressPrecision : 1) - 1));
        if (a.reportedAddress != 0) out.push_back(a.reportedAddress);
    }
    for (uint32_t i = 0; i < counts.vendorInfoCount && i < vendors.size(); ++i) {
        CYP_LOGE(kTag, "  vendor[%u] \"%s\" code=0x%llx data=0x%llx", i, vendors[i].description,
                 static_cast<unsigned long long>(vendors[i].vendorFaultCode),
                 static_cast<unsigned long long>(vendors[i].vendorFaultData));
    }
    return out;
}

std::vector<VkFormat> reinterpret_view_formats(VkFormat f) {
    // Size classes with RGBA channel order only. 2-byte R8G8 and R16 are separate lists: Turnip demotes an image
    // that reinterprets between them to linear tiling.
    static const std::vector<VkFormat> k4 = {
        VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM,   VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT,
        VK_FORMAT_R8G8B8A8_SRGB,  VK_FORMAT_R16G16_UNORM,     VK_FORMAT_R16G16_SNORM,  VK_FORMAT_R16G16_UINT,
        VK_FORMAT_R16G16_SINT,    VK_FORMAT_R16G16_SFLOAT,    VK_FORMAT_R32_UINT,      VK_FORMAT_R32_SINT,
        VK_FORMAT_R32_SFLOAT,
    };
    static const std::vector<VkFormat> k8 = {
        VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_UINT,
        VK_FORMAT_R16G16B16A16_SINT,  VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32_UINT,
        VK_FORMAT_R32G32_SINT,        VK_FORMAT_R32G32_SFLOAT,
    };
    static const std::vector<VkFormat> k16 = {
        VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT, VK_FORMAT_R32G32B32A32_SFLOAT,
    };
    static const std::vector<VkFormat> k2rg = {
        VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM, VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT,
    };
    static const std::vector<VkFormat> k2r = {
        VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT, VK_FORMAT_R16_SFLOAT,
    };
    static const std::vector<VkFormat> k1 = {
        VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT,
    };
    for (const auto* cls : {&k4, &k8, &k16, &k2rg, &k2r, &k1}) {
        for (VkFormat c : *cls) {
            if (c == f) return *cls;
        }
    }
    return {};
}

bool VkContext::create_image(
    uint32_t width,
    uint32_t height,
    uint32_t mip_levels,
    uint32_t array_layers,
    VkFormat format,
    VkImageUsageFlags usage,
    VkImageAspectFlags aspect,
    VkAllocatedImage& out_img,
    uint32_t depth,
    VkImageCreateFlags flags,
    VkImageUsageFlags view_usage,
    bool reinterpret_views,
    const MemoryPlacer* placer) {
    const bool is_3d = depth > 1;
    VkImageCreateInfo ici{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ici.flags = flags;
    ici.imageType = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = {std::max(1u, width), std::max(1u, height), is_3d ? depth : 1u};
    ici.mipLevels = std::max(1u, mip_levels);
    ici.arrayLayers = is_3d ? 1u : std::max(1u, array_layers);
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    // MUTABLE_FORMAT images list the formats their views use (sRGB <-> UNORM twin): a bounded format
    // list lets the driver keep framebuffer compression (UBWC on Adreno) instead of disabling it.
    VkFormat view_formats[2] = {format, format};
    switch (format) {
        case VK_FORMAT_R8G8B8A8_SRGB: view_formats[1] = VK_FORMAT_R8G8B8A8_UNORM; break;
        case VK_FORMAT_R8G8B8A8_UNORM: view_formats[1] = VK_FORMAT_R8G8B8A8_SRGB; break;
        case VK_FORMAT_B8G8R8A8_SRGB: view_formats[1] = VK_FORMAT_B8G8R8A8_UNORM; break;
        case VK_FORMAT_B8G8R8A8_UNORM: view_formats[1] = VK_FORMAT_B8G8R8A8_SRGB; break;
        default: break;
    }
    VkImageFormatListCreateInfo fmt_list{VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO};
    const std::vector<VkFormat> class_formats =
        reinterpret_views ? reinterpret_view_formats(format) : std::vector<VkFormat>{};
    if ((flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) && !class_formats.empty()) {
        fmt_list.viewFormatCount = static_cast<uint32_t>(class_formats.size());
        fmt_list.pViewFormats = class_formats.data();
        ici.pNext = &fmt_list;
    } else if ((flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) && view_formats[1] != format) {
        fmt_list.viewFormatCount = 2;
        fmt_list.pViewFormats = view_formats;
        ici.pNext = &fmt_list;
    }

    if (VkResult r = vkCreateImage(device_, &ici, nullptr, &out_img.image); r != VK_SUCCESS) {
        static int warn = 0;
        if (warn++ < 20) {
            CYP_LOGW(kTag, "vkCreateImage failed (%d): fmt=%d %ux%ux%u mips=%u layers=%u usage=0x%x flags=0x%x",
                     static_cast<int>(r), static_cast<int>(format), ici.extent.width, ici.extent.height,
                     ici.extent.depth, ici.mipLevels, ici.arrayLayers, usage, flags);
        }
        out_img.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(device_, out_img.image, &req);
    uint32_t mem_type = find_memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) mem_type = find_memory_type(req.memoryTypeBits, 0);

    bool placed = false;
    if (placer && placer->place && mem_type != UINT32_MAX) {
        MemoryPlaceRequest pr;
        pr.handle = reinterpret_cast<uint64_t>(out_img.image);
        pr.req = req;
        pr.mem_type = mem_type;
        if (vkGetImageMemoryRequirements2) {
            VkMemoryDedicatedRequirements dr{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS};
            VkMemoryRequirements2 r2{VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2};
            r2.pNext = &dr;
            VkImageMemoryRequirementsInfo2 ri{VK_STRUCTURE_TYPE_IMAGE_MEMORY_REQUIREMENTS_INFO_2};
            ri.image = out_img.image;
            vkGetImageMemoryRequirements2(device_, &ri, &r2);
            pr.prefers_dedicated = dr.prefersDedicatedAllocation == VK_TRUE;
            pr.requires_dedicated = dr.requiresDedicatedAllocation == VK_TRUE;
        }
        MemoryPlacement pl;
        if (placer->place(placer->ctx, pr, pl)) {
            if (vkBindImageMemory(device_, out_img.image, pl.memory, pl.offset) == VK_SUCCESS) {
                placed = true;
                out_img.memory = VK_NULL_HANDLE;  // the placer's
                out_img.alloc_bytes = req.size;
            } else if (placer->cancel) {
                placer->cancel(placer->ctx, pr.handle);
            }
        }
    }
    if (!placed) {
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = mem_type;
        if (alloc_memory(mai, out_img.memory, kAllocImage) != VK_SUCCESS) {
            vkDestroyImage(device_, out_img.image, nullptr);
            out_img.image = VK_NULL_HANDLE;
            return false;
        }
        vkBindImageMemory(device_, out_img.image, out_img.memory, 0);
        out_img.alloc_bytes = req.size;
        mem_images_.fetch_add(req.size, std::memory_order_relaxed);
    }

    VkImageViewCreateInfo ivci{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    ivci.image = out_img.image;
    ivci.viewType = is_3d ? VK_IMAGE_VIEW_TYPE_3D : ((array_layers > 1) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D);
    ivci.format = format;
    ivci.subresourceRange = {aspect, 0, ici.mipLevels, 0, ici.arrayLayers};
    VkImageViewUsageCreateInfo ivuci{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    if (view_usage != 0) {
        ivuci.usage = view_usage & usage;
        ivci.pNext = &ivuci;
    }
    if (vkCreateImageView(device_, &ivci, nullptr, &out_img.view) != VK_SUCCESS) {
        if (placed && placer->cancel) placer->cancel(placer->ctx, reinterpret_cast<uint64_t>(out_img.image));
        destroy_image(out_img);
        return false;
    }

    out_img.format = format;
    out_img.width = ici.extent.width;
    out_img.height = ici.extent.height;
    out_img.depth = ici.extent.depth;
    out_img.mip_levels = ici.mipLevels;
    out_img.array_layers = ici.arrayLayers;
    out_img.current_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

void VkContext::destroy_image(VkAllocatedImage& img) {
    if (device_ == VK_NULL_HANDLE) return;
    if (img.view != VK_NULL_HANDLE) {
        vkDestroyImageView(device_, img.view, nullptr);
        img.view = VK_NULL_HANDLE;
    }
    if (img.image != VK_NULL_HANDLE) {
        vkDestroyImage(device_, img.image, nullptr);
        img.image = VK_NULL_HANDLE;
    }
    if (img.memory != VK_NULL_HANDLE) {
        const VkDeviceSize freed_bytes = img.alloc_bytes;
        if (img.alloc_bytes != 0) {
            mem_images_.fetch_sub(img.alloc_bytes, std::memory_order_relaxed);
            img.alloc_bytes = 0;
        }
        free_memory(img.memory, freed_bytes, kAllocImage);
        img.memory = VK_NULL_HANDLE;
    }
}

VkCommandBuffer VkContext::begin_one_time_commands() {
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = command_pool_;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(device_, &cbai, &cmd);
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &bi);
    return cmd;
}

void VkContext::end_one_time_commands(VkCommandBuffer cmd) {
    vkEndCommandBuffer(cmd);
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    {
        std::lock_guard lock(queue_mtx_);
        vkQueueSubmit(graphics_queue_, 1, &si, VK_NULL_HANDLE);
        vkQueueWaitIdle(graphics_queue_);
    }
    vkFreeCommandBuffers(device_, command_pool_, 1, &cmd);
}

}  // namespace cyport::gfx::vk
