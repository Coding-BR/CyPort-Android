#include "vk_context.hpp"

#include <dlfcn.h>

#include <atomic>
#include <cstring>

#include "../../core/logger.hpp"

#define CYP_VK_DEFINE_PFN(name) __attribute__((visibility("hidden"))) PFN_##name name = nullptr;
CYP_VK_FUNCTIONS(CYP_VK_DEFINE_PFN)
CYP_VK_RT_FUNCTIONS(CYP_VK_DEFINE_PFN)
#undef CYP_VK_DEFINE_PFN

namespace cyport::gfx::vk {
namespace {
constexpr const char* kTag = "CYP_VK";

#define CYP_VK_COUNT(name) +1u
constexpr unsigned kDeviceFunctionCount = 0u CYP_VK_DEVICE_FUNCTIONS(CYP_VK_COUNT);
#undef CYP_VK_COUNT

// set_device_dispatch(); atomic only because the setter may run on another thread than VkContext::init.
std::atomic<bool> g_device_dispatch{true};

// File name of the library `fn` lies in ("?" when unknown): shows in the log whether vkCmdDraw goes to the loader
// (libvulkan.so) or straight to the driver (vulkan.adreno.so, a custom HAL).
const char* library_of(const void* fn) {
    Dl_info info{};
    if (!fn || !dladdr(fn, &info) || !info.dli_fname) return "?";
    const char* slash = std::strrchr(info.dli_fname, '/');
    return slash ? slash + 1 : info.dli_fname;
}
}  // namespace

void set_device_dispatch(bool device_table) {
    g_device_dispatch.store(device_table, std::memory_order_relaxed);
}

void load_vulkan_device_functions(VkDevice device) {
    if (!g_device_dispatch.load(std::memory_order_relaxed)) {
        CYP_LOGI(kTag, "Vulkan dispatch: loader trampolines (device table off by setting): 0 of %u device-level entry "
                 "points re-resolved; vkCmdDraw in %s", kDeviceFunctionCount,
                 library_of(reinterpret_cast<const void*>(vkCmdDraw)));
        return;
    }
    if (device == VK_NULL_HANDLE || !vkGetDeviceProcAddr) {
        CYP_LOGE(kTag, "Vulkan dispatch: no device / vkGetDeviceProcAddr, staying on the loader trampolines");
        return;
    }
    // Runs on the thread that creates the device, before the Metal runtime, the game's threads and the frame
    // generation libraries exist (cp2077_runner: VkContext::init precedes register_metal_framework). So nothing reads
    // these pointers while they change, and wrappers installed later (the call-accounting thunks of
    // install_vk_call_accounting) wrap the device's addresses instead of being overwritten by them. LSFG
    // resolves its own tables from vkGetInstanceProcAddr and never see these pointers.
    unsigned resolved = 0, moved = 0, kept = 0;
#define CYP_VK_DEVICE(name)                                                                                    \
    if (auto fn = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name))) {                          \
        if (fn != name) ++moved;                                                                               \
        name = fn;                                                                                             \
        ++resolved;                                                                                            \
    } else {                                                                                                   \
        ++kept;                                                                                                \
        CYP_LOGW(kTag, "Vulkan dispatch: vkGetDeviceProcAddr(%s) = NULL, keeping the loader's %p", #name,      \
                 reinterpret_cast<const void*>(name));                                                         \
    }
    CYP_VK_DEVICE_FUNCTIONS(CYP_VK_DEVICE)
#undef CYP_VK_DEVICE
    CYP_LOGI(kTag, "Vulkan dispatch: device table (vkGetDeviceProcAddr): %u of %u device-level entry points "
             "re-resolved (%u at a new address), %u kept on the loader; vkCmdDraw in %s",
             resolved, kDeviceFunctionCount, moved, kept, library_of(reinterpret_cast<const void*>(vkCmdDraw)));
}

void* open_system_vulkan_loader() {
    void* h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char* err = dlerror();
        CYP_LOGE(kTag, "dlopen(libvulkan.so) failed: %s", err ? err : "?");
    }
    return h;
}

void reset_vulkan_functions() {
#define CYP_VK_RESET(name) name = nullptr;
    CYP_VK_FUNCTIONS(CYP_VK_RESET)
    CYP_VK_RT_FUNCTIONS(CYP_VK_RESET)
#undef CYP_VK_RESET
}

bool load_vulkan_ray_tracing_functions(VkDevice device) {
    unsigned unresolved = 0;
#define CYP_VK_DEVICE(name)                                                                       \
    name = reinterpret_cast<PFN_##name>(vkGetDeviceProcAddr(device, #name));                      \
    if (!name) {                                                                                  \
        ++unresolved;                                                                             \
        CYP_LOGE(kTag, "Ray tracing entry point %s is not provided by the driver", #name);        \
    }
    CYP_VK_RT_FUNCTIONS(CYP_VK_DEVICE)
#undef CYP_VK_DEVICE
    return unresolved == 0;
}

bool load_vulkan_global_functions(void* loader, const char* label) {
    reset_vulkan_functions();
    if (!loader) return false;
    unsigned found = 0, missing = 0;
#define CYP_VK_DLSYM(name)                                                   \
    name = reinterpret_cast<PFN_##name>(dlsym(loader, #name));               \
    if (name) ++found; else ++missing;
    CYP_VK_FUNCTIONS(CYP_VK_DLSYM)
#undef CYP_VK_DLSYM
    CYP_LOGI(kTag, "Vulkan loader [%s]: %u entry points exported, %u left for vkGetInstanceProcAddr",
             label ? label : "?", found, missing);
    if (!vkGetInstanceProcAddr || !vkCreateInstance) {
        CYP_LOGE(kTag, "Vulkan loader [%s] lacks vkGetInstanceProcAddr/vkCreateInstance", label ? label : "?");
        return false;
    }
    return true;
}

void load_vulkan_instance_functions(VkInstance instance) {
    unsigned unresolved = 0;
#define CYP_VK_INSTANCE(name)                                                                     \
    if (!name) {                                                                                  \
        name = reinterpret_cast<PFN_##name>(vkGetInstanceProcAddr(instance, #name));              \
        if (name) {                                                                               \
            CYP_LOGI(kTag, "Vulkan entry point %s resolved via vkGetInstanceProcAddr", #name);    \
        } else {                                                                                  \
            ++unresolved;                                                                         \
            CYP_LOGE(kTag, "Vulkan entry point %s is not provided by the loader/driver", #name);  \
        }                                                                                         \
    }
    CYP_VK_FUNCTIONS(CYP_VK_INSTANCE)
#undef CYP_VK_INSTANCE
    if (unresolved) CYP_LOGE(kTag, "%u Vulkan entry points unresolved", unresolved);
}

}  // namespace cyport::gfx::vk
