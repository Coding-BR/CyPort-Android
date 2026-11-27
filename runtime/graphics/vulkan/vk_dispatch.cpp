#include "vk_context.hpp"

#include <dlfcn.h>

#include "../../core/logger.hpp"

#define CYP_VK_DEFINE_PFN(name) __attribute__((visibility("hidden"))) PFN_##name name = nullptr;
CYP_VK_FUNCTIONS(CYP_VK_DEFINE_PFN)
CYP_VK_RT_FUNCTIONS(CYP_VK_DEFINE_PFN)
#undef CYP_VK_DEFINE_PFN

namespace cyport::gfx::vk {
namespace {
constexpr const char* kTag = "CYP_VK";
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
