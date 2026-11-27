#pragma once

// Contract between libcyport.so (vk_driver_loader.cpp) and the libcyp_vkhook.so hook library
// (vk_driver_hook.cpp). The hook is loaded RTLD_GLOBAL into a private linker namespace before a
// private copy of the system libvulkan.so; libvulkan's imports android_load_sphal_library and
// android_dlopen_ext then bind to the hook, which loads the user-chosen driver instead of the
// vendor HAL. The privileged linker entry points the hook needs are passed in from the runtime.

#include <android/dlext.h>
#include <stdint.h>

namespace cyport::gfx::vk {

constexpr uint32_t kVkHookAbiVersion = 1;
constexpr uint64_t kNamespaceTypeShared = 2;  // ANDROID_NAMESPACE_TYPE_SHARED (bionic linker)

using LoaderCreateNamespaceFn = android_namespace_t* (*)(const char* name, const char* ld_library_path,
                                                         const char* default_library_path, uint64_t type,
                                                         const char* permitted_when_isolated_path,
                                                         android_namespace_t* parent, const void* caller_addr);
using LoaderGetExportedNamespaceFn = android_namespace_t* (*)(const char* name);
using LoaderLinkNamespacesFn = bool (*)(android_namespace_t* from, android_namespace_t* to,
                                        const char* shared_libs_sonames);
using DlopenExtRealFn = void* (*)(const char* filename, int flags, const android_dlextinfo* extinfo);

struct VkHookParams {
    uint32_t abi_version;           // kVkHookAbiVersion
    const char* driver_dir;         // copied by the hook
    const char* driver_lib;         // copied by the hook
    const char* hook_lib_dir;       // copied by the hook (default library path of the driver namespace)
    DlopenExtRealFn real_dlopen_ext;  // libdl android_dlopen_ext
    LoaderCreateNamespaceFn create_namespace;
    LoaderGetExportedNamespaceFn get_exported_namespace;
    LoaderLinkNamespacesFn link_namespaces;  // may be null
    const void* caller_addr;        // address inside libdl (namespace-privileged caller)
};

}  // namespace cyport::gfx::vk

extern "C" {
// Returns 0 on success, negative on ABI mismatch / bad parameters.
typedef int (*CypVkHookInitFn)(const cyport::gfx::vk::VkHookParams* params);
// Returns the hook's accumulated status text; *hal_loaded = 1 when the custom HAL was loaded.
typedef const char* (*CypVkHookStatusFn)(int* hal_loaded);
}
