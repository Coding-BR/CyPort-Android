// libcyp_vkhook.so — loaded RTLD_GLOBAL (and linked -z global) into the private namespace that also
// holds a private copy of the system libvulkan.so (see vk_driver_loader.cpp). libvulkan resolves its
// imports android_load_sphal_library / android_dlopen_ext against this library first, so when the
// Vulkan loader asks for the vendor HAL ("vulkan.<ro.hardware.vulkan>.so") we load the user-chosen
// driver instead. Everything else is forwarded unchanged.
//
// Depends only on libc, libdl (through function pointers handed over by the runtime) and liblog;
// no libc++ (the hook must not drag a second C++ runtime into the namespace).
//
// The approach mirrors libadrenotools' hook (BSD-2-Clause, bylaws); independent implementation.

#include <android/dlext.h>
#include <android/log.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#include "vk_driver_hook_abi.hpp"
#include "vk_unique_dlopen.hpp"

using namespace cyport::gfx::vk;

namespace {

constexpr const char* kTag = "CYP_VKHOOK";

char g_driver_dir[512];
char g_driver_lib[256];
char g_hook_lib_dir[512];
VkHookParams g_params{};
bool g_inited = false;
int g_hal_loaded = 0;
char g_status[2048];
size_t g_status_len = 0;

__attribute__((format(printf, 2, 3))) void note(int prio, const char* fmt, ...) {
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    __android_log_print(prio, kTag, "%s", line);
    if (g_status_len + 3 < sizeof(g_status)) {
        int n = snprintf(g_status + g_status_len, sizeof(g_status) - g_status_len, "%s%s",
                         g_status_len ? " | " : "", line);
        if (n > 0) g_status_len = strlen(g_status);
    }
}

void copy_str(char* dst, size_t cap, const char* src) {
    snprintf(dst, cap, "%s", src ? src : "");
}

bool is_vulkan_hal_name(const char* filename) {
    if (!filename) return false;
    const char* base = strrchr(filename, '/');
    base = base ? base + 1 : filename;
    return strncmp(base, "vulkan.", 7) == 0;
}

void* load_custom_driver(const char* requested, int flags, android_namespace_t* parent) {
    android_namespace_t* driver_ns =
        g_params.create_namespace("cyp-vk-driver", g_driver_dir, g_hook_lib_dir, kNamespaceTypeShared,
                                  nullptr, parent, g_params.caller_addr);
    if (!driver_ns) {
        const char* e = dlerror();
        note(ANDROID_LOG_ERROR, "create_namespace(driver dir %s, parent %p) failed: %s", g_driver_dir,
             static_cast<void*>(parent), e ? e : "?");
        return nullptr;
    }
    if (g_params.link_namespaces) {
        if (!g_params.link_namespaces(driver_ns, nullptr, "libandroid.so")) {
            const char* e = dlerror();
            note(ANDROID_LOG_WARN, "link_namespaces(driver -> default, libandroid.so) failed (non-fatal): %s",
                 e ? e : "?");
        }
    }
    char path[800];
    snprintf(path, sizeof(path), "%s/%s", g_driver_dir, g_driver_lib);
    char err[512];
    void* h = unique_dlopen::load_private_copy(path, nullptr, "drv", driver_ns, flags, g_params.real_dlopen_ext,
                                               err, sizeof(err));
    if (!h) {
        note(ANDROID_LOG_ERROR, "custom HAL for '%s' failed: %s", requested, err);
        return nullptr;
    }
    note(ANDROID_LOG_INFO, "custom HAL for '%s': %s", requested, err);
    g_hal_loaded = 1;
    return h;
}

void* hook_dlopen_ext(const char* filename, int flags, const android_dlextinfo* extinfo) {
    if (!g_inited) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "android_dlopen_ext(%s) before cyp_vkhook_init",
                            filename ? filename : "(null)");
        return nullptr;
    }
    if (is_vulkan_hal_name(filename)) {
        android_namespace_t* parent = nullptr;
        if (extinfo && (extinfo->flags & ANDROID_DLEXT_USE_NAMESPACE)) parent = extinfo->library_namespace;
        if (!parent) parent = g_params.get_exported_namespace("sphal");
        note(ANDROID_LOG_INFO, "Vulkan loader requested HAL '%s' (flags 0x%x, parent ns %p)", filename, flags,
             static_cast<void*>(parent));
        if (!parent) {
            note(ANDROID_LOG_ERROR, "no parent namespace (sphal not exported)");
            return nullptr;
        }
        // No silent fallback to the vendor HAL here: the runtime sees hal_loaded == 0 and switches to the
        // system loader explicitly.
        return load_custom_driver(filename, flags, parent);
    }
    return g_params.real_dlopen_ext(filename, flags, extinfo);
}

}  // namespace

extern "C" {

__attribute__((visibility("default"))) int cyp_vkhook_init(const VkHookParams* p) {
    if (!p || p->abi_version != kVkHookAbiVersion || !p->real_dlopen_ext || !p->create_namespace ||
        !p->get_exported_namespace || !p->driver_lib || !p->driver_dir) {
        __android_log_print(ANDROID_LOG_ERROR, kTag, "cyp_vkhook_init: bad params (abi %u)",
                            p ? p->abi_version : 0u);
        return -1;
    }
    g_params = *p;
    copy_str(g_driver_dir, sizeof(g_driver_dir), p->driver_dir);
    copy_str(g_driver_lib, sizeof(g_driver_lib), p->driver_lib);
    copy_str(g_hook_lib_dir, sizeof(g_hook_lib_dir), p->hook_lib_dir);
    g_params.driver_dir = g_driver_dir;
    g_params.driver_lib = g_driver_lib;
    g_params.hook_lib_dir = g_hook_lib_dir;
    g_hal_loaded = 0;
    g_status_len = 0;
    g_status[0] = 0;
    g_inited = true;
    note(ANDROID_LOG_INFO, "hook ready: driver %s/%s", g_driver_dir, g_driver_lib);
    return 0;
}

__attribute__((visibility("default"))) const char* cyp_vkhook_status(int* hal_loaded) {
    if (hal_loaded) *hal_loaded = g_hal_loaded;
    return g_status;
}

// libvndksupport: void* android_load_sphal_library(const char* name, int flag)
__attribute__((visibility("default"))) void* android_load_sphal_library(const char* filename, int flags) {
    android_dlextinfo ext{};
    ext.flags = ANDROID_DLEXT_USE_NAMESPACE;
    ext.library_namespace = g_inited ? g_params.get_exported_namespace("sphal") : nullptr;
    if (g_inited && !is_vulkan_hal_name(filename)) {
        note(ANDROID_LOG_WARN, "android_load_sphal_library(%s): not a Vulkan HAL, forwarding to sphal",
             filename ? filename : "(null)");
    }
    return hook_dlopen_ext(filename, flags, &ext);
}

__attribute__((visibility("default"))) void* android_dlopen_ext(const char* filename, int flags,
                                                                const android_dlextinfo* extinfo) {
    return hook_dlopen_ext(filename, flags, extinfo);
}

}  // extern "C"
