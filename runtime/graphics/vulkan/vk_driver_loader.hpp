#pragma once

#include <string>

namespace cyport::gfx::vk {

struct VkDriverConfig;

// Builds a private Vulkan loader whose HAL is the custom driver from cfg (driver_dir/driver_lib):
// bypasses the app's linker namespace restrictions, loads libcyp_vkhook.so into a private namespace
// and a soname-patched copy of /system/lib64/libvulkan.so next to it. The HAL itself is only loaded
// on vkCreateInstance; check custom_driver_hal_loaded() afterwards.
// Returns the libvulkan copy handle, or nullptr with every failing step logged.
void* open_custom_vulkan_loader(const VkDriverConfig& cfg);

// Hook status text (each step it took, including failures) — empty when the hook is not loaded.
std::string custom_driver_status();
// True once the hook has loaded the custom HAL for the loader copy.
bool custom_driver_hal_loaded();

}  // namespace cyport::gfx::vk
