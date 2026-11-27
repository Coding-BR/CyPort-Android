#pragma once

// Vulkan entry points used by the runtime, resolved at run time from a chosen libvulkan.so handle
// (the system loader, or a private loader copy whose HAL is a user-supplied driver, see
// vk_driver_loader.hpp). The runtime does not link -lvulkan: every vkX below is a hidden global
// function pointer, so the unqualified vkX(...) calls in the runtime stay unchanged.
//
// Include only through vk_context.hpp (it defines VK_NO_PROTOTYPES before <vulkan/vulkan.h>).

#ifndef VK_NO_PROTOTYPES
#error "vk_dispatch.hpp must be included after <vulkan/vulkan.h> with VK_NO_PROTOTYPES (use vk_context.hpp)"
#endif

#define CYP_VK_FUNCTIONS(X)                       \
    X(vkGetInstanceProcAddr)                      \
    X(vkCreateInstance)                           \
    X(vkDestroyInstance)                          \
    X(vkEnumeratePhysicalDevices)                 \
    X(vkEnumerateDeviceExtensionProperties)       \
    X(vkGetPhysicalDeviceFeatures2)               \
    X(vkGetPhysicalDeviceFormatProperties)        \
    X(vkGetPhysicalDeviceFormatProperties2)       \
    X(vkGetPhysicalDeviceMemoryProperties)        \
    X(vkGetPhysicalDeviceProperties)              \
    X(vkGetPhysicalDeviceProperties2)             \
    X(vkGetPhysicalDeviceQueueFamilyProperties)   \
    X(vkGetPhysicalDeviceSurfaceCapabilitiesKHR)  \
    X(vkGetPhysicalDeviceSurfaceFormatsKHR)       \
    X(vkGetPhysicalDeviceSurfaceSupportKHR)       \
    X(vkCreateAndroidSurfaceKHR)                  \
    X(vkDestroySurfaceKHR)                        \
    X(vkCreateDevice)                             \
    X(vkDestroyDevice)                            \
    X(vkGetDeviceProcAddr)                        \
    X(vkGetDeviceQueue)                           \
    X(vkDeviceWaitIdle)                           \
    X(vkQueueSubmit)                              \
    X(vkQueueWaitIdle)                            \
    X(vkQueuePresentKHR)                          \
    X(vkCreateSwapchainKHR)                       \
    X(vkDestroySwapchainKHR)                      \
    X(vkGetSwapchainImagesKHR)                    \
    X(vkAcquireNextImageKHR)                      \
    X(vkAllocateMemory)                           \
    X(vkFreeMemory)                               \
    X(vkMapMemory)                                \
    X(vkUnmapMemory)                              \
    X(vkCreateBuffer)                             \
    X(vkDestroyBuffer)                            \
    X(vkBindBufferMemory)                         \
    X(vkGetBufferMemoryRequirements)              \
    X(vkGetBufferDeviceAddress)                   \
    X(vkCreateImage)                              \
    X(vkDestroyImage)                             \
    X(vkBindImageMemory)                          \
    X(vkGetImageMemoryRequirements)               \
    X(vkGetImageMemoryRequirements2)              \
    X(vkCreateImageView)                          \
    X(vkDestroyImageView)                         \
    X(vkCreateSampler)                            \
    X(vkCreateShaderModule)                       \
    X(vkDestroyShaderModule)                      \
    X(vkCreatePipelineCache)                      \
    X(vkDestroyPipelineCache)                     \
    X(vkGetPipelineCacheData)                     \
    X(vkCreatePipelineLayout)                     \
    X(vkDestroyPipelineLayout)                    \
    X(vkCreateGraphicsPipelines)                  \
    X(vkCreateComputePipelines)                   \
    X(vkDestroyPipeline)                          \
    X(vkCreateRenderPass)                         \
    X(vkDestroyRenderPass)                        \
    X(vkCreateFramebuffer)                        \
    X(vkDestroyFramebuffer)                       \
    X(vkCreateDescriptorSetLayout)                \
    X(vkDestroyDescriptorSetLayout)               \
    X(vkCreateDescriptorPool)                     \
    X(vkDestroyDescriptorPool)                    \
    X(vkAllocateDescriptorSets)                   \
    X(vkUpdateDescriptorSets)                     \
    X(vkCreateCommandPool)                        \
    X(vkDestroyCommandPool)                       \
    X(vkAllocateCommandBuffers)                   \
    X(vkFreeCommandBuffers)                       \
    X(vkBeginCommandBuffer)                       \
    X(vkEndCommandBuffer)                         \
    X(vkCreateFence)                              \
    X(vkDestroyFence)                             \
    X(vkGetFenceStatus)                           \
    X(vkWaitForFences)                            \
    X(vkResetFences)                              \
    X(vkCreateEvent)                              \
    X(vkGetEventStatus)                           \
    X(vkSetEvent)                                 \
    X(vkResetEvent)                               \
    X(vkCreateSemaphore)                          \
    X(vkDestroySemaphore)                         \
    X(vkCreateQueryPool)                          \
    X(vkDestroyQueryPool)                         \
    X(vkGetQueryPoolResults)                      \
    X(vkCmdBeginRenderPass)                       \
    X(vkCmdEndRenderPass)                         \
    X(vkCmdExecuteCommands)                       \
    X(vkCmdBindDescriptorSets)                    \
    X(vkCmdBindIndexBuffer)                       \
    X(vkCmdBindPipeline)                          \
    X(vkCmdBindVertexBuffers)                     \
    X(vkCmdBlitImage)                             \
    X(vkCmdClearColorImage)                       \
    X(vkCmdClearDepthStencilImage)                \
    X(vkCmdCopyBuffer)                            \
    X(vkCmdCopyBufferToImage)                     \
    X(vkCmdCopyImage)                             \
    X(vkCmdCopyImageToBuffer)                     \
    X(vkCmdCopyQueryPoolResults)                  \
    X(vkCmdDispatch)                              \
    X(vkCmdDispatchIndirect)                      \
    X(vkCmdDraw)                                  \
    X(vkCmdDrawIndexed)                           \
    X(vkCmdDrawIndexedIndirect)                   \
    X(vkCmdDrawIndirect)                          \
    X(vkCmdFillBuffer)                            \
    X(vkCmdPipelineBarrier)                       \
    X(vkCmdPushConstants)                         \
    X(vkCmdResetQueryPool)                        \
    X(vkCmdSetBlendConstants)                     \
    X(vkCmdSetDepthBias)                          \
    X(vkCmdSetEvent)                              \
    X(vkCmdSetScissor)                            \
    X(vkCmdSetStencilCompareMask)                 \
    X(vkCmdSetStencilReference)                   \
    X(vkCmdSetStencilWriteMask)                   \
    X(vkCmdSetViewport)                           \
    X(vkCmdWaitEvents)                            \
    X(vkCmdWriteTimestamp)

// Ray tracing (VK_KHR_acceleration_structure; ray queries themselves are shader instructions). Not part of the
// table above: a driver without the extension has none of them, and that is not an error. They are resolved by
// load_vulkan_ray_tracing_functions() on a device created with the extension, and stay null otherwise.
#define CYP_VK_RT_FUNCTIONS(X)                       \
    X(vkCreateAccelerationStructureKHR)              \
    X(vkDestroyAccelerationStructureKHR)             \
    X(vkGetAccelerationStructureBuildSizesKHR)       \
    X(vkGetAccelerationStructureDeviceAddressKHR)    \
    X(vkCmdBuildAccelerationStructuresKHR)           \
    X(vkCmdCopyAccelerationStructureKHR)             \
    X(vkCmdWriteAccelerationStructuresPropertiesKHR)

#define CYP_VK_DECLARE_PFN(name) extern __attribute__((visibility("hidden"))) PFN_##name name;
CYP_VK_FUNCTIONS(CYP_VK_DECLARE_PFN)
CYP_VK_RT_FUNCTIONS(CYP_VK_DECLARE_PFN)
#undef CYP_VK_DECLARE_PFN

namespace cyport::gfx::vk {

// Opens the system Vulkan loader (libvulkan.so) with dlopen. nullptr (logged) on failure.
void* open_system_vulkan_loader();

// Fills every entry point above from `loader` (a libvulkan.so handle) with dlsym. Entries the
// library does not export stay null and are retried by load_vulkan_instance_functions(). Returns
// false (logged) when vkGetInstanceProcAddr / vkCreateInstance are missing. `label` names the
// loader in the log ("system", "custom:<lib>").
bool load_vulkan_global_functions(void* loader, const char* label);

// After vkCreateInstance: resolves the still-null entry points through vkGetInstanceProcAddr and
// logs each one that stays unresolved (calling it would crash, so the name must be visible).
void load_vulkan_instance_functions(VkInstance instance);

// After vkCreateDevice with VK_KHR_acceleration_structure enabled: resolves CYP_VK_RT_FUNCTIONS through
// vkGetDeviceProcAddr. false (every missing name logged) when the driver lacks one of them.
bool load_vulkan_ray_tracing_functions(VkDevice device);

// Clears the table (before switching to another loader).
void reset_vulkan_functions();

}  // namespace cyport::gfx::vk
