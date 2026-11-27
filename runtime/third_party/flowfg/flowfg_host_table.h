#pragma once
// The Vulkan entry points WFG (../wfg/wfg_engine.cpp) and Win-FG (../winfg/winfg_vkd.cpp) take from their renderer.
// In Bannerlator this is the compositor's VkTable (VulkanRendererContext.h, not vendored); here flowfg_bridge.cpp fills
// it from the host's loader (the vkGetInstanceProcAddr the host passes to ffgb_init), which with a custom GPU driver is
// libadrenotools' copy of libvulkan.so, not the system's. Only the fields the two engines read.
#include <vulkan/vulkan.h>

// Device-level functions (vkGetDeviceProcAddr).
#define FFG_DEVICE_FUNCS(X)                                                                                         \
    X(AllocateDescriptorSets) X(AllocateMemory) X(BindBufferMemory) X(BindImageMemory) X(CmdBindDescriptorSets)     \
    X(CmdBindPipeline) X(CmdBlitImage) X(CmdClearColorImage) X(CmdCopyImage) X(CmdDispatch) X(CmdPipelineBarrier)   \
    X(CmdPushConstants) X(CreateBuffer) X(CreateComputePipelines) X(CreateDescriptorPool)                           \
    X(CreateDescriptorSetLayout) X(CreateImage) X(CreateImageView) X(CreatePipelineLayout) X(CreateSampler)         \
    X(CreateShaderModule) X(DestroyBuffer) X(DestroyDescriptorPool) X(DestroyDescriptorSetLayout) X(DestroyImage)   \
    X(DestroyImageView) X(DestroyPipeline) X(DestroyPipelineLayout) X(DestroySampler) X(DestroyShaderModule)        \
    X(DeviceWaitIdle) X(FreeMemory) X(GetBufferMemoryRequirements) X(GetImageMemoryRequirements) X(MapMemory)       \
    X(ResetDescriptorPool) X(UnmapMemory) X(UpdateDescriptorSets)

// Instance-level functions (vkGetInstanceProcAddr).
#define FFG_INSTANCE_FUNCS(X)                                                                                       \
    X(GetDeviceProcAddr) X(GetPhysicalDeviceFormatProperties) X(GetPhysicalDeviceMemoryProperties)                  \
    X(GetPhysicalDeviceProperties)

struct VkTable {
#define FFG_FIELD(n) PFN_vk##n n = nullptr;
    FFG_DEVICE_FUNCS(FFG_FIELD)
    FFG_INSTANCE_FUNCS(FFG_FIELD)
#undef FFG_FIELD
};
