#pragma once
// C interface of libcyp_flowfg.so: the two frame generators that need nothing from the player, both MIT and both
// taken from Bannerlator (The412Banner/Bannerlator, app/src/main/cpp/winlator/):
//   WFG    (../wfg)   - WinNative's Dense Inverse Search / Farneback optical flow, by qwertypower (DEVAR Entertainment
//                       LLC); LICENSE.wfg. It paces itself: no frames from a game below ~20-24 fps (its measured rule).
//   Win-FG (../winfg) - The412Banner/win-fg, an adaptation of AMD FidelityFX Optical Flow; LICENSE.win-fg and
//                       NOTICE_FIDELITYFX_OPTICALFLOW.md.
// Their shaders are compiled in (pre-generated SPIR-V), so unlike LSFG there is no DLL and no cache.
//
// The CyPort-Android runtime does not link this library: runtime/graphics/framegen/lsfg_host.cpp opens it with dlopen
// and reaches it only through the functions below (no C++ type crosses the boundary). One engine is up at a time.
//
// Order of use: ffgb_set_log once; then per presented frame ffgb_init(engine, ...) (cheap once it is up) ->
// ffgb_prepare(...) when the frame size or a setting changed -> ffgb_plan(...) -> ffgb_process(...) -> ffgb_generate(...)
// for each generated frame. The same contract as lsfg_bridge.h.
#include <vulkan/vulkan.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FFGB_API __attribute__((visibility("default")))

enum { FFGB_NONE = 0, FFGB_WFG = 1, FFGB_WINFG = 2 };

typedef void (*ffgb_log_fn)(int prio, const char *tag, const char *msg);
FFGB_API void ffgb_set_log(ffgb_log_fn fn);

// The engine on the host's device (FFGB_WFG / FFGB_WINFG): its pipelines are built here. Returns 1 when that engine is
// up. Another engine that is up is destroyed first: the caller holds its queue lock and waited for the device. An
// engine that failed once stays failed for the run (0 at once; ffgb_failed says so, ffgb_reason why).
FFGB_API int ffgb_init(int engine, PFN_vkGetInstanceProcAddr gipa, VkInstance inst, VkPhysicalDevice pd, VkDevice dev);
FFGB_API int ffgb_engine(void);                // the engine that is up (FFGB_NONE = none)
FFGB_API int ffgb_failed(int engine);          // 1: that engine could not be brought up or prepared in this run
FFGB_API const char *ffgb_reason(int engine);  // that engine's last status line ("WFG ready", "Win-FG: ... failed")
// The chain for a w x h input of fmt, the frames wanted (2 = 2x, 3 = 3x), the display's refresh (Hz) and the mode:
// performance (1) or quality (0) - WFG's flow resolution (180 / 252 pixels on the shorter side), Win-FG's preset
// (Performance / Balanced). A changed size or format rebuilds the chain's images after vkDeviceWaitIdle: the caller
// holds its queue lock and no command buffer that used the old chain is still being recorded.
FFGB_API int ffgb_prepare(uint32_t w, uint32_t h, VkFormat fmt, uint32_t multiplier, float refresh_hz, int performance);
// How many frames to generate for this game frame, at most `capacity` (0 while the history fills; WFG also 0 when its
// pacer says the game is too slow or already near the display rate).
FFGB_API uint32_t ffgb_plan(uint32_t capacity, uint64_t source_frames);
// The game frame in (src in GENERAL, left in GENERAL); every frame while frame generation is on, generations or not.
FFGB_API void ffgb_process(VkCommandBuffer cb, VkImage src, uint32_t w, uint32_t h, uint32_t generations);
// Generated frame g of the plan into the target (GENERAL before and after; WFG writes it with a blit, Win-FG through a
// storage view). target_index (< 7) names the image.
FFGB_API void ffgb_generate(VkCommandBuffer cb, uint32_t g, uint32_t target_index, VkImage target,
                            VkImageView target_view, uint32_t w, uint32_t h);
FFGB_API void ffgb_reset(void);                // the history is stale (a new swapchain, a pause)
FFGB_API void ffgb_destroy(void);              // the engine that is up goes (the caller waited for the device)

#ifdef __cplusplus
}
#endif
