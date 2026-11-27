// See flowfg_bridge.h. The glue between the host's present path (runtime/graphics/framegen/lsfg_host.cpp, through
// dlopen) and the WFG / Win-FG engines as Bannerlator wraps them (../wfg/wfg_engine.h, ../winfg/winfg_engine.h).
// Written for CyPort-Android after ../lsfg/lsfg_bridge.cpp.
// This file implements cyp_flowfg_log and needs the real __android_log_print. The build force-includes
// flowfg_log_redirect.h before the first line here, so a define of CYP_FLOWFG_LOG_IMPL comes too late: the macro is
// undone below, after the includes (else the logcat fallback would call cyp_flowfg_log itself, forever).
#define CYP_FLOWFG_LOG_IMPL 1
#include "flowfg_bridge.h"
#include "flowfg_host_table.h"
#include "flowfg_log_redirect.h"

#include "../wfg/wfg_engine.h"
#include "../winfg/framegen.hpp"
#include "../winfg/winfg_engine.h"

#include <android/log.h>
#include <atomic>
#include <cstdarg>
#include <cstdio>
#include <memory>

#undef __android_log_print   // (see the top of the file)

namespace {
std::atomic<ffgb_log_fn> g_log_sink{nullptr};
}

extern "C" int cyp_flowfg_log(int prio, const char *tag, const char *fmt, ...) {
    char buf[1024];
    va_list ap;
    va_start(ap, fmt);
    const int n = vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    if (ffgb_log_fn sink = g_log_sink.load(std::memory_order_acquire)) {
        sink(prio, tag ? tag : "FlowFg", buf);
    } else {
        __android_log_print(prio, tag ? tag : "FlowFg", "%s", buf);
    }
    return n;
}

#define FB_LOGI(...) cyp_flowfg_log(ANDROID_LOG_INFO, "FlowFgBridge", __VA_ARGS__)
#define FB_LOGE(...) cyp_flowfg_log(ANDROID_LOG_ERROR, "FlowFgBridge", __VA_ARGS__)

namespace {

const char *engine_name(int e) { return e == FFGB_WFG ? "WFG" : e == FFGB_WINFG ? "Win-FG" : "none"; }

// All of it on the host's presenting thread (lsfg_host.cpp), so no lock: ffgb_reason / ffgb_failed may be read from
// another thread for a status line, and a torn line there is harmless. One line per engine (index FFGB_*).
char g_reason[3][240] = {"", "WFG: not started", "Win-FG: not started"};
bool g_failed[3] = {false, false, false};
int g_up = FFGB_NONE;
std::unique_ptr<wfg::Engine> g_wfg;
std::unique_ptr<winfg::Engine> g_winfg;
VkTable g_table{};
VkDevice g_table_dev = VK_NULL_HANDLE;   // the device g_table was filled for
uint32_t g_w = 0, g_h = 0;               // the size and format the engine that is up was prepared for
VkFormat g_fmt = VK_FORMAT_UNDEFINED;
uint32_t g_generations = 0;              // of the last ffgb_process (Win-FG spaces its frames by the count)

void set_reason(int engine, const char *fmt, ...) __attribute__((format(printf, 2, 3)));
void set_reason(int engine, const char *fmt, ...) {
    if (engine < 1 || engine > 2) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(g_reason[engine], sizeof g_reason[engine], fmt, ap);
    va_end(ap);
}

void fail(int engine, const char *why) {
    g_failed[engine] = true;
    set_reason(engine, "%s: %s", engine_name(engine), why);
    FB_LOGE("%s", g_reason[engine]);
}

bool fill_table(PFN_vkGetInstanceProcAddr gipa, VkInstance inst, VkDevice dev) {
    if (g_table_dev == dev) return true;
    VkTable t{};
#define FFG_INST(n) t.n = (PFN_vk##n)gipa(inst, "vk" #n);
    FFG_INSTANCE_FUNCS(FFG_INST)
#undef FFG_INST
    if (!t.GetDeviceProcAddr) return false;
#define FFG_DEV(n) t.n = (PFN_vk##n)t.GetDeviceProcAddr(dev, "vk" #n);
    FFG_DEVICE_FUNCS(FFG_DEV)
#undef FFG_DEV
    bool ok = true;
#define FFG_CHECK(n)                                                                                                   \
    if (!t.n) {                                                                                                        \
        FB_LOGE("vk" #n " did not resolve");                                                                           \
        ok = false;                                                                                                    \
    }
    FFG_INSTANCE_FUNCS(FFG_CHECK)
    FFG_DEVICE_FUNCS(FFG_CHECK)
#undef FFG_CHECK
    if (!ok) return false;
    g_table = t;
    g_table_dev = dev;
    return true;
}

void destroy_up() {
    if (g_up != FFGB_NONE) FB_LOGI("%s: engine destroyed", engine_name(g_up));
    g_wfg.reset();     // (its destructor waits for the device and destroys the chain)
    g_winfg.reset();   // (ditto: the input ring, the pipelines, the scratch sets)
    g_up = FFGB_NONE;
    g_w = g_h = 0;
    g_fmt = VK_FORMAT_UNDEFINED;
    g_generations = 0;
}

}  // namespace

extern "C" {

void ffgb_set_log(ffgb_log_fn fn) { g_log_sink.store(fn, std::memory_order_release); }

int ffgb_init(int engine, PFN_vkGetInstanceProcAddr gipa, VkInstance inst, VkPhysicalDevice pd, VkDevice dev) {
    if (engine != FFGB_WFG && engine != FFGB_WINFG) return 0;
    if (g_up == engine) return 1;
    if (g_failed[engine]) return 0;
    if (g_up != FFGB_NONE) destroy_up();
    if (!gipa) {
        fail(engine, "no vkGetInstanceProcAddr");
        return 0;
    }
    if (!fill_table(gipa, inst, dev)) {
        fail(engine, "a Vulkan function the engine needs did not resolve (see the log)");
        return 0;
    }
    if (engine == FFGB_WFG) {
        auto e = std::make_unique<wfg::Engine>();
        if (!e->init(g_table, pd, dev)) {
            fail(engine, "the engine could not be created (vkr_dis_create, see the log)");
            return 0;
        }
        g_wfg = std::move(e);
    } else {
        // R32_SFLOAT linear filtering is optional (framegen.hpp g_r32fLinear): Mesa Turnip on the Adreno 825 lacks it.
        VkFormatProperties fp{};
        g_table.GetPhysicalDeviceFormatProperties(pd, VK_FORMAT_R32_SFLOAT, &fp);
        winfg::g_r32fLinear = (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
        auto e = std::make_unique<winfg::Engine>();
        if (!e->init(g_table, pd, dev, /*queueFamily=*/0, /*queue=*/VK_NULL_HANDLE)) {   // (both only logged there)
            fail(engine, "the engine could not be created (FrameGen::init, see the log)");
            return 0;
        }
        g_winfg = std::move(e);
    }
    g_up = engine;
    set_reason(engine, "%s ready", engine_name(engine));
    FB_LOGI("%s: engine up (R32_SFLOAT linear filter: %s)", engine_name(engine),
            engine == FFGB_WINFG ? (winfg::g_r32fLinear ? "yes" : "no, nearest") : "n/a");
    return 1;
}

int ffgb_engine(void) { return g_up; }

int ffgb_failed(int engine) { return engine >= 0 && engine < 3 && g_failed[engine] ? 1 : 0; }

const char *ffgb_reason(int engine) { return engine >= 1 && engine <= 2 ? g_reason[engine] : "no such engine"; }

int ffgb_prepare(uint32_t w, uint32_t h, VkFormat fmt, uint32_t multiplier, float refresh_hz, int performance) {
    if (multiplier < 2) multiplier = 2;
    const bool resized = w != g_w || h != g_h || fmt != g_fmt;
    bool ok = false;
    if (g_up == FFGB_WFG && g_wfg) {
        // WinNative's Fast / Balance flow resolution; its own pacer plans up to the display rate (target 0).
        g_wfg->configure(performance ? wfg::kMinSideFast : wfg::kMinSideBalance, /*targetFps=*/0, refresh_hz);
        ok = g_wfg->prepare(w, h, fmt);   // (waits for the device itself before a rebuild)
        if (!ok && g_wfg->unavailable()) {
            char why[160];
            snprintf(why, sizeof why, "the chain could not be built at %ux%u (VkFormat %d)", w, h, (int)fmt);
            fail(FFGB_WFG, why);
        }
    } else if (g_up == FFGB_WINFG && g_winfg) {
        // Engine::prepare rebuilds the chain's images without waiting (Bannerlator waits in its compositor): pending
        // command buffers of the game still sample them. (The caller holds the queue lock.)
        if (resized && g_w != 0) g_table.DeviceWaitIdle(g_table_dev);
        // model 4 (bidirectional + occlusion, upstream's default); preset 2 Performance / 1 Balanced (flow solved down
        // to 1/8 / 1/4 resolution); flow scale 1 (the vectors' full length).
        g_winfg->configure(multiplier, /*model=*/4, performance ? 2 : 1, /*flowScale=*/1.0f);
        ok = g_winfg->prepare(w, h, fmt);
        if (!ok && g_winfg->unavailable()) {
            char why[160];
            snprintf(why, sizeof why, "the chain could not be built at %ux%u (VkFormat %d)", w, h, (int)fmt);
            fail(FFGB_WINFG, why);
        }
    }
    if (!ok) return 0;
    g_w = w;
    g_h = h;
    g_fmt = fmt;
    set_reason(g_up, "%s ready (%ux%u, %s)", engine_name(g_up), w, h, performance ? "performance" : "quality");
    return 1;
}

uint32_t ffgb_plan(uint32_t capacity, uint64_t source_frames) {
    if (g_up == FFGB_WFG && g_wfg && g_wfg->valid()) return g_wfg->plan(capacity, source_frames);
    if (g_up == FFGB_WINFG && g_winfg && g_winfg->valid()) return g_winfg->plan(capacity);
    return 0;
}

void ffgb_process(VkCommandBuffer cb, VkImage src, uint32_t w, uint32_t h, uint32_t generations) {
    g_generations = generations;
    if (g_up == FFGB_WFG && g_wfg && g_wfg->valid()) {
        g_wfg->process(cb, src, w, h, generations);
    } else if (g_up == FFGB_WINFG && g_winfg && g_winfg->valid()) {
        g_winfg->process(cb, src, w, h, generations);
    }
}

void ffgb_generate(VkCommandBuffer cb, uint32_t g, uint32_t target_index, VkImage target, VkImageView target_view,
                   uint32_t w, uint32_t h) {
    if (g_up == FFGB_WFG && g_wfg && g_wfg->valid()) {
        g_wfg->generateInto(cb, g, target_index, target, target_view, w, h);
    } else if (g_up == FFGB_WINFG && g_winfg && g_winfg->valid()) {
        g_winfg->generateInto(cb, g, g_generations ? g_generations : 1, target, target_view, w, h);
    }
}

void ffgb_reset(void) {
    if (g_wfg) {
        g_wfg->reset();
        g_wfg->forgetTargets();
    }
    if (g_winfg) g_winfg->reset();
}

void ffgb_destroy(void) { destroy_up(); }

}  // extern "C"
