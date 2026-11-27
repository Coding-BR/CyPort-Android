#include "lsfg_host.hpp"

#include <dlfcn.h>

#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>

#include "../../core/logger.hpp"
#include "../../core/thread_annotations.hpp"

namespace cyport::gfx::framegen {
namespace {

constexpr const char* kTag = "CYP_FG";
constexpr const char* kLsfgLib = "libcyp_lsfg.so";
constexpr const char* kFlowLib = "libcyp_flowfg.so";
constexpr uint32_t kNoEngine = 0xFFFFFFFFu;

// Mirrors runtime/third_party/lsfg/lsfg_bridge.h (the header itself is not included: this file is built against the
// runtime's Vulkan setup, the library against its own). Keep the two in step.
enum : int { kIdle = 0, kBuilding = 1, kCached = 2, kReady = 3, kNoDll = -1, kFailed = -2 };
using LogFn = void (*)(int prio, const char* tag, const char* msg);
struct LsfgApi {
    void (*set_log)(LogFn) = nullptr;
    void (*start)(const char* dll, const char* cache) = nullptr;
    int (*status)() = nullptr;
    const char* (*reason)() = nullptr;
    int (*init)(PFN_vkGetInstanceProcAddr, VkInstance, VkPhysicalDevice, VkDevice) = nullptr;
    int (*prepare)(uint32_t w, uint32_t h, VkFormat fmt, uint32_t multiplier, float hz, float flow, int perf) = nullptr;
    uint32_t (*plan)(uint32_t capacity, uint64_t source_frames) = nullptr;
    void (*process)(VkCommandBuffer, VkImage, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*generate)(VkCommandBuffer, uint32_t, uint32_t, VkImage, VkImageView, uint32_t, uint32_t) = nullptr;
    void (*reset)() = nullptr;
    void (*destroy)() = nullptr;
};
// Mirrors runtime/third_party/flowfg/flowfg_bridge.h. Its engine numbers (FFGB_WFG 1, FFGB_WINFG 2) are Engine's.
struct FlowApi {
    void (*set_log)(LogFn) = nullptr;
    int (*init)(int engine, PFN_vkGetInstanceProcAddr, VkInstance, VkPhysicalDevice, VkDevice) = nullptr;
    int (*engine)() = nullptr;
    int (*failed)(int engine) = nullptr;
    const char* (*reason)(int engine) = nullptr;
    int (*prepare)(uint32_t w, uint32_t h, VkFormat fmt, uint32_t multiplier, float hz, int perf) = nullptr;
    uint32_t (*plan)(uint32_t capacity, uint64_t source_frames) = nullptr;
    void (*process)(VkCommandBuffer, VkImage, uint32_t, uint32_t, uint32_t) = nullptr;
    void (*generate)(VkCommandBuffer, uint32_t, uint32_t, VkImage, VkImageView, uint32_t, uint32_t) = nullptr;
    void (*reset)() = nullptr;
    void (*destroy)() = nullptr;
};

LsfgApi g_lsfg;
FlowApi g_flow;
std::atomic<bool> g_lsfg_armed{false};  // a DLL was given and libcyp_lsfg.so is loaded
std::atomic<bool> g_flow_armed{false};  // libcyp_flowfg.so is loaded
std::mutex g_cfg_mtx;
std::string g_lsfg_error CYP_GUARDED_BY(g_cfg_mtx);  // why LSFG is not in use ("" = loaded or no DLL given)
std::string g_flow_error CYP_GUARDED_BY(g_cfg_mtx);  // why WFG / Win-FG are not in use ("" = loaded)
// Refresh rate of the display: the launcher's value at start, then whatever the display switches to while the game
// runs (set_display_hz from the activity; Android lowers or raises it on its own: log 204159 started at 120 Hz while
// SurfaceFlinger showed the game at 60 Hz, work/sf_dump_0176.txt).
std::atomic<float> g_display_hz{60.0f};
std::atomic<bool> g_display_hz_live{false};  // set_display_hz came first: configure() keeps its value

std::atomic<uint32_t> g_multiplier{0};
std::atomic<uint32_t> g_flow_percent{50};
std::atomic<bool> g_performance{true};
std::atomic<uint32_t> g_engine{kEngineLsfg};  // the player's choice

// Present-path state (presenting thread only).
uint32_t g_active = kNoEngine;  // the engine the present path drives (the old one is destroyed on a switch)
int g_logged_status = 99;
bool g_flow_logged_fail[3] = {false, false, false};
bool g_missing_logged = false;  // the selected engine's library is not loaded (logged once per selection)
uint64_t g_prepared_key = 0;
bool g_chain_ready = false;
bool g_running = false;  // frame generation was active for the previous frame
uint64_t g_source_frames = 0;
bool g_format_warned = false;

std::atomic<uint64_t> g_stat_frames{0};
std::atomic<uint64_t> g_stat_generated{0};
std::atomic<uint64_t> g_stat_left_out{0};

const char* name_of(uint32_t e) {
    switch (e) {
    case kEngineLsfg: return "LSFG";
    case kEngineWfg: return "WFG";
    case kEngineWinFg: return "Win-FG";
    default: return "none";
    }
}

// What the mode switch means for each engine (the log and the panel).
const char* mode_of(uint32_t e, bool perf) {
    switch (e) {
    case kEngineWfg: return perf ? "Fast flow (180 px)" : "Balance flow (252 px)";
    case kEngineWinFg: return perf ? "Performance preset" : "Balanced preset";
    default: return perf ? "performance chain" : "quality chain";
    }
}

// The engines' own lines (android/log.h priorities) into the runtime's log, under the engine's tag.
void engine_log(int prio, const char* tag, const char* msg) {
    char full_tag[48];
    std::snprintf(full_tag, sizeof(full_tag), "CYP_FG/%s", tag ? tag : "Lsfg");
    if (prio >= 6) {  // ANDROID_LOG_ERROR
        CYP_LOGE(full_tag, "%s", msg);
    } else if (prio == 5) {
        CYP_LOGW(full_tag, "%s", msg);
    } else if (prio == 4) {
        CYP_LOGI(full_tag, "%s", msg);
    } else {
        CYP_LOGD(full_tag, "%s", msg);
    }
}

template <typename T>
bool bind(void* lib, const char* lib_name, T& fn, const char* name) {
    fn = reinterpret_cast<T>(dlsym(lib, name));
    if (!fn) CYP_LOGE(kTag, "%s does not export %s", lib_name, name);
    return fn != nullptr;
}

void* open_lib(const char* name, std::string& error) {
    void* lib = dlopen(name, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        const char* err = dlerror();
        std::lock_guard lock(g_cfg_mtx);
        error = std::string("dlopen(") + name + ") failed: " + (err ? err : "?");
        CYP_LOGE(kTag, "Frame generation: %s", error.c_str());
    }
    return lib;
}

void configure_lsfg(const std::string& dll_path) {
    if (dll_path.empty()) {
        CYP_LOGI(kTag, "Frame generation: LSFG has no Lossless.dll (launcher, GRAPHICS tab): unavailable in this run");
        return;
    }
    void* lib = nullptr;
    {
        std::string err;
        lib = open_lib(kLsfgLib, err);
        if (!lib) {
            std::lock_guard lock(g_cfg_mtx);
            g_lsfg_error = err;
            return;
        }
    }
    LsfgApi api;
    const bool ok = bind(lib, kLsfgLib, api.set_log, "lsfgb_set_log") && bind(lib, kLsfgLib, api.start, "lsfgb_start") &&
                    bind(lib, kLsfgLib, api.status, "lsfgb_status") &&
                    bind(lib, kLsfgLib, api.reason, "lsfgb_reason") && bind(lib, kLsfgLib, api.init, "lsfgb_init") &&
                    bind(lib, kLsfgLib, api.prepare, "lsfgb_prepare") && bind(lib, kLsfgLib, api.plan, "lsfgb_plan") &&
                    bind(lib, kLsfgLib, api.process, "lsfgb_process") &&
                    bind(lib, kLsfgLib, api.generate, "lsfgb_generate") &&
                    bind(lib, kLsfgLib, api.reset, "lsfgb_reset") && bind(lib, kLsfgLib, api.destroy, "lsfgb_destroy");
    if (!ok) {
        std::lock_guard lock(g_cfg_mtx);
        g_lsfg_error = std::string(kLsfgLib) + " lacks a function of the bridge (see the log)";
        return;
    }
    g_lsfg = api;
    g_lsfg.set_log(&engine_log);
    // The translated shaders sit next to the DLL (the launcher deletes the cache when the DLL is replaced; the
    // library also rebuilds it when it is older than the DLL).
    const size_t slash = dll_path.find_last_of('/');
    const std::string cache = (slash == std::string::npos ? std::string(".") : dll_path.substr(0, slash)) +
                              "/shaders.cache";
    g_lsfg.start(dll_path.c_str(), cache.c_str());
    g_lsfg_armed.store(true, std::memory_order_release);
    CYP_LOGI(kTag, "Frame generation: LSFG from %s (shader cache %s); engine: %s", dll_path.c_str(), cache.c_str(),
             g_lsfg.reason());
}

void configure_flow() {
    std::string err;
    void* lib = open_lib(kFlowLib, err);
    if (!lib) {
        std::lock_guard lock(g_cfg_mtx);
        g_flow_error = err;
        return;
    }
    FlowApi api;
    const bool ok = bind(lib, kFlowLib, api.set_log, "ffgb_set_log") && bind(lib, kFlowLib, api.init, "ffgb_init") &&
                    bind(lib, kFlowLib, api.engine, "ffgb_engine") && bind(lib, kFlowLib, api.failed, "ffgb_failed") &&
                    bind(lib, kFlowLib, api.reason, "ffgb_reason") &&
                    bind(lib, kFlowLib, api.prepare, "ffgb_prepare") && bind(lib, kFlowLib, api.plan, "ffgb_plan") &&
                    bind(lib, kFlowLib, api.process, "ffgb_process") &&
                    bind(lib, kFlowLib, api.generate, "ffgb_generate") &&
                    bind(lib, kFlowLib, api.reset, "ffgb_reset") && bind(lib, kFlowLib, api.destroy, "ffgb_destroy");
    if (!ok) {
        std::lock_guard lock(g_cfg_mtx);
        g_flow_error = std::string(kFlowLib) + " lacks a function of the bridge (see the log)";
        return;
    }
    g_flow = api;
    g_flow.set_log(&engine_log);
    g_flow_armed.store(true, std::memory_order_release);
    CYP_LOGI(kTag, "Frame generation: WFG and Win-FG available (%s, shaders built in)", kFlowLib);
}

bool library_loaded(uint32_t e) {
    return e == kEngineLsfg ? g_lsfg_armed.load(std::memory_order_acquire)
                            : g_flow_armed.load(std::memory_order_acquire);
}

// The engine in use goes down (its chain, its pipelines) before another one comes up: two chains at 1080p would hold
// a few hundred MB between them. The game's command buffers may still be reading the old chain's images.
void switch_engine(vk::VkContext* vk, uint32_t to) {
    const uint32_t from = g_active;
    g_active = to;
    bool destroyed = false;
    const bool lsfg_up = from == kEngineLsfg && g_lsfg_armed.load(std::memory_order_acquire) && g_lsfg.status() == kReady;
    const bool flow_up = (from == kEngineWfg || from == kEngineWinFg) && g_flow_armed.load(std::memory_order_acquire) &&
                         g_flow.engine() != 0;
    if (lsfg_up || flow_up) {
        std::lock_guard qlock(vk->queue_mutex());
        vkDeviceWaitIdle(vk->device());
        if (lsfg_up) {
            g_lsfg.destroy();
        } else {
            g_flow.destroy();
        }
        destroyed = true;
    }
    g_prepared_key = 0;
    g_running = false;
    g_logged_status = 99;
    g_missing_logged = false;
    g_source_frames = 0;
    g_stat_frames.store(0, std::memory_order_relaxed);
    g_stat_generated.store(0, std::memory_order_relaxed);
    g_stat_left_out.store(0, std::memory_order_relaxed);
    if (from != kNoEngine) {
        CYP_LOGI(kTag, "Frame generation engine: %s -> %s%s", name_of(from), name_of(to),
                 destroyed ? " (the previous engine's chain destroyed after vkDeviceWaitIdle)" : "");
    }
}

void reset_active() {
    if (g_active == kEngineLsfg) {
        if (g_lsfg_armed.load(std::memory_order_acquire)) g_lsfg.reset();
    } else if (g_active != kNoEngine) {
        if (g_flow_armed.load(std::memory_order_acquire)) g_flow.reset();
    }
}

}  // namespace

void configure(const Config& cfg) {
    if (!g_display_hz_live.load(std::memory_order_acquire)) {
        g_display_hz.store(cfg.display_hz >= 24.0f && cfg.display_hz <= 480.0f ? cfg.display_hz : 60.0f,
                           std::memory_order_relaxed);
    }
    configure_lsfg(cfg.dll_path);
    if (cfg.flow_engines) configure_flow();
    if (!armed()) {
        CYP_LOGI(kTag, "Frame generation: no engine available in this run");
        return;
    }
    const uint32_t e = g_engine.load(std::memory_order_relaxed);
    CYP_LOGI(kTag, "Frame generation armed: engine %s%s, display %.1f Hz, multiplier x%u, flow %u%%, %s", name_of(e),
             library_loaded(e) ? "" : " (its library is not loaded: nothing is generated until another is chosen)",
             static_cast<double>(g_display_hz.load(std::memory_order_relaxed)), g_multiplier.load(),
             g_flow_percent.load(), mode_of(e, g_performance.load()));
}

void set_live(uint32_t multiplier, uint32_t flow_percent, bool performance, uint32_t engine) {
    if (multiplier != 2 && multiplier != 3) multiplier = 0;
    if (flow_percent < 25) flow_percent = 25;
    if (flow_percent > 100) flow_percent = 100;
    if (engine > kEngineWinFg) {
        CYP_LOGW(kTag, "Frame generation: unknown engine %u from the interface, LSFG used", engine);
        engine = kEngineLsfg;
    }
    const uint32_t pm = g_multiplier.exchange(multiplier, std::memory_order_relaxed);
    const uint32_t pf = g_flow_percent.exchange(flow_percent, std::memory_order_relaxed);
    const bool pp = g_performance.exchange(performance, std::memory_order_relaxed);
    const uint32_t pe = g_engine.exchange(engine, std::memory_order_relaxed);
    if (pm != multiplier || pf != flow_percent || pp != performance || pe != engine) {
        CYP_LOGI(kTag, "Frame generation settings: engine %s -> %s, multiplier x%u -> x%u, flow %u%% -> %u%%, %s -> %s%s",
                 name_of(pe), name_of(engine), pm, multiplier, pf, flow_percent, mode_of(pe, pp),
                 mode_of(engine, performance), armed() ? "" : " (not armed: no effect in this run)");
    }
}

bool armed() { return g_lsfg_armed.load(std::memory_order_acquire) || g_flow_armed.load(std::memory_order_acquire); }

bool wanted() {
    if (g_multiplier.load(std::memory_order_relaxed) < 2) return false;
    const uint32_t e = g_engine.load(std::memory_order_relaxed);
    if (!library_loaded(e)) return false;
    if (e == kEngineLsfg) {
        const int st = g_lsfg.status();
        return st != kFailed && st != kNoDll;
    }
    return g_flow.failed(static_cast<int>(e)) == 0;
}

const char* engine_name() { return name_of(g_engine.load(std::memory_order_relaxed)); }

std::string status_text() {
    const uint32_t e = g_engine.load(std::memory_order_relaxed);
    const uint32_t mult = g_multiplier.load(std::memory_order_relaxed);
    char buf[320];
    if (e == kEngineLsfg) {
        if (!g_lsfg_armed.load(std::memory_order_acquire)) {
            std::lock_guard lock(g_cfg_mtx);
            return g_lsfg_error.empty() ? "LSFG: Lossless.dll not set" : "! " + g_lsfg_error;
        }
        const int st = g_lsfg.status();
        switch (st) {
        case kBuilding:
            return "Translating the LSFG shaders from Lossless.dll…";
        case kCached:
            return mult < 2 ? "LSFG ready to start (off)" : "LSFG: starting the engine…";
        case kReady: {
            if (mult < 2) return "LSFG ready (off)";
            const Stats s = stats();
            std::snprintf(buf, sizeof(buf), "LSFG x%u running: %llu frames inserted over %llu game frames, %llu left out",
                          mult, static_cast<unsigned long long>(s.generated),
                          static_cast<unsigned long long>(s.game_frames), static_cast<unsigned long long>(s.left_out));
            return buf;
        }
        default:
            std::snprintf(buf, sizeof(buf), "! LSFG: %s", g_lsfg.reason());
            return buf;
        }
    }
    const char* name = name_of(e);
    if (!g_flow_armed.load(std::memory_order_acquire)) {
        std::lock_guard lock(g_cfg_mtx);
        return "! " + std::string(name) + ": " + (g_flow_error.empty() ? std::string(kFlowLib) + " not loaded" : g_flow_error);
    }
    if (g_flow.failed(static_cast<int>(e))) {
        std::snprintf(buf, sizeof(buf), "! %s", g_flow.reason(static_cast<int>(e)));
        return buf;
    }
    if (g_flow.engine() != static_cast<int>(e)) {
        std::snprintf(buf, sizeof(buf), mult < 2 ? "%s (off)" : "%s: starting the engine…", name);
        return buf;
    }
    if (mult < 2) {
        std::snprintf(buf, sizeof(buf), "%s ready (off)", name);
        return buf;
    }
    const Stats s = stats();
    // WFG's pacer (vkr_dis_plan) makes no frames from a game below ~20-24 fps or one near the display's rate.
    const bool wfg_idle = e == kEngineWfg && s.game_frames >= 120 && s.generated == 0;
    std::snprintf(buf, sizeof(buf), "%s x%u running: %llu frames inserted over %llu game frames, %llu left out%s", name,
                  mult, static_cast<unsigned long long>(s.generated), static_cast<unsigned long long>(s.game_frames),
                  static_cast<unsigned long long>(s.left_out),
                  wfg_idle ? " (WFG generates nothing below ~24 fps or near the display rate)" : "");
    return buf;
}

uint32_t begin_frame(vk::VkContext* vk, uint32_t w, uint32_t h, VkFormat fmt, uint32_t capacity,
                     uint32_t force_multiplier) {
    g_chain_ready = false;
    if (!vk || !armed()) return 0;
    const uint32_t engine = g_engine.load(std::memory_order_relaxed);
    if (engine != g_active) switch_engine(vk, engine);
    const uint32_t mult = force_multiplier == 2 || force_multiplier == 3 ? force_multiplier
                                                                         : g_multiplier.load(std::memory_order_relaxed);
    if (mult < 2) {
        if (g_running) {
            g_running = false;
            reset_active();
            CYP_LOGI(kTag, "Frame generation off");
        }
        return 0;
    }
    if (!library_loaded(engine)) {
        if (!g_missing_logged) {
            g_missing_logged = true;
            CYP_LOGW(kTag, "Frame generation: %s is chosen but its library is not loaded in this run (%s): nothing is "
                     "generated", name_of(engine), engine == kEngineLsfg ? "no Lossless.dll given" : kFlowLib);
        }
        return 0;
    }
    if (engine == kEngineLsfg) {
        int st = g_lsfg.status();
        if (st == kCached) {
            g_lsfg.init(vkGetInstanceProcAddr, vk->instance(), vk->physical_device(), vk->device());
            st = g_lsfg.status();
        }
        if (st != g_logged_status) {
            g_logged_status = st;
            if (st < 0) {
                CYP_LOGE(kTag, "Frame generation unavailable: LSFG %s", g_lsfg.reason());
            } else {
                CYP_LOGI(kTag, "Frame generation: LSFG %s", g_lsfg.reason());
            }
        }
        if (st != kReady) return 0;
    } else if (g_flow.engine() != static_cast<int>(engine)) {
        if (g_flow.failed(static_cast<int>(engine))) return 0;  // (logged when it failed)
        // The engine's pipelines (its shaders are built in): tens of milliseconds, once.
        const int ok = g_flow.init(static_cast<int>(engine), vkGetInstanceProcAddr, vk->instance(), vk->physical_device(),
                                   vk->device());
        if (!ok) {
            if (!g_flow_logged_fail[engine]) {
                g_flow_logged_fail[engine] = true;
                CYP_LOGE(kTag, "Frame generation unavailable: %s", g_flow.reason(static_cast<int>(engine)));
            }
            return 0;
        }
        CYP_LOGI(kTag, "Frame generation: %s engine up", name_of(engine));
    }
    if (fmt != VK_FORMAT_R8G8B8A8_UNORM && fmt != VK_FORMAT_B8G8R8A8_UNORM) {
        if (!g_format_warned) {
            g_format_warned = true;
            CYP_LOGW(kTag, "Frame generation: the game's frame has VkFormat %d (the engines take 8-bit RGBA / BGRA "
                     "UNORM only): presented without generation", static_cast<int>(fmt));
        }
        return 0;
    }
    const uint32_t flow = g_flow_percent.load(std::memory_order_relaxed);
    const bool perf = g_performance.load(std::memory_order_relaxed);
    // A new display rate is part of the key: the engines' pacers plan against it (one chain rebuild per switch). The
    // engine is not: a switch resets the key (switch_engine).
    const float hz_now = g_display_hz.load(std::memory_order_relaxed);
    const uint64_t key = static_cast<uint64_t>(w) | (static_cast<uint64_t>(h) << 16) |
                         (static_cast<uint64_t>(fmt & 0xFF) << 32) | (static_cast<uint64_t>(mult) << 40) |
                         (static_cast<uint64_t>(flow) << 44) | (static_cast<uint64_t>(perf ? 1 : 0) << 52) |
                         (static_cast<uint64_t>(static_cast<uint32_t>(hz_now + 0.5f) & 0x3FF) << 53);
    if (key != g_prepared_key) {
        // A new size or setting rebuilds the chain's images after vkDeviceWaitIdle (inside the bridge's prepare): no
        // other thread may use the queue meanwhile.
        int ok = 0;
        {
            std::lock_guard qlock(vk->queue_mutex());
            ok = engine == kEngineLsfg
                     ? g_lsfg.prepare(w, h, fmt, mult, hz_now, static_cast<float>(flow) / 100.0f, perf ? 1 : 0)
                     : g_flow.prepare(w, h, fmt, mult, hz_now, perf ? 1 : 0);
        }
        if (!ok) {
            g_prepared_key = 0;
            if (engine == kEngineLsfg) {
                if (g_lsfg.status() != g_logged_status) {
                    g_logged_status = g_lsfg.status();
                    CYP_LOGE(kTag, "Frame generation unavailable: LSFG %s", g_lsfg.reason());
                }
            } else if (!g_flow_logged_fail[engine]) {
                g_flow_logged_fail[engine] = true;
                CYP_LOGE(kTag, "Frame generation unavailable: %s", g_flow.reason(static_cast<int>(engine)));
            }
            return 0;
        }
        g_prepared_key = key;
        g_source_frames = 0;
        if (engine == kEngineLsfg) {
            CYP_LOGI(kTag, "Frame generation: LSFG chain for %ux%u (VkFormat %d), x%u, flow %u%%, %s, display %.1f Hz",
                     w, h, static_cast<int>(fmt), mult, flow, mode_of(engine, perf), static_cast<double>(hz_now));
        } else {
            CYP_LOGI(kTag, "Frame generation: %s chain for %ux%u (VkFormat %d), x%u, %s, display %.1f Hz",
                     name_of(engine), w, h, static_cast<int>(fmt), mult, mode_of(engine, perf),
                     static_cast<double>(hz_now));
        }
    }
    if (!g_running) {
        g_running = true;
        reset_active();  // a chain that comes back starts with an empty history
        CYP_LOGI(kTag, "Frame generation on: %s x%u", name_of(engine), mult);
    }
    g_chain_ready = true;
    const uint32_t want = mult - 1 < capacity ? mult - 1 : capacity;
    // 0 while the engine's history and pacer fill (the first frames after a start, a resize or a pause).
    ++g_source_frames;
    return engine == kEngineLsfg ? g_lsfg.plan(want, g_source_frames) : g_flow.plan(want, g_source_frames);
}

bool chain_ready() { return g_chain_ready; }

int64_t display_period_ns() {
    return static_cast<int64_t>(1e9 / static_cast<double>(g_display_hz.load(std::memory_order_relaxed)));
}

float display_hz() { return g_display_hz.load(std::memory_order_relaxed); }

bool set_display_hz(float hz) {
    if (!(hz >= 24.0f && hz <= 480.0f)) {
        CYP_LOGW(kTag, "Display refresh rate %.2f Hz from the activity ignored (outside 24..480)", static_cast<double>(hz));
        return false;
    }
    g_display_hz_live.store(true, std::memory_order_release);
    const float prev = g_display_hz.exchange(hz, std::memory_order_relaxed);
    if (std::fabs(prev - hz) < 0.05f) return false;
    CYP_LOGI(kTag, "Display refresh rate: %.2f -> %.2f Hz (refresh %.2f ms); frame pacing follows it",
             static_cast<double>(prev), static_cast<double>(hz), 1000.0 / static_cast<double>(hz));
    return true;
}

void process(VkCommandBuffer cmd, VkImage src, uint32_t w, uint32_t h, uint32_t generations) {
    if (!g_chain_ready) return;
    if (g_active == kEngineLsfg) {
        g_lsfg.process(cmd, src, w, h, generations);
    } else {
        g_flow.process(cmd, src, w, h, generations);
    }
}

void generate(VkCommandBuffer cmd, uint32_t g, uint32_t target_index, VkImage target, VkImageView target_view,
              uint32_t w, uint32_t h) {
    if (!g_chain_ready) return;
    if (g_active == kEngineLsfg) {
        g_lsfg.generate(cmd, g, target_index, target, target_view, w, h);
    } else {
        g_flow.generate(cmd, g, target_index, target, target_view, w, h);
    }
}

void reset_history() {
    if (g_running) reset_active();
}

void forget_targets() {
    // lsfgb_reset / ffgb_reset also drop the views the engines bound for their targets.
    if (g_lsfg_armed.load(std::memory_order_acquire)) g_lsfg.reset();
    if (g_flow_armed.load(std::memory_order_acquire)) g_flow.reset();
}

void note_frame(uint32_t generated, uint32_t left_out) {
    g_stat_frames.fetch_add(1, std::memory_order_relaxed);
    if (generated) g_stat_generated.fetch_add(generated, std::memory_order_relaxed);
    if (left_out) g_stat_left_out.fetch_add(left_out, std::memory_order_relaxed);
}

Stats stats() {
    Stats s;
    s.game_frames = g_stat_frames.load(std::memory_order_relaxed);
    s.generated = g_stat_generated.load(std::memory_order_relaxed);
    s.left_out = g_stat_left_out.load(std::memory_order_relaxed);
    return s;
}

}  // namespace cyport::gfx::framegen
