#include "perf_hint.hpp"

#include <dirent.h>
#include <dlfcn.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "../../core/logger.hpp"

namespace cyport::gfx::vk::perf_hint {
namespace {

constexpr const char* kTag = "CYP_ADPF";
constexpr int64_t kGapNs = 250'000'000;          // longer between presents: loading / background, start again
constexpr int64_t kRescanNs = 10'000'000'000;    // the game starts and ends threads: look at the thread list again
constexpr int64_t kLogNs = 10'000'000'000;
constexpr double kTargetScale = 0.9;             // the CPU part should end a little before the GPU's
constexpr int64_t kMinTargetNs = 4'000'000, kMaxTargetNs = 200'000'000;
constexpr int64_t kMinActualNs = 100'000;

// android/performance_hint.h (libandroid): API 33 unless noted.
using GetManagerFn = void* (*)();
using CreateSessionFn = void* (*)(void*, const int32_t*, size_t, int64_t);
using UpdateTargetFn = int (*)(void*, int64_t);
using ReportFn = int (*)(void*, int64_t);
using CloseFn = void (*)(void*);
using RateFn = int64_t (*)(void*);
using SetThreadsFn = int (*)(void*, const int32_t*, size_t);  // API 34
using PreferEfficiencyFn = int (*)(void*, bool);              // API 35

struct Api {
    GetManagerFn get_manager = nullptr;
    CreateSessionFn create = nullptr;
    UpdateTargetFn update_target = nullptr;
    ReportFn report = nullptr;
    CloseFn close = nullptr;
    RateFn rate = nullptr;
    SetThreadsFn set_threads = nullptr;
    PreferEfficiencyFn prefer_efficiency = nullptr;
};

std::atomic<bool> g_on{false};
std::atomic<bool> g_efficient{false};
std::atomic<int64_t> g_wait_ns{0};

// on_present state: one caller at a time (the present statistics lock).
Api g_api;
bool g_failed = false;
void* g_mgr = nullptr;
void* g_session = nullptr;
std::vector<int32_t> g_tids;
int64_t g_last_ns = 0, g_rescan_ns = 0, g_log_ns = 0;
uint64_t g_busy_last = 0;
double g_gpu_ema = 0.0;
int64_t g_target_ns = 0;
struct Window {
    uint64_t frames = 0, report_errors = 0, target_updates = 0;
    int last_error = 0;
    double actual_sum = 0, actual_max = 0, gpu_sum = 0, wait_sum = 0, target_sum = 0;
} g_win;

std::string thread_comm(int tid) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%d/comm", tid);
    std::string name;
    if (FILE* f = std::fopen(path, "re")) {
        char b[64] = {};
        if (std::fgets(b, sizeof(b), f)) name = b;
        std::fclose(f);
    }
    while (!name.empty() && (name.back() == '\n' || name.back() == ' ')) name.pop_back();
    return name;
}

// The game's frame threads: its job workers (redDispatcher*), its GameThread*s and the committing thread.
std::vector<int32_t> scan_threads(int32_t self, uint32_t* workers, uint32_t* game_threads) {
    std::vector<int32_t> out;
    *workers = *game_threads = 0;
    if (DIR* d = opendir("/proc/self/task")) {
        while (const dirent* e = readdir(d)) {
            if (e->d_name[0] < '0' || e->d_name[0] > '9') continue;
            const int tid = std::atoi(e->d_name);
            const std::string n = thread_comm(tid);
            if (n.rfind("redDispatcher", 0) == 0) {
                ++*workers;
                out.push_back(tid);
            } else if (n.rfind("GameThread", 0) == 0) {
                ++*game_threads;
                out.push_back(tid);
            }
        }
        closedir(d);
    }
    if (self > 0 && std::find(out.begin(), out.end(), self) == out.end()) out.push_back(self);
    std::sort(out.begin(), out.end());
    return out;
}

bool load_api() {
    void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        CYP_LOGW(kTag, "ADPF (P1): dlopen(libandroid.so) failed: %s; no performance hint session", dlerror());
        return false;
    }
    auto sym = [lib](const char* n) { return dlsym(lib, n); };
    g_api.get_manager = reinterpret_cast<GetManagerFn>(sym("APerformanceHint_getManager"));
    g_api.create = reinterpret_cast<CreateSessionFn>(sym("APerformanceHint_createSession"));
    g_api.update_target = reinterpret_cast<UpdateTargetFn>(sym("APerformanceHint_updateTargetWorkDuration"));
    g_api.report = reinterpret_cast<ReportFn>(sym("APerformanceHint_reportActualWorkDuration"));
    g_api.close = reinterpret_cast<CloseFn>(sym("APerformanceHint_closeSession"));
    g_api.rate = reinterpret_cast<RateFn>(sym("APerformanceHint_getPreferredUpdateRateNanos"));
    g_api.set_threads = reinterpret_cast<SetThreadsFn>(sym("APerformanceHint_setThreads"));
    g_api.prefer_efficiency = reinterpret_cast<PreferEfficiencyFn>(sym("APerformanceHint_setPreferPowerEfficiency"));
    if (!g_api.get_manager || !g_api.create || !g_api.update_target || !g_api.report || !g_api.close) {
        CYP_LOGW(kTag, "ADPF (P1): libandroid has no APerformanceHint API (getManager %p createSession %p); no session",
                 reinterpret_cast<void*>(g_api.get_manager), reinterpret_cast<void*>(g_api.create));
        return false;
    }
    return true;
}

bool create_session(int64_t now, int64_t target) {
    if (!g_mgr) {
        if (!load_api()) return false;
        g_mgr = g_api.get_manager();
        if (!g_mgr) {
            CYP_LOGW(kTag, "ADPF (P1): APerformanceHint_getManager returned null; no session");
            return false;
        }
    }
    uint32_t workers = 0, game_threads = 0;
    g_tids = scan_threads(static_cast<int32_t>(gettid()), &workers, &game_threads);
    g_session = g_api.create(g_mgr, g_tids.data(), g_tids.size(), target);
    if (!g_session) {
        CYP_LOGW(kTag, "ADPF (P1): APerformanceHint_createSession(%zu threads, target %.1f ms) failed (errno %d %s): the "
                 "device offers no hint sessions", g_tids.size(), static_cast<double>(target) / 1e6, errno,
                 std::strerror(errno));
        return false;
    }
    int eff = -1;
    const bool efficient = g_efficient.load(std::memory_order_relaxed);
    if (g_api.prefer_efficiency) eff = g_api.prefer_efficiency(g_session, efficient);
    const int64_t rate = g_api.rate ? g_api.rate(g_mgr) : -1;
    CYP_LOGI(kTag, "ADPF (P1): hint session on %zu threads (%u redDispatcher, %u GameThread, committing thread %d), "
             "target %.1f ms, preferred update rate %.1f ms, prefer power efficiency %s (%s)", g_tids.size(), workers,
             game_threads, static_cast<int>(gettid()), static_cast<double>(target) / 1e6,
             static_cast<double>(rate) / 1e6, efficient ? "on" : "off",
             !g_api.prefer_efficiency ? "API 35 call missing" : eff == 0 ? "ok" : "failed");
    g_target_ns = target;
    g_rescan_ns = now;
    return true;
}

void rescan(int64_t now) {
    g_rescan_ns = now;
    uint32_t workers = 0, game_threads = 0;
    std::vector<int32_t> tids = scan_threads(static_cast<int32_t>(gettid()), &workers, &game_threads);
    if (tids == g_tids) return;
    if (g_api.set_threads) {
        const int r = g_api.set_threads(g_session, tids.data(), tids.size());
        if (r != 0) {
            CYP_LOGW(kTag, "ADPF (P1): APerformanceHint_setThreads(%zu threads) failed: %d; keeping %zu threads",
                     tids.size(), r, g_tids.size());
            return;
        }
    } else {
        g_api.close(g_session);
        g_session = g_api.create(g_mgr, tids.data(), tids.size(), g_target_ns);
        if (!g_session) {
            CYP_LOGW(kTag, "ADPF (P1): re-creating the hint session for %zu threads failed; ADPF off", tids.size());
            g_failed = true;
            return;
        }
    }
    CYP_LOGI(kTag, "ADPF (P1): session threads %zu -> %zu (%u redDispatcher, %u GameThread)", g_tids.size(),
             tids.size(), workers, game_threads);
    g_tids.swap(tids);
}

void log_window(int64_t now) {
    const double secs = static_cast<double>(now - g_log_ns) / 1e9;
    g_log_ns = now;
    if (g_win.frames == 0) return;
    const double n = static_cast<double>(g_win.frames);
    const float headroom = thermal_headroom();
    char hb[24] = "n/a";
    if (!std::isnan(headroom)) std::snprintf(hb, sizeof(hb), "%.2f", headroom);
    CYP_LOGI(kTag, "ADPF %.1fs (P1): %llu frames on %zu threads | GPU per frame avg %.1f ms, target avg %.1f ms "
             "(%llu updates) | reported CPU part avg %.1f max %.1f ms (frame period minus pacing waits avg %.1f ms) | "
             "report errors %llu (last %d) | thermal headroom %s", secs, static_cast<unsigned long long>(g_win.frames),
             g_tids.size(), g_win.gpu_sum / n, g_win.target_sum / n,
             static_cast<unsigned long long>(g_win.target_updates), g_win.actual_sum / n, g_win.actual_max,
             g_win.wait_sum / n, static_cast<unsigned long long>(g_win.report_errors), g_win.last_error,
             hb);
    g_win = Window{};
}

}  // namespace

void configure(bool on, bool power_efficient) {
    const bool prev_on = g_on.load(std::memory_order_relaxed);
    const bool prev_eff = g_efficient.exchange(power_efficient, std::memory_order_relaxed);
    g_on.store(on, std::memory_order_relaxed);
    static std::atomic<bool> s_first{true};
    const bool first = s_first.exchange(false, std::memory_order_relaxed);
    if (!first && prev_on == on && (!on || prev_eff == power_efficient)) return;
    CYP_LOGI(kTag, "ADPF (P1): %s%s", on ? "on" : "off", on && power_efficient ? ", prefer power efficiency" : "");
}

void note_wait(int64_t ns) {
    if (ns > 0 && g_on.load(std::memory_order_relaxed)) g_wait_ns.fetch_add(ns, std::memory_order_relaxed);
}

void on_present(int64_t now_ns, uint64_t gpu_busy_total_ns) {
    // The setting changes while the game runs (configure from the UI thread); the session is only touched here.
    static bool s_applied_efficient = false;
    static bool s_state_logged = false;
    if (!s_state_logged) {
        // The launcher hands the setting over before the log file is open, so configure()'s own line is lost.
        s_state_logged = true;
        const bool on = g_on.load(std::memory_order_relaxed);
        CYP_LOGI(kTag, "ADPF (P1): %s at the first present (launcher / in-game setting)",
                 !on ? "off" : g_efficient.load(std::memory_order_relaxed) ? "on, prefer power efficiency" : "on");
    }
    if (!g_on.load(std::memory_order_relaxed)) {
        if (g_session) {
            if (now_ns - g_log_ns >= 1'000'000'000) log_window(now_ns);
            g_api.close(g_session);
            g_session = nullptr;
            CYP_LOGI(kTag, "ADPF (P1): hint session closed (switched off)");
        }
        g_last_ns = 0;
        g_log_ns = 0;
        g_failed = false;  // switching it on again tries again
        g_win = Window{};
        return;
    }
    if (g_failed) return;
    const bool efficient = g_efficient.load(std::memory_order_relaxed);
    if (g_session && efficient != s_applied_efficient) {
        const int eff = g_api.prefer_efficiency ? g_api.prefer_efficiency(g_session, efficient) : -1;
        CYP_LOGI(kTag, "ADPF (P1): prefer power efficiency %s (%s)", efficient ? "on" : "off",
                 !g_api.prefer_efficiency ? "API 35 call missing" : eff == 0 ? "ok" : "failed");
    }
    s_applied_efficient = efficient;
    const int64_t wait = g_wait_ns.exchange(0, std::memory_order_relaxed);
    if (g_last_ns == 0 || now_ns - g_last_ns > kGapNs) {
        g_last_ns = now_ns;
        g_busy_last = gpu_busy_total_ns;
        if (g_log_ns == 0) g_log_ns = now_ns;
        return;
    }
    const int64_t period = now_ns - g_last_ns;
    g_last_ns = now_ns;
    const int64_t gpu = static_cast<int64_t>(gpu_busy_total_ns - g_busy_last);
    g_busy_last = gpu_busy_total_ns;
    const int64_t actual = std::max<int64_t>(period - wait, kMinActualNs);
    g_gpu_ema = g_gpu_ema > 0.0 ? g_gpu_ema + (static_cast<double>(gpu) - g_gpu_ema) / 8.0 : static_cast<double>(gpu);
    const int64_t target = std::clamp<int64_t>(static_cast<int64_t>(g_gpu_ema * kTargetScale), kMinTargetNs,
                                               kMaxTargetNs);
    if (!g_session) {
        if (!create_session(now_ns, target)) {
            g_failed = true;
            return;
        }
    } else if (now_ns - g_rescan_ns >= kRescanNs) {
        rescan(now_ns);
        if (g_failed) return;
    }
    if (std::llabs(target - g_target_ns) * 10 > g_target_ns) {  // more than 10 % off
        if (g_api.update_target(g_session, target) == 0) {
            g_target_ns = target;
            ++g_win.target_updates;
        }
    }
    const int r = g_api.report(g_session, actual);
    if (r != 0) {
        ++g_win.report_errors;
        g_win.last_error = r;
    }
    ++g_win.frames;
    const double ams = static_cast<double>(actual) / 1e6;
    g_win.actual_sum += ams;
    g_win.actual_max = std::max(g_win.actual_max, ams);
    g_win.gpu_sum += static_cast<double>(gpu) / 1e6;
    g_win.wait_sum += static_cast<double>(wait) / 1e6;
    g_win.target_sum += static_cast<double>(g_target_ns) / 1e6;
    if (now_ns - g_log_ns >= kLogNs) log_window(now_ns);
}

float thermal_headroom() {
    using AcquireFn = void* (*)();
    using HeadroomFn = float (*)(void*, int);
    static std::mutex s_mtx;
    static bool s_init = false;
    static void* s_mgr = nullptr;
    static HeadroomFn s_fn = nullptr;
    static int64_t s_last_ns = 0;
    static float s_last = NAN;
    std::lock_guard lk(s_mtx);
    if (!s_init) {
        s_init = true;
        if (void* lib = dlopen("libandroid.so", RTLD_NOW | RTLD_LOCAL)) {
            auto acq = reinterpret_cast<AcquireFn>(dlsym(lib, "AThermal_acquireManager"));
            s_fn = reinterpret_cast<HeadroomFn>(dlsym(lib, "AThermal_getThermalHeadroom"));
            if (acq && s_fn) s_mgr = acq();
        }
    }
    if (!s_mgr || !s_fn) return NAN;
    const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    if (s_last_ns != 0 && now - s_last_ns < 1'000'000'000) return s_last;
    s_last_ns = now;
    s_last = s_fn(s_mgr, 10);
    return s_last;
}

}  // namespace cyport::gfx::vk::perf_hint
