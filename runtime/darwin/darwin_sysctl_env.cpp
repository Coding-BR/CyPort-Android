#include "darwin_abi.hpp"
#include "thread_policy.hpp"

#include <dlfcn.h>
#include <pwd.h>
#include <sys/epoll.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "../core/device_info.hpp"
#include "../core/logger.hpp"
#include "../loader/dyld_compat.hpp"

namespace cyport::darwin {
namespace {

constexpr const char* kTag = "CYP_SYS";

loader::DyldRuntime* g_dyld = nullptr;
std::string g_exe_path;

// Darwin CTL_* constants
constexpr int kCtlKern = 1;
constexpr int kCtlHw = 6;
constexpr int kKernOsrelease = 2;
constexpr int kKernHostname = 10;
constexpr int kHwMachine = 1;
constexpr int kHwModel = 2;
constexpr int kHwNcpu = 3;
constexpr int kHwPagesize = 7;
constexpr int kHwMemsize = 24;
constexpr int kHwAvailcpu = 25;

// The CPU count the game is told (audit D4c, thread_policy.hpp): every key below answers reported_cpu_count(), so an
// override is the same number wherever the game (or Bink, which reads hw.ncpu) looks. The game's binary names
// hw.ncpu, hw.physicalcpu, sysconf and NSProcessInfo processorCount / activeProcessorCount; it calls sysconf(58)
// most (~15 times per start) and hw.ncpu once. No hw.perflevel* key is in the binary (checked 2026-12-01), so the
// per-core-class keys stay unanswered (and are logged as unhandled if something asks). The first answer is logged.
int32_t cpu_count_answer(const char* via) {
    const int n = reported_cpu_count();
    static std::atomic<bool> s_logged{false};
    if (!s_logged.exchange(true, std::memory_order_relaxed)) {
        CYP_LOGI(kTag, "CPU count told to the game: %d (%s; %ld online, %d usable by this process) - first asked "
                 "through %s", n, reported_cpu_count_is_override() ? "launcher experiment override" : "the cores this "
                 "process may use", sysconf(_SC_NPROCESSORS_ONLN), device::usable_cpu_count(), via);
    }
    return static_cast<int32_t>(n);
}

int write_sysctl_str(void* oldp, size_t* oldlenp, const char* val) {
    if (!oldlenp) return -1;
    size_t need = std::strlen(val) + 1;
    if (!oldp) {
        *oldlenp = need;
        return 0;
    }
    size_t copy_len = (*oldlenp < need) ? *oldlenp : need;
    std::memcpy(oldp, val, copy_len);
    *oldlenp = need;
    return (*oldlenp > copy_len) ? -1 : 0;
}

template <typename T>
int write_sysctl_val(void* oldp, size_t* oldlenp, T val) {
    if (!oldlenp) return -1;
    if (!oldp) {
        *oldlenp = sizeof(T);
        return 0;
    }
    if (*oldlenp < sizeof(T)) {
        *oldlenp = sizeof(T);
        return -1;
    }
    std::memcpy(oldp, &val, sizeof(T));
    *oldlenp = sizeof(T);
    return 0;
}

// Launcher setting "memory the game sees" (darwin_set_reported_memory), 0 = the device's real RAM. The engine
// sizes its pools from the machine's memory (it reads hw.memsize several times at start and carries FakeRAM /
// FakeGPUVRAM test overrides for exactly that): a smaller number is how its consumption is brought down.
std::atomic<uint64_t> g_reported_mem_bytes{0};

uint64_t get_safe_memsize_bytes() {
    if (const uint64_t forced = g_reported_mem_bytes.load(std::memory_order_relaxed)) return forced;
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        // The device's RAM as the kernel manages it (a little under the advertised size: ~11.2 GiB on a 12 GB phone).
        return static_cast<uint64_t>(si.totalram) * si.mem_unit;
    }
    return 8ULL * 1024 * 1024 * 1024;
}

}  // namespace

extern "C" void darwin_set_reported_memory(uint64_t bytes) {
    g_reported_mem_bytes.store(bytes, std::memory_order_relaxed);
    struct sysinfo si{};
    const uint64_t real = sysinfo(&si) == 0 ? static_cast<uint64_t>(si.totalram) * si.mem_unit : 0;
    if (bytes) {
        CYP_LOGI(kTag, "Memory reported to the game: %llu MiB (hw.memsize, NSProcessInfo.physicalMemory); the device "
                 "has %llu MiB", static_cast<unsigned long long>(bytes >> 20), static_cast<unsigned long long>(real >> 20));
    } else {
        CYP_LOGI(kTag, "Memory reported to the game: the device's own %llu MiB (hw.memsize)",
                 static_cast<unsigned long long>(real >> 20));
    }
}

extern "C" uint64_t darwin_reported_memory_override() { return g_reported_mem_bytes.load(std::memory_order_relaxed); }

void init_darwin_sys_context(loader::DyldRuntime* dyld, const std::string& exe_path) {
    g_dyld = dyld;
    g_exe_path = exe_path;
}

extern "C" int darwin_sysctlbyname(
    const char* name,
    void* oldp,
    size_t* oldlenp,
    const void* /*newp*/,
    size_t /*newlen*/) {
    if (!name || !oldlenp) {
        *darwin_errno_ptr() = kDarwinEINVAL;
        return -1;
    }
    CYP_LOGI(kTag, "sysctlbyname('%s')", name);
    std::string k(name);
    if (k == "hw.ncpu" || k == "hw.physicalcpu" || k == "hw.physicalcpu_max" ||
        k == "hw.logicalcpu" || k == "hw.logicalcpu_max" || k == "hw.activecpu") {
        return write_sysctl_val<int32_t>(oldp, oldlenp, cpu_count_answer(name));
    }
    if (k == "hw.memsize") {
        // The launcher sets the override before the log file exists, so the answer is logged here, once.
        const uint64_t bytes = get_safe_memsize_bytes();
        static std::atomic<bool> s_logged{false};
        if (!s_logged.exchange(true, std::memory_order_relaxed)) {
            CYP_LOGI(kTag, "hw.memsize -> %llu MiB (%s)", static_cast<unsigned long long>(bytes >> 20),
                     g_reported_mem_bytes.load(std::memory_order_relaxed) ? "the launcher's \"memory for the game\" setting"
                                                                           : "the device's own RAM");
        }
        return write_sysctl_val<uint64_t>(oldp, oldlenp, bytes);
    }
    if (k == "hw.tbfrequency") {
        // Ticks per second of mach_absolute_time(). Ours counts nanoseconds and mach_timebase_info() reports 1/1
        // (darwin_threads.cpp), so the timebase runs at 1 GHz; 24 MHz (Apple silicon's counter) would make a
        // tick-to-time conversion from this key ~41x off from the one through mach_timebase_info().
        return write_sysctl_val<uint64_t>(oldp, oldlenp, 1000000000ULL);
    }
    if (k == "hw.pagesize" || k == "vm.pagesize") {
        return write_sysctl_val<int32_t>(oldp, oldlenp, static_cast<int32_t>(getpagesize()));
    }
    if (k == "hw.cachelinesize") {
        return write_sysctl_val<int64_t>(oldp, oldlenp, 64);
    }
    if (k == "hw.l1icachesize" || k == "hw.l1dcachesize") {
        return write_sysctl_val<int64_t>(oldp, oldlenp, 64 * 1024);
    }
    if (k == "hw.l2cachesize") {
        return write_sysctl_val<int64_t>(oldp, oldlenp, 4 * 1024 * 1024);
    }
    if (k == "hw.machine") {
        return write_sysctl_str(oldp, oldlenp, "arm64");
    }
    if (k == "hw.model") {
        return write_sysctl_str(oldp, oldlenp, "Mac14,2");
    }
    if (k == "machdep.cpu.brand_string") {
        // An Apple chip name the game knows, with the phone's own SoC after it (the launcher's name for it, else ro.soc.*;
        // device_info.cpp). The launcher passes the name before the game starts.
        static const std::string s_brand = "Apple M2 (CyPort-Android " + device::soc_brand() + ")";
        return write_sysctl_str(oldp, oldlenp, s_brand.c_str());
    }
    if (k == "kern.ostype") {
        return write_sysctl_str(oldp, oldlenp, "Darwin");
    }
    if (k == "kern.osrelease") {
        return write_sysctl_str(oldp, oldlenp, "24.5.0");
    }
    if (k == "kern.osversion") {
        return write_sysctl_str(oldp, oldlenp, "24F74");
    }
    if (k == "kern.osproductversion") {
        return write_sysctl_str(oldp, oldlenp, "15.5");
    }
    if (k == "kern.version") {
        return write_sysctl_str(oldp, oldlenp, "Darwin Kernel Version 24.5.0: Thu Apr 17 11:00:00 PDT 2025; root:xnu-11417.121.6~2/RELEASE_ARM64_T8132");
    }
    if (k == "hw.optional.arm64" || k == "hw.optional.neon" || k == "hw.optional.AdvSIMD") {
        return write_sysctl_val<int32_t>(oldp, oldlenp, 1);
    }

    CYP_LOGW(kTag, "Unhandled sysctlbyname key: %s", name);
    *darwin_errno_ptr() = kDarwinENOENT;
    return -1;
}

extern "C" int darwin_sysctl(
    const int* name,
    unsigned int namelen,
    void* oldp,
    size_t* oldlenp,
    const void* /*newp*/,
    size_t /*newlen*/) {
    if (!name || namelen < 2 || !oldlenp) {
        *darwin_errno_ptr() = kDarwinEINVAL;
        return -1;
    }
    CYP_LOGI(kTag, "sysctl([%d, %d], namelen=%u)", name[0], name[1], namelen);
    if (name[0] == kCtlKern) {
        if (name[1] == kKernOsrelease) return write_sysctl_str(oldp, oldlenp, "24.5.0");
        if (name[1] == kKernHostname) return write_sysctl_str(oldp, oldlenp, "cyport");
    } else if (name[0] == kCtlHw) {
        if (name[1] == kHwMachine) return write_sysctl_str(oldp, oldlenp, "arm64");
        if (name[1] == kHwModel) return write_sysctl_str(oldp, oldlenp, "Mac14,2");
        if (name[1] == kHwNcpu) return write_sysctl_val<int32_t>(oldp, oldlenp, cpu_count_answer("sysctl HW_NCPU"));
        if (name[1] == kHwAvailcpu) {
            return write_sysctl_val<int32_t>(oldp, oldlenp, cpu_count_answer("sysctl HW_AVAILCPU"));
        }
        if (name[1] == kHwPagesize) return write_sysctl_val<int32_t>(oldp, oldlenp, getpagesize());
        if (name[1] == kHwMemsize) return write_sysctl_val<uint64_t>(oldp, oldlenp, get_safe_memsize_bytes());
    }
    CYP_LOGW(kTag, "Unhandled sysctl MIB [%d, %d] (len=%u)", name[0], name[1], namelen);
    *darwin_errno_ptr() = kDarwinENOENT;
    return -1;
}

extern "C" long darwin_sysconf(int name) {
    // Darwin _SC_PAGESIZE=29, _SC_NPROCESSORS_ONLN=58, _SC_NPROCESSORS_CONF=57, _SC_CLK_TCK=3
    long r = -1;
    switch (name) {
        case 29: r = getpagesize(); break;
        case 57: r = cpu_count_answer("sysconf(_SC_NPROCESSORS_CONF)"); break;
        case 58: r = cpu_count_answer("sysconf(_SC_NPROCESSORS_ONLN)"); break;
        case 3: r = sysconf(_SC_CLK_TCK); break;
        case 7: r = sysconf(_SC_OPEN_MAX); break;
        default:
            CYP_LOGW(kTag, "Unhandled Darwin sysconf(%d)", name);
            return -1;
    }
    CYP_LOGI(kTag, "sysconf(%d) -> %ld", name, r);
    return r;
}

extern "C" int darwin_NSGetExecutablePath(char* buf, uint32_t* bufsize) {
    if (!bufsize) return -1;
    uint32_t need = static_cast<uint32_t>(g_exe_path.size() + 1);
    CYP_LOGI(kTag, "_NSGetExecutablePath(buf=%p, *sz=%u) -> '%s'", static_cast<void*>(buf), *bufsize, g_exe_path.c_str());
    if (!buf || *bufsize < need) {
        *bufsize = need;
        return -1;
    }
    std::memcpy(buf, g_exe_path.c_str(), need);
    return 0;
}

extern "C" bool darwin_availability_version_check(uint32_t /*count*/, const void* /*versions*/) {
    return true;
}

// --- Darwin dlopen / dlsym / dyld ---
// dlerror() contract (man 3 dlerror): NULL unless a dlopen / dlsym / dlclose of this thread has failed since the
// last dlerror(); otherwise the message of that failure, once. Every dl* call starts by forgetting the old message.
// The game depends on the NULL: after dlsym(lib, "GetLibraryVersion") on a game-services library it calls dlerror()
// and unloads the library when the answer is not NULL (0x101897944..0x101897978). Up to 0.1.128 dlerror() returned
// a string every time (often an empty one), so libGameServicesGOG.dylib was dropped at every start: the game ran on
// its "null" services, looked for r6/publishing/mac/null/additional-content/addonDescriptions.xml (the game ships
// .../mac/gog/...) and never registered the Phantom Liberty content - no ep1 archive was opened in any log.
thread_local std::string t_dl_error;      // pending message ("" = none)
thread_local std::string t_dl_error_out;  // keeps the string the last dlerror() returned alive

// --- Offline GameServicesGOG DLC shim ---
// Cyberpunk 2077 talks to libGameServicesGOG.dylib solely via dlopen + dlsym on 29 C entry points. Returning "GOG"
// from GetPlatformName makes the engine read r6/publishing/mac/gog/additional-content/addonDescriptions.xml, and
// CheckAdditionalContentStatus reports installed DLCs (e.g. Phantom Liberty, goggame-1256837418.info / archive/mac/ep1)
// without initializing the 27 MiB libGalaxy.dylib or waiting on Galaxy desktop IPC.
// A marker file "cyport_raw_galaxy" next to the game folder bypasses this shim for raw libGalaxy bring-up.
bool g_raw_galaxy_enabled = false;
extern "C" void darwin_set_game_services_enabled(bool enabled) { g_raw_galaxy_enabled = enabled; }

namespace {

constexpr const char* kGogTag = "CYP_GOG";

void* g_gog_install_ud = nullptr;
void (*g_gog_install_cb)(void*, const char*, bool) = nullptr;

std::string derive_game_root() {
    const std::string marker = "/Cyberpunk2077.app/";
    const auto pos = g_exe_path.find(marker);
    if (pos != std::string::npos && pos > 0) {
        return g_exe_path.substr(0, pos);
    }
    return ".";
}

bool is_gog_dlc_installed(const char* id, std::string* out_matched) {
    if (!id || id[0] == '\0') return false;
    const std::string root = derive_game_root();
    const std::string info_name = std::string("goggame-") + id + ".info";
    const std::string candidates[] = {
        root + "/Contents/Resources/" + info_name,
        root + "/Cyberpunk2077.app/Contents/Resources/" + info_name,
        root + "/" + info_name,
    };
    for (const auto& c : candidates) {
        const std::string mapped = remap_darwin_path(c.c_str());
        if (::access(mapped.c_str(), F_OK) == 0) {
            if (out_matched) *out_matched = mapped;
            return true;
        }
    }
    // Fallback for Phantom Liberty (GOG productId 1256837418) when archives were deployed without Contents/Resources.
    if (std::strcmp(id, "1256837418") == 0) {
        const std::string ep1_candidates[] = {
            root + "/archive/mac/ep1/ep1.addcont_keystone",
            root + "/archive/pc/ep1/ep1.addcont_keystone",
            root + "/archive/mac/ep1/ep1_2_gamedata.archive",
            root + "/archive/pc/ep1/ep1_2_gamedata.archive",
        };
        for (const auto& c : ep1_candidates) {
            const std::string mapped = remap_darwin_path(c.c_str());
            if (::access(mapped.c_str(), F_OK) == 0) {
                if (out_matched) *out_matched = mapped;
                return true;
            }
        }
    }
    return false;
}

int gog_GetLibraryVersion() { return 1; }
const char* gog_GetPlatformName() { return "GOG"; }

int gog_Initialize(void* /*realloc_fn*/, void* /*free_fn*/) {
    CYP_LOGI(kGogTag, "GameServicesGOG(offline): Initialize() -> ok");
    return 0;
}

int gog_Uninitialize() {
    g_gog_install_ud = nullptr;
    g_gog_install_cb = nullptr;
    return 0;
}

void gog_Update() {}

void gog_SignIn(void (*cb)(int, void*), void* ud) {
    CYP_LOGI(kGogTag, "GameServicesGOG(offline): SignIn() -> offline (0)");
    if (cb) cb(0, ud);
}

void gog_UnlockAchievement(const char* /*id*/, void (*cb)(int, void*), void* ud) {
    if (cb) cb(0, ud);
}

void gog_SyncAchievement(const char*, uint32_t, uint32_t, void*, void*) {}
void gog_SyncAchievementList(const void*, uint32_t, void*) {}

void gog_SetRichPresence(const char* /*status*/, void (*cb)(int, void*), void* ud) {
    if (cb) cb(0, ud);
}

void gog_RequestEncryptedAppTicket(void (*cb)(void*, uint32_t, void*), void* ud) {
    if (cb) cb(nullptr, 0, ud);
}

void gog_RequestPlatformToken(void (*cb)(const char*, uint32_t, const char*, void*), void* ud) {
    if (cb) cb(nullptr, 0, "53652320436400298", ud);
}

int gog_OpenWebBrowser(const char* /*url*/) { return -1; }
void gog_SetOverlayHandler(void (*/*cb*/)(int)) {}
const char* gog_GetLanguageCodeName() { return ""; }
bool gog_VerifyDataIntegrity() { return false; }
void gog_SetLogger(void (*/*fn*/)(const char*)) {}
void gog_SetNetworkState(bool /*online*/, void*, void*) {}

void gog_CheckAdditionalContentStatus(
    void* ud,
    const char** ids,
    uint32_t count,
    void (*on_item)(void*, const char*, bool, int),
    void (*on_complete)(void*)) {
    if (ids && on_item) {
        for (uint32_t i = 0; i < count; ++i) {
            const char* id = ids[i] ? ids[i] : "";
            std::string matched;
            const bool installed = is_gog_dlc_installed(id, &matched);
            CYP_LOGI(kGogTag, "CheckAdditionalContentStatus[%u/%u]: id='%s' -> %s%s%s",
                     i + 1, count, id, installed ? "INSTALLED" : "not installed",
                     matched.empty() ? "" : " (", matched.empty() ? "" : (matched + ")").c_str());
            on_item(ud, id, installed, installed ? 1 : -1);
        }
    }
    if (on_complete) on_complete(ud);
}

bool gog_IsPurchaseThroughAppEnabled() { return false; }
bool gog_IsInstallThroughAppEnabled() { return false; }

void gog_RequestAdditionalContentPurchase(
    void* ud,
    const char* id,
    const char* url,
    const char* /*extra*/,
    void (*cb)(void*, const char*, const char*, bool)) {
    if (cb) cb(ud, id, url, false);
}

void gog_SetAddtionalContentInstallCallback(void* ud, void (*cb)(void*, const char*, bool)) {
    g_gog_install_ud = ud;
    g_gog_install_cb = cb;
}

void gog_RequestAdditionalContentInstall(const char* id) {
    if (g_gog_install_cb) {
        g_gog_install_cb(g_gog_install_ud, id, is_gog_dlc_installed(id, nullptr));
    }
}

void gog_SetCommandLineHandler(void*) {}
bool gog_CloudSaveReady() { return false; }
void gog_SaveDataToCloud(void*, void*, void*, void*, uint32_t, void*, void*) {}
bool gog_FetchCloudSavedGameData(void*, void*, void*, void*) { return false; }
bool gog_DeleteCloudSavedGameData(void*, void*, void*, void*) { return false; }

bool is_gog_services_image(const loader::LoadedImage* img) {
    if (!img) return false;
    const std::string& p = img->parsed.path;
    const char* suffix = "libGameServicesGOG.dylib";
    const size_t slen = std::strlen(suffix);
    return p.size() >= slen && p.compare(p.size() - slen, slen, suffix) == 0;
}

void* lookup_offline_gog_symbol(const char* sym) {
    struct Entry {
        const char* name;
        void* fn;
    };
    static const Entry kTable[] = {
        {"GetLibraryVersion", reinterpret_cast<void*>(&gog_GetLibraryVersion)},
        {"Initialize", reinterpret_cast<void*>(&gog_Initialize)},
        {"Uninitialize", reinterpret_cast<void*>(&gog_Uninitialize)},
        {"Update", reinterpret_cast<void*>(&gog_Update)},
        {"SignIn", reinterpret_cast<void*>(&gog_SignIn)},
        {"GetPlatformName", reinterpret_cast<void*>(&gog_GetPlatformName)},
        {"UnlockAchievement", reinterpret_cast<void*>(&gog_UnlockAchievement)},
        {"SyncAchievement", reinterpret_cast<void*>(&gog_SyncAchievement)},
        {"SyncAchievementList", reinterpret_cast<void*>(&gog_SyncAchievementList)},
        {"SetRichPresence", reinterpret_cast<void*>(&gog_SetRichPresence)},
        {"RequestEncryptedAppTicket", reinterpret_cast<void*>(&gog_RequestEncryptedAppTicket)},
        {"RequestPlatformToken", reinterpret_cast<void*>(&gog_RequestPlatformToken)},
        {"OpenWebBrowser", reinterpret_cast<void*>(&gog_OpenWebBrowser)},
        {"SetOverlayHandler", reinterpret_cast<void*>(&gog_SetOverlayHandler)},
        {"GetLanguageCodeName", reinterpret_cast<void*>(&gog_GetLanguageCodeName)},
        {"VerifyDataIntegrity", reinterpret_cast<void*>(&gog_VerifyDataIntegrity)},
        {"SetLogger", reinterpret_cast<void*>(&gog_SetLogger)},
        {"SetNetworkState", reinterpret_cast<void*>(&gog_SetNetworkState)},
        {"CheckAdditionalContentStatus", reinterpret_cast<void*>(&gog_CheckAdditionalContentStatus)},
        {"IsPurchaseThroughAppEnabled", reinterpret_cast<void*>(&gog_IsPurchaseThroughAppEnabled)},
        {"IsInstallThroughAppEnabled", reinterpret_cast<void*>(&gog_IsInstallThroughAppEnabled)},
        {"RequestAdditionalContentPurchase", reinterpret_cast<void*>(&gog_RequestAdditionalContentPurchase)},
        {"RequestAdditionalContentInstall", reinterpret_cast<void*>(&gog_RequestAdditionalContentInstall)},
        {"SetAddtionalContentInstallCallback", reinterpret_cast<void*>(&gog_SetAddtionalContentInstallCallback)},
        {"SetCommandLineHandler", reinterpret_cast<void*>(&gog_SetCommandLineHandler)},
        {"CloudSaveReady", reinterpret_cast<void*>(&gog_CloudSaveReady)},
        {"SaveDataToCloud", reinterpret_cast<void*>(&gog_SaveDataToCloud)},
        {"FetchCloudSavedGameData", reinterpret_cast<void*>(&gog_FetchCloudSavedGameData)},
        {"DeleteCloudSavedGameData", reinterpret_cast<void*>(&gog_DeleteCloudSavedGameData)},
    };
    const char* clean = (sym[0] == '_') ? (sym + 1) : sym;
    for (const auto& e : kTable) {
        if (std::strcmp(clean, e.name) == 0) return e.fn;
    }
    return nullptr;
}

}  // namespace

extern "C" void* darwin_dlopen(const char* path, int /*mode*/) {
    t_dl_error.clear();
    if (!g_dyld) {
        t_dl_error = "dlopen: no loader";
        return nullptr;
    }
    if (!path) return g_dyld->image_count() > 0 ? reinterpret_cast<void*>(1) : nullptr;
    if (auto* existing = g_dyld->find_loaded(path)) {
        return existing;
    }
    std::string err;
    auto* loaded = g_dyld->load_image(path, err);
    CYP_LOGI(kTag, "dlopen(%s) -> %p (%s)", path, static_cast<void*>(loaded), loaded ? "ok" : err.c_str());
    if (!loaded) t_dl_error = std::string("dlopen(") + path + "): " + err;
    return loaded;
}

extern "C" void* darwin_dlsym(void* handle, const char* symbol) {
    t_dl_error.clear();
    if (!g_dyld || !symbol) {
        t_dl_error = "dlsym: no loader or no symbol name";
        return nullptr;
    }
    void* res = nullptr;
    if (handle == reinterpret_cast<void*>(1) || handle == reinterpret_cast<void*>(-2) /* RTLD_DEFAULT */) {
        for (uint32_t i = 0; i < g_dyld->image_count(); ++i) {
            if (auto* img = g_dyld->find_loaded(g_dyld->image_name(i))) {
                if (void* sym = g_dyld->lookup_symbol(img, symbol)) {
                    res = sym;
                    break;
                }
            }
        }
        if (!res) {
            res = g_dyld->resolver().resolve("", symbol, true);
            if (!res && symbol[0] != '_') {
                res = g_dyld->resolver().resolve("", std::string("_") + symbol, true);
            }
        }
    } else {
        auto* img = static_cast<loader::LoadedImage*>(handle);
        if (!g_raw_galaxy_enabled && is_gog_services_image(img)) {
            res = lookup_offline_gog_symbol(symbol);
            if (!res) {
                CYP_LOGW(kGogTag, "Offline GameServicesGOG shim: unimplemented dlsym('%s')", symbol);
                t_dl_error = std::string("dlsym(") + symbol + "): not in offline GameServicesGOG shim";
                return nullptr;
            }
            CYP_LOGI(kTag, "dlsym(handle=%p, '%s') -> %p (offline GOG shim)", handle, symbol, res);
            return res;
        }
        res = g_dyld->lookup_symbol(img, symbol);
    }
    CYP_LOGI(kTag, "dlsym(handle=%p, '%s') -> %p", handle, symbol, res);
    if (!res) t_dl_error = std::string("dlsym(") + symbol + "): symbol not found";
    return res;
}

extern "C" int darwin_dlclose(void* handle) {
    t_dl_error.clear();
    // Images stay mapped; a close is worth a line because the game closes a library it has just rejected.
    CYP_LOGI(kTag, "dlclose(handle=%p): ignored, the image stays loaded", handle);
    return 0;
}

extern "C" const char* darwin_dlerror() {
    if (t_dl_error.empty()) return nullptr;
    t_dl_error_out.swap(t_dl_error);
    t_dl_error.clear();
    return t_dl_error_out.c_str();
}

extern "C" int darwin_dladdr(const void* /*addr*/, void* /*info*/) {
    return 0;
}

namespace {

struct DarwinKevent {  // struct kevent (arm64)
    uintptr_t ident;
    int16_t filter;
    uint16_t flags;
    uint32_t fflags;
    intptr_t data;
    void* udata;
};
static_assert(sizeof(DarwinKevent) == 32);

struct DarwinKevent64 {  // struct kevent64_s
    uint64_t ident;
    int16_t filter;
    uint16_t flags;
    uint32_t fflags;
    int64_t data;
    uint64_t udata;
    uint64_t ext[2];
};
static_assert(sizeof(DarwinKevent64) == 48);

// --- kqueue: EVFILT_TIMER is served, other filters never deliver events ------------------------------------------
// The game's frame-generation present thread (vm 0x103a96518) paces its two event signals with a one-shot timer:
// kevent64(change {ident 0, EVFILT_TIMER, EV_ADD|EV_ENABLE|EV_ONESHOT, NOTE_ABSOLUTE|NOTE_LEEWAY|NOTE_CRITICAL|
// NOTE_MACHTIME, data = mach_absolute_time() + ~half a frame}, 1 event, timeout 100 ms) at 0x103a96be4. Until 0.1.221
// kevent returned 0 at once (no pacing at all); 0.1.222 slept the whole 100 ms timeout, which held the game's frame
// generation to ~10 presents a second (log 210440). The timers live per kqueue descriptor in this file; the epoll
// descriptor from kqueue() is only the handle.

// sys/event.h
constexpr int16_t kEvfiltTimer = -7;
constexpr uint16_t kEvAdd = 0x1;
constexpr uint16_t kEvDelete = 0x2;
constexpr uint16_t kEvEnable = 0x4;
constexpr uint16_t kEvDisable = 0x8;
constexpr uint16_t kEvOneshot = 0x10;
constexpr uint16_t kEvReceipt = 0x40;
constexpr uint16_t kEvDispatch = 0x80;
constexpr uint16_t kEvError = 0x4000;
constexpr uint32_t kNoteSeconds = 0x1;
constexpr uint32_t kNoteUseconds = 0x2;
constexpr uint32_t kNoteNseconds = 0x4;
constexpr uint32_t kNoteAbsolute = 0x8;
constexpr uint32_t kNoteMachContinuousTime = 0x80;
constexpr uint32_t kNoteMachtime = 0x100;
constexpr unsigned kDarwinKeventFlagImmediate = 0x1;  // KEVENT_FLAG_IMMEDIATE: poll, never wait

// A change or an event in the wider of the two layouts.
struct Kev {
    uint64_t ident;
    int16_t filter;
    uint16_t flags;
    uint32_t fflags;
    int64_t data;
    uint64_t udata;
    uint64_t ext[2];
};

Kev from_darwin(const DarwinKevent& k) {
    return Kev{k.ident, k.filter, k.flags, k.fflags, k.data, reinterpret_cast<uint64_t>(k.udata), {0, 0}};
}
Kev from_darwin(const DarwinKevent64& k) {
    return Kev{k.ident, k.filter, k.flags, k.fflags, k.data, k.udata, {k.ext[0], k.ext[1]}};
}
void to_darwin(const Kev& k, DarwinKevent& out) {
    out = DarwinKevent{static_cast<uintptr_t>(k.ident), k.filter, k.flags, k.fflags, static_cast<intptr_t>(k.data),
                       reinterpret_cast<void*>(static_cast<uintptr_t>(k.udata))};
}
void to_darwin(const Kev& k, DarwinKevent64& out) {
    out = DarwinKevent64{k.ident, k.filter, k.flags, k.fflags, k.data, k.udata, {k.ext[0], k.ext[1]}};
}

struct KqTimer {
    Kev kev;           // as registered
    clockid_t clock;   // the clock `deadline` counts on
    int64_t deadline;  // ns on `clock`
    int64_t period;    // ns; 0 = fires once (EV_ONESHOT, an absolute deadline or a zero interval)
    bool enabled;
};

struct KqState {
    std::mutex mtx;
    std::vector<KqTimer> timers;
};

std::mutex g_kq_mtx;
std::unordered_map<int, std::shared_ptr<KqState>> g_kq;

std::shared_ptr<KqState> kq_state(int kq) {
    std::lock_guard lock(g_kq_mtx);
    auto& s = g_kq[kq];
    if (!s) s = std::make_shared<KqState>();
    return s;
}

int64_t clock_ns(clockid_t c) {
    timespec ts{};
    clock_gettime(c, &ts);
    return static_cast<int64_t>(ts.tv_sec) * 1000000000LL + ts.tv_nsec;
}

int64_t saturating_mul(int64_t a, int64_t b) {
    int64_t r = 0;
    return __builtin_mul_overflow(a, b, &r) ? INT64_MAX : r;
}

int64_t saturating_add(int64_t a, int64_t b) {
    int64_t r = 0;
    return __builtin_add_overflow(a, b, &r) ? INT64_MAX : r;
}

// Applies one EVFILT_TIMER change; returns 0 or a Darwin errno.
int apply_timer_change(KqState& st, const Kev& c) {
    auto it = std::find_if(st.timers.begin(), st.timers.end(),
                           [&](const KqTimer& t) { return t.kev.ident == c.ident; });
    if (c.flags & kEvDelete) {
        if (it == st.timers.end()) return kDarwinENOENT;
        st.timers.erase(it);
        return 0;
    }
    if (!(c.flags & kEvAdd)) {
        if (it == st.timers.end()) return kDarwinENOENT;
        if (c.flags & kEvEnable) it->enabled = true;
        if (c.flags & kEvDisable) it->enabled = false;
        return 0;
    }
    const uint32_t units = c.fflags & (kNoteSeconds | kNoteUseconds | kNoteNseconds | kNoteMachtime);
    if (c.data < 0 || (units & (units - 1)) != 0) return kDarwinEINVAL;  // xnu: one unit at most
    // mach_absolute_time() counts CLOCK_MONOTONIC nanoseconds here (timebase 1/1), so NOTE_MACHTIME is ns too.
    const int64_t unit_ns = (units == kNoteSeconds) ? 1000000000LL : (units == kNoteUseconds) ? 1000LL
                            : (units == kNoteNseconds || units == kNoteMachtime) ? 1LL : 1000000LL;  // ms by default
    const int64_t span = saturating_mul(c.data, unit_ns);
    KqTimer t{};
    t.kev = c;
    t.enabled = !(c.flags & kEvDisable);
    if (c.fflags & kNoteAbsolute) {
        // A mach-time deadline is on mach_absolute_time (or mach_continuous_time); any other unit is calendar time.
        t.clock = (units == kNoteMachtime) ? ((c.fflags & kNoteMachContinuousTime) ? CLOCK_BOOTTIME : CLOCK_MONOTONIC)
                                           : CLOCK_REALTIME;
        t.deadline = span;
        t.period = 0;
    } else {
        t.clock = (c.fflags & kNoteMachContinuousTime) ? CLOCK_BOOTTIME : CLOCK_MONOTONIC;
        t.deadline = saturating_add(clock_ns(t.clock), span);
        t.period = (c.flags & kEvOneshot) ? 0 : span;
    }
    if (it != st.timers.end()) {
        *it = t;
    } else {
        st.timers.push_back(t);
    }
    return 0;
}

// Moves the timers that are due into `out` (at most `max`): one-shot timers are removed, periodic ones advance and
// report how many intervals passed in `data`, as xnu does.
int collect_fired_timers(KqState& st, Kev* out, int max) {
    int n = 0;
    for (size_t i = 0; i < st.timers.size() && n < max;) {
        KqTimer& t = st.timers[i];
        const int64_t now = clock_ns(t.clock);
        if (!t.enabled || t.deadline > now) {
            ++i;
            continue;
        }
        Kev ev = t.kev;
        ev.fflags = 0;
        ev.data = 1;
        if (t.period > 0) {
            const int64_t passed = 1 + (now - t.deadline) / t.period;
            ev.data = passed;
            t.deadline = saturating_add(t.deadline, saturating_mul(passed, t.period));
        }
        out[n++] = ev;
        if (t.period == 0) {
            st.timers.erase(st.timers.begin() + static_cast<std::ptrdiff_t>(i));
            continue;
        }
        if (t.kev.flags & kEvDispatch) t.enabled = false;
        ++i;
    }
    return n;
}

// Nanoseconds until the earliest enabled timer is due (0 = due now), or -1 when there is none.
int64_t next_timer_in(const KqState& st) {
    int64_t best = -1;
    for (const KqTimer& t : st.timers) {
        if (!t.enabled) continue;
        const int64_t in = std::max<int64_t>(0, t.deadline - clock_ns(t.clock));
        if (best < 0 || in < best) best = in;
    }
    return best;
}

constexpr int kKeventLogCalls = 4;
std::atomic<int> g_kevent_calls_logged{0};
std::atomic<bool> g_kevent_forever_logged{false};
std::mutex g_kevent_filter_log_mtx;
std::vector<int16_t> g_kevent_filters_logged;

void log_kevent_call(const char* fn, int kq, int nchanges, int nevents, const DarwinTimespec* timeout,
                     unsigned flags, const Kev* first, const void* caller) {
    if (g_kevent_calls_logged.fetch_add(1, std::memory_order_relaxed) >= kKeventLogCalls) return;
    char tbuf[48];
    if (timeout) {
        std::snprintf(tbuf, sizeof(tbuf), "%lld.%09llds", static_cast<long long>(timeout->tv_sec),
                      static_cast<long long>(timeout->tv_nsec));
    } else {
        std::snprintf(tbuf, sizeof(tbuf), "NULL (forever)");
    }
    const Kev none{};
    const Kev& c = first ? *first : none;
    CYP_LOGI(kTag,
             "%s(kq=%d, nchanges=%d, nevents=%d, flags=0x%x, timeout=%s) first change ident=0x%llx filter=%d "
             "flags=0x%x fflags=0x%x data=%lld caller=%p (first %d calls logged; EVFILT_TIMER is served, other "
             "filters never deliver events)",
             fn, kq, nchanges, nevents, flags, tbuf, static_cast<unsigned long long>(c.ident), c.filter, c.flags,
             c.fflags, static_cast<long long>(c.data), caller, kKeventLogCalls);
}

void log_unserved_filter(const char* fn, const Kev& c, const void* caller) {
    {
        std::lock_guard lock(g_kevent_filter_log_mtx);
        if (std::find(g_kevent_filters_logged.begin(), g_kevent_filters_logged.end(), c.filter) !=
            g_kevent_filters_logged.end()) {
            return;
        }
        g_kevent_filters_logged.push_back(c.filter);
    }
    CYP_LOGW(kTag, "%s: filter %d is not implemented (ident=0x%llx flags=0x%x fflags=0x%x, caller=%p): accepted, its "
             "events are never delivered (logged once per filter)", fn, c.filter,
             static_cast<unsigned long long>(c.ident), c.flags, c.fflags, caller);
}

template <typename DarwinEv>
int kevent_common(const char* fn, int kq, const DarwinEv* changes, int nchanges, DarwinEv* events, int nevents,
                  unsigned flags, const DarwinTimespec* timeout, const void* caller) {
    if (nchanges < 0 || nevents < 0 || (nchanges > 0 && !changes) || (nevents > 0 && !events)) {
        *darwin_errno_ptr() = kDarwinEINVAL;
        return -1;
    }
    if (timeout && (timeout->tv_sec < 0 || timeout->tv_nsec < 0 || timeout->tv_nsec >= 1000000000LL)) {
        *darwin_errno_ptr() = kDarwinEINVAL;
        return -1;
    }
    std::vector<Kev> out;
    out.reserve(static_cast<size_t>(nevents));
    const std::shared_ptr<KqState> st = kq_state(kq);
    {
        std::lock_guard lock(st->mtx);
        for (int i = 0; i < nchanges; ++i) {
            const Kev c = from_darwin(changes[i]);
            if (i == 0) log_kevent_call(fn, kq, nchanges, nevents, timeout, flags, &c, caller);
            int err = 0;
            if (c.filter == kEvfiltTimer) {
                err = apply_timer_change(*st, c);
            } else {
                log_unserved_filter(fn, c, caller);
            }
            // An error, or a receipt that was asked for, is reported as an EV_ERROR event while there is room;
            // without room the call fails with that errno (xnu).
            if (err != 0 || (c.flags & kEvReceipt)) {
                if (static_cast<int>(out.size()) < nevents) {
                    Kev e = c;
                    e.flags = static_cast<uint16_t>(e.flags | kEvError);
                    e.data = err;
                    out.push_back(e);
                } else if (err != 0) {
                    *darwin_errno_ptr() = err;
                    return -1;
                }
            }
        }
        if (nchanges == 0) log_kevent_call(fn, kq, nchanges, nevents, timeout, flags, nullptr, caller);
    }
    const bool may_wait = nevents > 0 && out.empty() && !(flags & kDarwinKeventFlagImmediate);
    const int64_t give_up_at =
        timeout ? saturating_add(clock_ns(CLOCK_MONOTONIC),
                                 saturating_add(saturating_mul(timeout->tv_sec, 1000000000LL), timeout->tv_nsec))
                : INT64_MAX;
    for (;;) {
        int64_t next_in = -1;
        {
            std::lock_guard lock(st->mtx);
            const int room = nevents - static_cast<int>(out.size());
            if (room > 0) {
                std::vector<Kev> fired(static_cast<size_t>(room));
                const int n = collect_fired_timers(*st, fired.data(), room);
                out.insert(out.end(), fired.begin(), fired.begin() + n);
            }
            if (!out.empty() || !may_wait) break;
            next_in = next_timer_in(*st);
        }
        const int64_t now = clock_ns(CLOCK_MONOTONIC);
        if (next_in < 0 && !timeout) {
            // Darwin would block until an event arrives; with no timer armed none ever will here.
            if (!g_kevent_forever_logged.exchange(true, std::memory_order_relaxed)) {
                CYP_LOGW(kTag, "%s: wait without timeout and without a timer (Darwin blocks until an event) returns 0 "
                         "at once, caller=%p (logged once)", fn, caller);
            }
            break;
        }
        if (now >= give_up_at) break;
        const int64_t wake_at = (next_in < 0) ? give_up_at : std::min(give_up_at, saturating_add(now, next_in));
        const timespec ts{static_cast<time_t>(wake_at / 1000000000LL), static_cast<long>(wake_at % 1000000000LL)};
        clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr);  // EINTR: the loop looks again
    }
    for (size_t i = 0; i < out.size(); ++i) to_darwin(out[i], events[i]);
    return static_cast<int>(out.size());
}

}  // namespace

extern "C" int darwin_kqueue() {
    int fd = epoll_create1(EPOLL_CLOEXEC);
    if (fd < 0) {
        sync_darwin_errno_from_host();
        return fd;
    }
    // The descriptor number may be a closed kqueue's: start without its timers.
    std::lock_guard lock(g_kq_mtx);
    g_kq.erase(fd);
    return fd;
}

extern "C" int darwin_kevent(
    int kq,
    const void* changelist,
    int nchanges,
    void* eventlist,
    int nevents,
    const DarwinTimespec* timeout) {
    return kevent_common("kevent", kq, static_cast<const DarwinKevent*>(changelist), nchanges,
                         static_cast<DarwinKevent*>(eventlist), nevents, 0, timeout, __builtin_return_address(0));
}

extern "C" int darwin_kevent64(
    int kq,
    const void* changelist,
    int nchanges,
    void* eventlist,
    int nevents,
    unsigned int flags,
    const DarwinTimespec* timeout) {
    return kevent_common("kevent64", kq, static_cast<const DarwinKevent64*>(changelist), nchanges,
                         static_cast<DarwinKevent64*>(eventlist), nevents, flags, timeout,
                         __builtin_return_address(0));
}

extern "C" int darwin_getpwuid_r(
    uid_t uid,
    struct passwd* pwd,
    char* buf,
    size_t buflen,
    struct passwd** result) {
    if (result) *result = nullptr;
    if (!pwd || !buf || buflen < 64) return kDarwinERANGE;
    std::memset(pwd, 0, sizeof(*pwd));
    const char* name = "mobile";
    const char* home = "/tmp";
    const char* shell = "/bin/sh";
    std::snprintf(buf, buflen, "%s", name);
    pwd->pw_name = buf;
    size_t off = std::strlen(name) + 1;
    std::snprintf(buf + off, buflen - off, "%s", home);
    pwd->pw_dir = buf + off;
    off += std::strlen(home) + 1;
    if (off + 8 < buflen) {
        std::snprintf(buf + off, buflen - off, "%s", shell);
        pwd->pw_shell = buf + off;
    } else {
        pwd->pw_shell = pwd->pw_dir;
    }
    pwd->pw_uid = uid;
    pwd->pw_gid = uid;
    if (result) *result = pwd;
    return 0;
}

extern "C" const char* darwin_getlogin() {
    return "mobile";
}

}  // namespace cyport::darwin
