#include "darwin_abi.hpp"

#include <dlfcn.h>
#include <pwd.h>
#include <sys/epoll.h>
#include <sys/sysinfo.h>
#include <unistd.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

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
        uint64_t total = static_cast<uint64_t>(si.totalram) * si.mem_unit;
        // Report actual physical RAM (e.g. ~11-12 GB on OPPO K13 Turbo Pro)
        return total;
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
        long n = sysconf(_SC_NPROCESSORS_ONLN);
        return write_sysctl_val<int32_t>(oldp, oldlenp, static_cast<int32_t>(n > 0 ? n : 8));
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
        return write_sysctl_val<uint64_t>(oldp, oldlenp, 24000000ULL);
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
        return write_sysctl_str(oldp, oldlenp, "Apple M2 (CyPort-Android Snapdragon 8s Gen 4)");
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
        if (name[1] == kHwNcpu) {
            long n = sysconf(_SC_NPROCESSORS_ONLN);
            return write_sysctl_val<int32_t>(oldp, oldlenp, static_cast<int32_t>(n > 0 ? n : 8));
        }
        if (name[1] == kHwPagesize) return write_sysctl_val<int32_t>(oldp, oldlenp, getpagesize());
        if (name[1] == kHwMemsize) return write_sysctl_val<uint64_t>(oldp, oldlenp, get_safe_memsize_bytes());
    }
    CYP_LOGW(kTag, "Unhandled sysctl MIB [%d, %d] (len=%u)", name[0], name[1], namelen);
    *darwin_errno_ptr() = kDarwinENOENT;
    return -1;
}

extern "C" long darwin_sysconf(int name) {
    CYP_LOGI(kTag, "sysconf(%d)", name);
    // Darwin _SC_PAGESIZE=29, _SC_NPROCESSORS_ONLN=58, _SC_NPROCESSORS_CONF=57, _SC_CLK_TCK=3
    switch (name) {
        case 29: return getpagesize();
        case 57:
        case 58: return sysconf(_SC_NPROCESSORS_ONLN);
        case 3: return sysconf(_SC_CLK_TCK);
        case 7: return sysconf(_SC_OPEN_MAX);
        default:
            CYP_LOGW(kTag, "Unhandled Darwin sysconf(%d)", name);
            return -1;
    }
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

extern "C" int darwin_kqueue() {
    int fd = epoll_create1(EPOLL_CLOEXEC);
    if (fd < 0) sync_darwin_errno_from_host();
    return fd;
}

extern "C" int darwin_kevent(
    int /*kq*/,
    const void* /*changelist*/,
    int /*nchanges*/,
    void* /*eventlist*/,
    int /*nevents*/,
    const DarwinTimespec* /*timeout*/) {
    return 0;
}

extern "C" int darwin_kevent64(
    int /*kq*/,
    const void* /*changelist*/,
    int /*nchanges*/,
    void* /*eventlist*/,
    int /*nevents*/,
    unsigned int /*flags*/,
    const DarwinTimespec* /*timeout*/) {
    return 0;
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
