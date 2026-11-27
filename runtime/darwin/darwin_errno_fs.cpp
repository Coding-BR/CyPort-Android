#include "darwin_abi.hpp"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>

#include "../core/logger.hpp"

namespace cyport::darwin {
namespace {

constexpr const char* kTag = "CYP_FS";

thread_local int g_darwin_errno = 0;

std::mutex g_path_mutex;
std::string g_app_bundle_dir;
std::string g_user_data_dir;

int open_flags_darwin_to_linux(int dflags) {
    int lflags = 0;
    int acc = dflags & kDarwinOAccmode;
    if (acc == kDarwinORdonly) lflags |= O_RDONLY;
    else if (acc == kDarwinOWronly) lflags |= O_WRONLY;
    else if (acc == kDarwinORdwr) lflags |= O_RDWR;

    if (dflags & kDarwinONonblock) lflags |= O_NONBLOCK;
    if (dflags & kDarwinOAppend) lflags |= O_APPEND;
    if (dflags & kDarwinOCreat) lflags |= O_CREAT;
    if (dflags & kDarwinOTrunc) lflags |= O_TRUNC;
    if (dflags & kDarwinOExcl) lflags |= O_EXCL;
    if (dflags & kDarwinONofollow) lflags |= O_NOFOLLOW;
    if (dflags & kDarwinODirectory) lflags |= O_DIRECTORY;
    if (dflags & kDarwinOCloexec) lflags |= O_CLOEXEC;
    return lflags;
}

void convert_stat(const struct stat& st, DarwinStat* out) {
    std::memset(out, 0, sizeof(*out));
    out->st_dev = static_cast<int32_t>(st.st_dev);
    out->st_mode = static_cast<uint16_t>(st.st_mode);
    out->st_nlink = static_cast<uint16_t>(st.st_nlink);
    out->st_ino = st.st_ino;
    out->st_uid = st.st_uid;
    out->st_gid = st.st_gid;
    out->st_rdev = static_cast<int32_t>(st.st_rdev);
    out->st_atimespec = {static_cast<int64_t>(st.st_atim.tv_sec), static_cast<int64_t>(st.st_atim.tv_nsec)};
    out->st_mtimespec = {static_cast<int64_t>(st.st_mtim.tv_sec), static_cast<int64_t>(st.st_mtim.tv_nsec)};
    out->st_ctimespec = {static_cast<int64_t>(st.st_ctim.tv_sec), static_cast<int64_t>(st.st_ctim.tv_nsec)};
    out->st_birthtimespec = out->st_ctimespec;
    out->st_size = st.st_size;
    out->st_blocks = st.st_blocks;
    out->st_blksize = static_cast<int32_t>(st.st_blksize);
}

// Folder whose .ini files the engine loads by listing it; the launcher's engine config override is listed in it as
// user.ini (see remap_darwin_path).
constexpr char kPlatformConfigDir[] = "/engine/config/platform/mac";
constexpr char kPlatformUserIni[] = "/engine/config/platform/mac/user.ini";

struct DarwinDirWrapper {
    DIR* host_dir = nullptr;
    DarwinDirent current{};
    // Virtual entry listed after the host entries (engine config override, see kPlatformUserIni).
    std::string extra_name;
    bool saw_extra = false;
};

}  // namespace

int linux_errno_to_darwin(int linux_err) {
    if (linux_err <= 34) return linux_err;
    switch (linux_err) {
        case EAGAIN: return kDarwinEAGAIN;
        case EINPROGRESS: return kDarwinEINPROGRESS;
        case EALREADY: return kDarwinEALREADY;
        case ENOTSOCK: return kDarwinENOTSOCK;
        case EDESTADDRREQ: return kDarwinEDESTADDRREQ;
        case EMSGSIZE: return kDarwinEMSGSIZE;
        case EPROTOTYPE: return kDarwinEPROTOTYPE;
        case ENOPROTOOPT: return kDarwinENOPROTOOPT;
        case EPROTONOSUPPORT: return kDarwinEPROTONOSUPPORT;
        case EOPNOTSUPP: return kDarwinEOPNOTSUPP;
        case EAFNOSUPPORT: return kDarwinEAFNOSUPPORT;
        case EADDRINUSE: return kDarwinEADDRINUSE;
        case EADDRNOTAVAIL: return kDarwinEADDRNOTAVAIL;
        case ENETDOWN: return kDarwinENETDOWN;
        case ENETUNREACH: return kDarwinENETUNREACH;
        case ECONNABORTED: return kDarwinECONNABORTED;
        case ECONNRESET: return kDarwinECONNRESET;
        case ENOBUFS: return kDarwinENOBUFS;
        case EISCONN: return kDarwinEISCONN;
        case ENOTCONN: return kDarwinENOTCONN;
        case ETIMEDOUT: return kDarwinETIMEDOUT;
        case ECONNREFUSED: return kDarwinECONNREFUSED;
        case ELOOP: return kDarwinELOOP;
        case ENAMETOOLONG: return kDarwinENAMETOOLONG;
        case EHOSTUNREACH: return kDarwinEHOSTUNREACH;
        case ENOTEMPTY: return kDarwinENOTEMPTY;
        case ENOSYS: return kDarwinENOSYS;
        case ECANCELED: return kDarwinECANCELED;
        case EDEADLK: return kDarwinEDEADLK;
        default: return kDarwinEINVAL;
    }
}

int darwin_errno_to_linux(int darwin_err) {
    if (darwin_err <= 34) return darwin_err;
    switch (darwin_err) {
        case kDarwinEAGAIN: return EAGAIN;
        case kDarwinEINPROGRESS: return EINPROGRESS;
        case kDarwinEALREADY: return EALREADY;
        case kDarwinENOTSOCK: return ENOTSOCK;
        case kDarwinETIMEDOUT: return ETIMEDOUT;
        case kDarwinECONNREFUSED: return ECONNREFUSED;
        case kDarwinELOOP: return ELOOP;
        case kDarwinENAMETOOLONG: return ENAMETOOLONG;
        case kDarwinEHOSTUNREACH: return EHOSTUNREACH;
        case kDarwinENOTEMPTY: return ENOTEMPTY;
        case kDarwinENOSYS: return ENOSYS;
        case kDarwinECANCELED: return ECANCELED;
        default: return EINVAL;
    }
}

int* darwin_errno_ptr() {
    return &g_darwin_errno;
}

void sync_darwin_errno_from_host() {
    g_darwin_errno = linux_errno_to_darwin(errno);
}

void set_path_mappings(const std::string& app_bundle_dir, const std::string& user_data_dir) {
    std::lock_guard lock(g_path_mutex);
    g_app_bundle_dir = app_bundle_dir;
    g_user_data_dir = user_data_dir;
}

namespace {

bool ascii_ieq(const char* a, const char* b) {
    while (*a && *b) {
        unsigned char ca = static_cast<unsigned char>(*a++);
        unsigned char cb = static_cast<unsigned char>(*b++);
        if (ca >= 'A' && ca <= 'Z') ca = static_cast<unsigned char>(ca + ('a' - 'A'));
        if (cb >= 'A' && cb <= 'Z') cb = static_cast<unsigned char>(cb + ('a' - 'A'));
        if (ca != cb) return false;
    }
    return *a == *b;
}

std::string resolve_ci_path(const std::string& path) {
    if (path.empty() || ::access(path.c_str(), F_OK) == 0) {
        return path;
    }
    std::string out;
    out.reserve(path.size());
    bool is_abs = (!path.empty() && path[0] == '/');
    if (is_abs) out = "/";
    bool still_exists = true;

    size_t i = 0;
    while (i < path.size()) {
        while (i < path.size() && path[i] == '/') ++i;
        if (i >= path.size()) break;
        size_t j = i;
        while (j < path.size() && path[j] != '/') ++j;
        std::string tok = path.substr(i, j - i);
        i = j;

        std::string matched = tok;
        if (still_exists && tok != "." && tok != "..") {
            const char* dir_path = out.empty() ? "." : out.c_str();
            DIR* dir = ::opendir(dir_path);
            if (dir) {
                bool found = false;
                struct dirent* de = nullptr;
                while ((de = ::readdir(dir)) != nullptr) {
                    if (std::strcmp(de->d_name, tok.c_str()) == 0) {
                        matched = de->d_name;
                        found = true;
                        break;
                    }
                    if (!found && ascii_ieq(de->d_name, tok.c_str())) {
                        matched = de->d_name;
                        found = true;
                    }
                }
                ::closedir(dir);
                if (!found) still_exists = false;
            } else {
                still_exists = false;
            }
        }
        if (!out.empty() && out.back() != '/') out.push_back('/');
        out += matched;
    }
    return out.empty() ? path : out;
}

bool is_nonempty_path(const char* p) {
    return p != nullptr && p[0] != '\0';
}

void ensure_user_parent_dirs(const std::string& mapped) {
    if (mapped.empty()) return;
    std::string user_dir;
    {
        std::lock_guard lock(g_path_mutex);
        user_dir = g_user_data_dir;
    }
    if (user_dir.empty() || mapped.rfind(user_dir, 0) != 0) return;
    std::error_code ec;
    const auto parent = std::filesystem::path(mapped).parent_path();
    if (!parent.empty()) {
        std::filesystem::create_directories(parent, ec);
    }
}

}  // namespace

std::string remap_darwin_path(const char* path) {
    if (!path) return "";
    std::string p(path);
    std::string bundle_dir;
    std::string user_dir;
    {
        std::lock_guard lock(g_path_mutex);
        bundle_dir = g_app_bundle_dir;
        user_dir = g_user_data_dir;
    }
    if (!user_dir.empty()) {
        if (p == "~" || p.rfind("~/", 0) == 0) {
            p = user_dir + "/home" + (p.size() > 1 ? p.substr(1) : "");
        } else if (p.rfind("/Users/", 0) == 0) {
            auto slash = p.find('/', 7);
            if (slash != std::string::npos) {
                p = user_dir + "/home" + p.substr(slash);
            }
        } else if (p.rfind("/Library/", 0) == 0) {
            p = user_dir + "/home" + p;
        } else if (p == "/tmp" || p.rfind("/tmp/", 0) == 0) {
            p = user_dir + p;
        } else if (p.rfind("/var/tmp/", 0) == 0) {
            p = user_dir + p.substr(4);
        }
    }
    if (!bundle_dir.empty() && p.rfind("/Applications/Cyberpunk 2077/", 0) == 0) {
        p = bundle_dir + "/" + p.substr(std::strlen("/Applications/Cyberpunk 2077/"));
    }
    // Engine config overrides (the launcher's old "engine graphics" page). The launcher writes <data>/config_overrides/user.ini (the
    // game folder is read-only for us) and it is served as
    //  - <game>/engine/config/platform/mac/user.ini: the engine loads every .ini of that folder, which it lists with
    //    opendir/readdir (darwin_opendir adds the virtual entry); this is the folder the PC tweak guides use
    //    (engine/config/platform/pc/user.ini). 0.1.78-0.1.80 served only the next path and the toggles had no
    //    visible effect;
    //  - <game>/r6/config/user.ini, which the game also opens (after the config folders).
    auto ends_with_ci = [&](const char* suffix) {
        const size_t n = std::strlen(suffix);
        return p.size() > n && ascii_ieq(p.c_str() + p.size() - n, suffix);
    };
    if (!user_dir.empty() && (ends_with_ci("/r6/config/user.ini") || ends_with_ci(kPlatformUserIni))) {
        const std::string ov = user_dir + "/config_overrides/user.ini";
        struct stat st {};
        if (::stat(ov.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            CYP_LOGI(kTag, "Engine config override served for '%s'", p.c_str());
            static std::atomic<bool> s_logged{false};
            if (!s_logged.exchange(true)) {
                CYP_LOGI(kTag, "Engine config override: '%s' served from '%s' (%lld bytes)", p.c_str(), ov.c_str(),
                         static_cast<long long>(st.st_size));
                if (FILE* f = std::fopen(ov.c_str(), "r")) {
                    char line[256];
                    while (std::fgets(line, sizeof(line), f)) {
                        size_t n = std::strlen(line);
                        while (n && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
                        if (n) CYP_LOGI(kTag, "  user.ini: %s", line);
                    }
                    std::fclose(f);
                }
            }
            return ov;
        }
    }
    return resolve_ci_path(p);
}

namespace {
// Evidence for the engine config overrides: once per file, the sections of the game's rendering.ini that control
// feature toggles, shadows, anti-aliasing and upscaling (exact key names and defaults for user.ini).
void log_rendering_ini_once(const std::string& mapped) {
    static const char* kFiles[] = {"engine/config/base/rendering.ini", "engine/config/platform/mac/rendering.ini"};
    static std::atomic<bool> s_done[2]{};
    for (int k = 0; k < 2; ++k) {
        const size_t n = std::strlen(kFiles[k]);
        if (mapped.size() < n || !ascii_ieq(mapped.c_str() + mapped.size() - n, kFiles[k])) continue;
        if (s_done[k].exchange(true)) return;
        FILE* f = std::fopen(mapped.c_str(), "r");
        if (!f) return;
        auto interesting = [](const std::string& sec) {
            static const char* kKeys[] = {"featuretoggles", "shadow", "antialias", "txaa", "taa", "upscal",
                                          "dynamicres", "fsr", "metalfx", "quality"};
            std::string l = sec;
            for (char& c : l) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            for (const char* key : kKeys) {
                if (l.find(key) != std::string::npos) return true;
            }
            return false;
        };
        std::string sec;
        bool show = false;
        int lines = 0;
        char buf[512];
        while (std::fgets(buf, sizeof(buf), f) && lines < 600) {
            std::string line(buf);
            while (!line.empty() && (line.back() == '\n' || line.back() == '\r')) line.pop_back();
            if (line.empty()) continue;
            if (line[0] == '[') {
                sec = line;
                show = interesting(sec);
                CYP_LOGI(kTag, "rendering.ini %s: %s", k == 0 ? "base" : "mac", line.c_str());
                ++lines;
                continue;
            }
            if (show) {
                CYP_LOGI(kTag, "rendering.ini %s:   %s", k == 0 ? "base" : "mac", line.c_str());
                ++lines;
            }
        }
        std::fclose(f);
        return;
    }
}
}  // namespace

// --- Exported Darwin C ABI wrappers ---

extern "C" int* darwin___error() {
    return &g_darwin_errno;
}

extern "C" int darwin_open_mode(const char* path, int oflag, int mode_arg) {
    mode_t mode = (oflag & kDarwinOCreat) ? static_cast<mode_t>(mode_arg) : 0;
    std::string mapped = remap_darwin_path(path);
    if (oflag & kDarwinOCreat) {
        ensure_user_parent_dirs(mapped);
    }
    int fd = ::open(mapped.c_str(), open_flags_darwin_to_linux(oflag), mode);
    if (fd < 0) {
        sync_darwin_errno_from_host();
        if (is_nonempty_path(path)) {
            CYP_LOGW(kTag, "open failed: '%s' -> '%s' (errno=%d)", path, mapped.c_str(), errno);
        }
    } else {
        CYP_LOGI(kTag, "open ok(%d): '%s'", fd, mapped.c_str());
        log_rendering_ini_once(mapped);
    }
    return fd;
}

extern "C" FILE* darwin_fopen(const char* path, const char* mode) {
    std::string mapped = remap_darwin_path(path);
    if (mode && (std::strchr(mode, 'w') != nullptr || std::strchr(mode, 'a') != nullptr)) {
        ensure_user_parent_dirs(mapped);
    }
    FILE* f = std::fopen(mapped.c_str(), mode);
    if (!f) {
        sync_darwin_errno_from_host();
        if (is_nonempty_path(path)) {
            CYP_LOGW(kTag, "fopen failed: '%s' -> '%s' (mode=%s, errno=%d)",
                     path, mapped.c_str(), mode ? mode : "", errno);
        }
    } else {
        CYP_LOGI(kTag, "fopen ok: '%s' (%s)", mapped.c_str(), mode ? mode : "");
    }
    return f;
}

extern "C" int darwin_open(const char* path, int oflag, ...) {
    int mode = 0;
    if (oflag & kDarwinOCreat) {
        va_list ap;
        va_start(ap, oflag);
        mode = va_arg(ap, int);
        va_end(ap);
    }
    return darwin_open_mode(path, oflag, mode);
}

extern "C" int darwin_close(int fd) {
    int r = ::close(fd);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" ssize_t darwin_read(int fd, void* buf, size_t n) {
    ssize_t r = ::read(fd, buf, n);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" ssize_t darwin_write(int fd, const void* buf, size_t n) {
    if ((fd == 1 || fd == 2) && buf && n > 0) {
        CYP_LOGI(kTag, "write(fd=%d, len=%zu): %.*s", fd, n, static_cast<int>(n > 200 ? 200 : n), static_cast<const char*>(buf));
    }
    ssize_t r = ::write(fd, buf, n);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" ssize_t darwin_pread(int fd, void* buf, size_t n, off_t off) {
    ssize_t r = ::pread(fd, buf, n, off);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" ssize_t darwin_pwrite(int fd, const void* buf, size_t n, off_t off) {
    ssize_t r = ::pwrite(fd, buf, n, off);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" off_t darwin_lseek(int fd, off_t off, int whence) {
    off_t r = ::lseek(fd, off, whence);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_stat(const char* path, DarwinStat* out) {
    if (!out) {
        g_darwin_errno = kDarwinEFAULT;
        return -1;
    }
    struct stat st{};
    std::string mapped = remap_darwin_path(path);
    int r = ::stat(mapped.c_str(), &st);
    if (r < 0) {
        sync_darwin_errno_from_host();
        if (is_nonempty_path(path)) {
            CYP_LOGW(kTag, "stat failed: '%s' -> '%s' (errno=%d)", path, mapped.c_str(), errno);
        }
        return r;
    }
    CYP_LOGI(kTag, "stat ok: '%s'", mapped.c_str());
    convert_stat(st, out);
    return 0;
}

extern "C" int darwin_lstat(const char* path, DarwinStat* out) {
    if (!out) {
        g_darwin_errno = kDarwinEFAULT;
        return -1;
    }
    struct stat st{};
    std::string mapped = remap_darwin_path(path);
    int r = ::lstat(mapped.c_str(), &st);
    if (r < 0) {
        sync_darwin_errno_from_host();
        if (is_nonempty_path(path)) {
            CYP_LOGW(kTag, "lstat failed: '%s' -> '%s' (errno=%d)", path, mapped.c_str(), errno);
        }
        return r;
    }
    CYP_LOGI(kTag, "lstat ok: '%s'", mapped.c_str());
    convert_stat(st, out);
    return 0;
}

extern "C" int darwin_fstat(int fd, DarwinStat* out) {
    if (!out) {
        g_darwin_errno = kDarwinEFAULT;
        return -1;
    }
    struct stat st{};
    int r = ::fstat(fd, &st);
    if (r < 0) {
        sync_darwin_errno_from_host();
        return r;
    }
    convert_stat(st, out);
    return 0;
}

extern "C" int darwin_access(const char* path, int mode) {
    std::string mapped = remap_darwin_path(path);
    int r = ::access(mapped.c_str(), mode);
    if (r < 0) {
        sync_darwin_errno_from_host();
        if (is_nonempty_path(path)) {
            CYP_LOGW(kTag, "access failed: '%s' -> '%s' (errno=%d)", path, mapped.c_str(), errno);
        }
    }
    return r;
}

extern "C" int darwin_mkdir(const char* path, mode_t mode) {
    std::string mapped = remap_darwin_path(path);
    ensure_user_parent_dirs(mapped);
    int r = ::mkdir(mapped.c_str(), mode);
    if (r < 0) {
        sync_darwin_errno_from_host();
        if (errno != EEXIST && is_nonempty_path(path)) {
            CYP_LOGW(kTag, "mkdir failed: '%s' -> '%s' (errno=%d)", path, mapped.c_str(), errno);
        }
    } else {
        CYP_LOGI(kTag, "mkdir ok: '%s'", mapped.c_str());
    }
    return r;
}

extern "C" int darwin_unlink(const char* path) {
    std::string mapped = remap_darwin_path(path);
    int r = ::unlink(mapped.c_str());
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_rmdir(const char* path) {
    std::string mapped = remap_darwin_path(path);
    int r = ::rmdir(mapped.c_str());
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_rename(const char* oldp, const char* newp) {
    std::string m1 = remap_darwin_path(oldp);
    std::string m2 = remap_darwin_path(newp);
    int r = ::rename(m1.c_str(), m2.c_str());
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_chmod(const char* path, mode_t mode) {
    std::string mapped = remap_darwin_path(path);
    int r = ::chmod(mapped.c_str(), mode);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_fsync(int fd) {
    int r = ::fsync(fd);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_ftruncate(int fd, off_t length) {
    int r = ::ftruncate(fd, length);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_truncate(const char* path, off_t length) {
    std::string mapped = remap_darwin_path(path);
    int r = ::truncate(mapped.c_str(), length);
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" char* darwin_realpath(const char* path, char* resolved) {
    std::string mapped = remap_darwin_path(path);
    char* r = ::realpath(mapped.c_str(), resolved);
    if (!r) {
        sync_darwin_errno_from_host();
        CYP_LOGW(kTag, "realpath failed: '%s' -> '%s' (errno=%d)", path ? path : "", mapped.c_str(), errno);
    } else {
        CYP_LOGI(kTag, "realpath ok: '%s' -> '%s'", path ? path : "", r);
    }
    return r;
}

extern "C" int darwin_fcntl_arg(int fd, int cmd, intptr_t arg) {
    switch (cmd) {
        case 0: /* F_DUPFD */
            return ::fcntl(fd, F_DUPFD, static_cast<int>(arg));
        case 1: /* F_GETFD */
            return ::fcntl(fd, F_GETFD);
        case 2: /* F_SETFD */
            return ::fcntl(fd, F_SETFD, static_cast<int>(arg));
        case 3: /* F_GETFL */ {
            int lf = ::fcntl(fd, F_GETFL);
            if (lf < 0) {
                sync_darwin_errno_from_host();
                return -1;
            }
            int df = lf & O_ACCMODE;
            if (lf & O_NONBLOCK) df |= kDarwinONonblock;
            if (lf & O_APPEND) df |= kDarwinOAppend;
            return df;
        }
        case 4: /* F_SETFL */ {
            int lf = 0;
            if (arg & kDarwinONonblock) lf |= O_NONBLOCK;
            if (arg & kDarwinOAppend) lf |= O_APPEND;
            int r = ::fcntl(fd, F_SETFL, lf);
            if (r < 0) sync_darwin_errno_from_host();
            return r;
        }
        case 48: /* F_NOCACHE */
        case 51: /* F_FULLFSYNC */
            return 0;
        case 67: /* F_DUPFD_CLOEXEC */
            return ::fcntl(fd, F_DUPFD_CLOEXEC, static_cast<int>(arg));
        default:
            CYP_LOGW(kTag, "Unhandled fcntl cmd=%d on fd=%d", cmd, fd);
            return 0;
    }
}

extern "C" int darwin_fcntl(int fd, int cmd, ...) {
    va_list ap;
    va_start(ap, cmd);
    intptr_t arg = va_arg(ap, intptr_t);
    va_end(ap);
    return darwin_fcntl_arg(fd, cmd, arg);
}

extern "C" void* darwin_opendir(const char* name) {
    std::string mapped = remap_darwin_path(name);
    DIR* d = ::opendir(mapped.c_str());
    if (!d) {
        sync_darwin_errno_from_host();
        if (is_nonempty_path(name)) {
            CYP_LOGW(kTag, "opendir failed: '%s' -> '%s' (errno=%d)", name, mapped.c_str(), errno);
        }
        return nullptr;
    }
    CYP_LOGI(kTag, "opendir ok: '%s'", mapped.c_str());
    auto* wrap = new DarwinDirWrapper();
    wrap->host_dir = d;
    // Engine config override: list user.ini in the platform config folder (served by remap_darwin_path).
    std::string dir = mapped;
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    const size_t n = std::strlen(kPlatformConfigDir);
    if (dir.size() > n && ascii_ieq(dir.c_str() + dir.size() - n, kPlatformConfigDir)) {
        std::string user_dir;
        {
            std::lock_guard lock(g_path_mutex);
            user_dir = g_user_data_dir;
        }
        struct stat st {};
        if (!user_dir.empty() && ::stat((user_dir + "/config_overrides/user.ini").c_str(), &st) == 0 &&
            S_ISREG(st.st_mode)) {
            wrap->extra_name = "user.ini";
            CYP_LOGI(kTag, "Engine config override listed as '%s/user.ini'", dir.c_str());
        }
    }
    return wrap;
}

extern "C" DarwinDirent* darwin_readdir(void* raw_dir) {
    auto* wrap = static_cast<DarwinDirWrapper*>(raw_dir);
    if (!wrap || !wrap->host_dir) return nullptr;
    errno = 0;
    struct dirent* e = ::readdir(wrap->host_dir);
    // A real user.ini in the folder wins over the virtual entry (it is then served the override anyway).
    if (e && !wrap->extra_name.empty() && ascii_ieq(e->d_name, wrap->extra_name.c_str())) wrap->saw_extra = true;
    if (!e) {
        if (errno != 0) {
            sync_darwin_errno_from_host();
            return nullptr;
        }
        if (wrap->extra_name.empty() || wrap->saw_extra) return nullptr;
        wrap->saw_extra = true;
        std::memset(&wrap->current, 0, sizeof(wrap->current));
        wrap->current.d_ino = 0x6d326400u;  // any non-zero inode: zero marks a deleted entry
        wrap->current.d_type = DT_REG;
        const size_t len = std::min(wrap->extra_name.size(), sizeof(wrap->current.d_name) - 1);
        std::memcpy(wrap->current.d_name, wrap->extra_name.data(), len);
        wrap->current.d_namlen = static_cast<uint16_t>(len);
        wrap->current.d_reclen = static_cast<uint16_t>(sizeof(DarwinDirent));
        return &wrap->current;
    }
    std::memset(&wrap->current, 0, sizeof(wrap->current));
    wrap->current.d_ino = e->d_ino;
    wrap->current.d_seekoff = static_cast<uint64_t>(e->d_off);
    wrap->current.d_type = e->d_type;
    size_t len = std::strlen(e->d_name);
    if (len >= sizeof(wrap->current.d_name)) len = sizeof(wrap->current.d_name) - 1;
    std::memcpy(wrap->current.d_name, e->d_name, len);
    wrap->current.d_name[len] = '\0';
    wrap->current.d_namlen = static_cast<uint16_t>(len);
    wrap->current.d_reclen = static_cast<uint16_t>(sizeof(DarwinDirent));
    return &wrap->current;
}

extern "C" int darwin_readdir_r(void* raw_dir, DarwinDirent* entry, DarwinDirent** result) {
    auto* d = darwin_readdir(raw_dir);
    if (!d) {
        *result = nullptr;
        return 0;
    }
    std::memcpy(entry, d, sizeof(DarwinDirent));
    *result = entry;
    return 0;
}

extern "C" int darwin_closedir(void* raw_dir) {
    auto* wrap = static_cast<DarwinDirWrapper*>(raw_dir);
    if (!wrap) return -1;
    int r = ::closedir(wrap->host_dir);
    delete wrap;
    if (r < 0) sync_darwin_errno_from_host();
    return r;
}

extern "C" int darwin_statvfs(const char* path, DarwinStatvfs* out) {
    if (!out) {
        g_darwin_errno = kDarwinEFAULT;
        return -1;
    }
    struct statvfs sv{};
    std::string mapped = remap_darwin_path(path);
    int r = ::statvfs(mapped.c_str(), &sv);
    if (r < 0) {
        sync_darwin_errno_from_host();
        return r;
    }
    out->f_bsize = sv.f_bsize;
    out->f_frsize = sv.f_frsize;
    out->f_blocks = static_cast<uint32_t>(sv.f_blocks);
    out->f_bfree = static_cast<uint32_t>(sv.f_bfree);
    out->f_bavail = static_cast<uint32_t>(sv.f_bavail);
    out->f_files = static_cast<uint32_t>(sv.f_files);
    out->f_ffree = static_cast<uint32_t>(sv.f_ffree);
    out->f_favail = static_cast<uint32_t>(sv.f_favail);
    out->f_fsid = sv.f_fsid;
    out->f_flag = sv.f_flag;
    out->f_namemax = sv.f_namemax;
    return 0;
}

extern "C" const char* darwin_strerror(int darwin_err) {
    return ::strerror(darwin_errno_to_linux(darwin_err));
}

extern "C" int darwin_strerror_r(int darwin_err, char* buf, size_t len) {
    if (!buf || len == 0) return kDarwinEINVAL;
    const char* msg = ::strerror(darwin_errno_to_linux(darwin_err));
    std::snprintf(buf, len, "%s", msg ? msg : "Unknown error");
    return 0;
}

}  // namespace cyport::darwin
