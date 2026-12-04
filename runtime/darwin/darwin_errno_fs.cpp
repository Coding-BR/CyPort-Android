#include "darwin_abi.hpp"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <strings.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

#include "../core/logger.hpp"

namespace cyport::darwin {
namespace {

constexpr const char* kTag = "CYP_FS";

thread_local int g_darwin_errno = 0;

std::mutex g_path_mutex;
std::string g_app_bundle_dir;
std::string g_user_data_dir;

// set_game_file_override: game path suffix -> host file in the runtime's data folder.
struct GameFileOverride {
    std::string suffix;
    std::string host_path;
    bool logged = false;
};
std::vector<GameFileOverride> g_file_overrides;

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
    // Listing evidence for the game's archive folders (log_dir_listing): the folder and the names handed out.
    std::string path;
    bool record = false;
    bool read_error = false;
    std::vector<std::string> names;
};

// One line per archive folder listing the game reads, again only when the names change. The game finds its .archive
// files by listing archive/<platform>/content and ep1; a phone where it opened only some of them while the launcher's
// check (stat by name) found them all (nubia NX741J, log cyport_20261203_162116) needs to show what the listing held.
bool is_archive_listing(const std::string& dir) {
    std::string low(dir);
    for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return low.find("/archive") != std::string::npos;
}

void log_dir_listing(const DarwinDirWrapper& w) {
    static std::mutex s_mutex;
    static std::vector<std::pair<std::string, std::string>> s_seen;  // folder -> joined names last logged
    std::vector<std::string> sorted = w.names;
    std::sort(sorted.begin(), sorted.end());
    std::string joined;
    size_t archives = 0;
    for (const auto& n : sorted) {
        if (n == "." || n == "..") continue;
        if (!joined.empty()) joined += ' ';
        joined += n;
        if (n.size() > 8 && strcasecmp(n.c_str() + n.size() - 8, ".archive") == 0) ++archives;
    }
    {
        std::lock_guard lock(s_mutex);
        auto it = std::find_if(s_seen.begin(), s_seen.end(), [&](const auto& s) { return s.first == w.path; });
        if (it != s_seen.end()) {
            if (it->second == joined) return;
            it->second = joined;
        } else {
            if (s_seen.size() >= 32) return;
            s_seen.emplace_back(w.path, joined);
        }
    }
    const size_t entries = sorted.size() - static_cast<size_t>(std::count(sorted.begin(), sorted.end(), ".")) -
                           static_cast<size_t>(std::count(sorted.begin(), sorted.end(), ".."));
    CYP_LOGI(kTag, "Listing read by the game: '%s': %zu entries (%zu .archive)%s: %s", w.path.c_str(), entries,
             archives, w.read_error ? " - ENDED BY A READ ERROR" : "", joined.c_str());
}

// Host (bionic / Linux) errno <-> Darwin errno, matched by name. 1..34 share their numbers except 11 (Linux EAGAIN,
// Darwin EDEADLK). Linux has one value for EOPNOTSUPP and ENOTSUP (95); it maps to Darwin ENOTSUP (45), the value
// Apple's file and thread APIs return; Darwin EOPNOTSUPP (102, sockets) maps back to it in build_darwin_to_host().
struct ErrnoPair {
    int host;
    int darwin;
};

constexpr ErrnoPair kErrnoPairs[] = {
    {EPERM, kDarwinEPERM},
    {ENOENT, kDarwinENOENT},
    {ESRCH, kDarwinESRCH},
    {EINTR, kDarwinEINTR},
    {EIO, kDarwinEIO},
    {ENXIO, kDarwinENXIO},
    {E2BIG, kDarwinE2BIG},
    {ENOEXEC, kDarwinENOEXEC},
    {EBADF, kDarwinEBADF},
    {ECHILD, kDarwinECHILD},
    {EAGAIN, kDarwinEAGAIN},
    {ENOMEM, kDarwinENOMEM},
    {EACCES, kDarwinEACCES},
    {EFAULT, kDarwinEFAULT},
    {ENOTBLK, kDarwinENOTBLK},
    {EBUSY, kDarwinEBUSY},
    {EEXIST, kDarwinEEXIST},
    {EXDEV, kDarwinEXDEV},
    {ENODEV, kDarwinENODEV},
    {ENOTDIR, kDarwinENOTDIR},
    {EISDIR, kDarwinEISDIR},
    {EINVAL, kDarwinEINVAL},
    {ENFILE, kDarwinENFILE},
    {EMFILE, kDarwinEMFILE},
    {ENOTTY, kDarwinENOTTY},
    {ETXTBSY, kDarwinETXTBSY},
    {EFBIG, kDarwinEFBIG},
    {ENOSPC, kDarwinENOSPC},
    {ESPIPE, kDarwinESPIPE},
    {EROFS, kDarwinEROFS},
    {EMLINK, kDarwinEMLINK},
    {EPIPE, kDarwinEPIPE},
    {EDOM, kDarwinEDOM},
    {ERANGE, kDarwinERANGE},
    {EDEADLK, kDarwinEDEADLK},
    {ENAMETOOLONG, kDarwinENAMETOOLONG},
    {ENOLCK, kDarwinENOLCK},
    {ENOSYS, kDarwinENOSYS},
    {ENOTEMPTY, kDarwinENOTEMPTY},
    {ELOOP, kDarwinELOOP},
    {ENOMSG, kDarwinENOMSG},
    {EIDRM, kDarwinEIDRM},
    {ENOSTR, kDarwinENOSTR},
    {ENODATA, kDarwinENODATA},
    {ETIME, kDarwinETIME},
    {ENOSR, kDarwinENOSR},
    {EREMOTE, kDarwinEREMOTE},
    {ENOLINK, kDarwinENOLINK},
    {EPROTO, kDarwinEPROTO},
    {EMULTIHOP, kDarwinEMULTIHOP},
    {EBADMSG, kDarwinEBADMSG},
    {EOVERFLOW, kDarwinEOVERFLOW},
    {EILSEQ, kDarwinEILSEQ},
    {EUSERS, kDarwinEUSERS},
    {ENOTSOCK, kDarwinENOTSOCK},
    {EDESTADDRREQ, kDarwinEDESTADDRREQ},
    {EMSGSIZE, kDarwinEMSGSIZE},
    {EPROTOTYPE, kDarwinEPROTOTYPE},
    {ENOPROTOOPT, kDarwinENOPROTOOPT},
    {EPROTONOSUPPORT, kDarwinEPROTONOSUPPORT},
    {ESOCKTNOSUPPORT, kDarwinESOCKTNOSUPPORT},
    {EOPNOTSUPP, kDarwinENOTSUP},
    {EPFNOSUPPORT, kDarwinEPFNOSUPPORT},
    {EAFNOSUPPORT, kDarwinEAFNOSUPPORT},
    {EADDRINUSE, kDarwinEADDRINUSE},
    {EADDRNOTAVAIL, kDarwinEADDRNOTAVAIL},
    {ENETDOWN, kDarwinENETDOWN},
    {ENETUNREACH, kDarwinENETUNREACH},
    {ENETRESET, kDarwinENETRESET},
    {ECONNABORTED, kDarwinECONNABORTED},
    {ECONNRESET, kDarwinECONNRESET},
    {ENOBUFS, kDarwinENOBUFS},
    {EISCONN, kDarwinEISCONN},
    {ENOTCONN, kDarwinENOTCONN},
    {ESHUTDOWN, kDarwinESHUTDOWN},
    {ETOOMANYREFS, kDarwinETOOMANYREFS},
    {ETIMEDOUT, kDarwinETIMEDOUT},
    {ECONNREFUSED, kDarwinECONNREFUSED},
    {EHOSTDOWN, kDarwinEHOSTDOWN},
    {EHOSTUNREACH, kDarwinEHOSTUNREACH},
    {EALREADY, kDarwinEALREADY},
    {EINPROGRESS, kDarwinEINPROGRESS},
    {ESTALE, kDarwinESTALE},
    {EDQUOT, kDarwinEDQUOT},
    {ECANCELED, kDarwinECANCELED},
    {EOWNERDEAD, kDarwinEOWNERDEAD},
    {ENOTRECOVERABLE, kDarwinENOTRECOVERABLE},
};

constexpr int kHostErrnoLimit = 134;  // Linux errno values are 1..133 (EHWPOISON)

constexpr bool errno_pairs_valid() {
    for (size_t i = 0; i < std::size(kErrnoPairs); ++i) {
        const ErrnoPair& a = kErrnoPairs[i];
        if (a.host <= 0 || a.host >= kHostErrnoLimit || a.darwin <= 0 || a.darwin > kDarwinELAST) return false;
        for (size_t j = i + 1; j < std::size(kErrnoPairs); ++j) {
            if (a.host == kErrnoPairs[j].host || a.darwin == kErrnoPairs[j].darwin) return false;
        }
    }
    return true;
}
static_assert(errno_pairs_valid(), "errno table: value out of range or listed twice");

constexpr std::array<int16_t, kHostErrnoLimit> build_host_to_darwin() {
    std::array<int16_t, kHostErrnoLimit> t{};
    for (const ErrnoPair& p : kErrnoPairs) t[p.host] = static_cast<int16_t>(p.darwin);
    return t;
}

constexpr std::array<int16_t, kDarwinELAST + 1> build_darwin_to_host() {
    std::array<int16_t, kDarwinELAST + 1> t{};
    for (const ErrnoPair& p : kErrnoPairs) t[p.darwin] = static_cast<int16_t>(p.host);
    t[kDarwinEOPNOTSUPP] = EOPNOTSUPP;  // Linux has one value for both
    t[kDarwinENOATTR] = ENODATA;        // Linux xattr calls report a missing attribute as ENODATA
    return t;
}

constexpr auto kHostToDarwin = build_host_to_darwin();
constexpr auto kDarwinToHost = build_darwin_to_host();

// Darwin codes without a Linux counterpart: strerror() text as Apple's libc prints it.
const char* darwin_only_errno_message(int darwin_err) {
    switch (darwin_err) {
        case kDarwinEPROCLIM: return "Too many processes";
        case kDarwinEBADRPC: return "RPC struct is bad";
        case kDarwinERPCMISMATCH: return "RPC version wrong";
        case kDarwinEPROGUNAVAIL: return "RPC prog. not avail";
        case kDarwinEPROGMISMATCH: return "Program version wrong";
        case kDarwinEPROCUNAVAIL: return "Bad procedure for program";
        case kDarwinEFTYPE: return "Inappropriate file type or format";
        case kDarwinEAUTH: return "Authentication error";
        case kDarwinENEEDAUTH: return "Need authenticator";
        case kDarwinEPWROFF: return "Device power is off";
        case kDarwinEDEVERR: return "Device error";
        case kDarwinEBADEXEC: return "Bad executable (or shared library)";
        case kDarwinEBADARCH: return "Bad CPU type in executable";
        case kDarwinESHLIBVERS: return "Shared library version mismatch";
        case kDarwinEBADMACHO: return "Malformed Mach-o file";
        case kDarwinENOATTR: return "Attribute not found";
        case kDarwinEOPNOTSUPP: return "Operation not supported on socket";
        case kDarwinENOPOLICY: return "Policy not found";
        case kDarwinEQFULL: return "Interface output queue is full";
        default: return nullptr;
    }
}

// One bit per errno value and direction (values >= 191 share the last bit), so each unmapped value is logged once.
std::atomic<uint64_t> g_unmapped_errno_logged[2][3];

void log_unmapped_errno_once(int direction, int value) {
    const unsigned idx = (value >= 0 && value < 191) ? static_cast<unsigned>(value) : 191u;
    const uint64_t bit = 1ull << (idx & 63u);
    if (g_unmapped_errno_logged[direction][idx >> 6].fetch_or(bit, std::memory_order_relaxed) & bit) return;
    const int saved = errno;
    if (direction == 0) {
        CYP_LOGW(kTag, "errno: host errno %d (%s) has no Darwin equivalent; the game sees EINVAL (logged once)",
                 value, ::strerror(value));
    } else {
        CYP_LOGW(kTag, "errno: Darwin errno %d has no host equivalent; using EINVAL (logged once)", value);
    }
    errno = saved;
}

}  // namespace

int linux_errno_to_darwin(int linux_err) {
    if (linux_err == 0) return 0;
    if (linux_err > 0 && linux_err < kHostErrnoLimit && kHostToDarwin[linux_err] != 0) {
        return kHostToDarwin[linux_err];
    }
    log_unmapped_errno_once(0, linux_err);
    return kDarwinEINVAL;
}

int darwin_errno_to_linux(int darwin_err) {
    if (darwin_err == 0) return 0;
    if (darwin_err > 0 && darwin_err <= kDarwinELAST && kDarwinToHost[darwin_err] != 0) {
        return kDarwinToHost[darwin_err];
    }
    log_unmapped_errno_once(1, darwin_err);
    return EINVAL;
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

void log_game_archive_tree(const std::string& game_root) {
    auto list = [](const std::string& dir, std::vector<std::string>* names, int* err) -> bool {
        *err = 0;
        DIR* d = ::opendir(dir.c_str());
        if (!d) {
            *err = errno;
            return false;
        }
        errno = 0;
        while (struct dirent* e = ::readdir(d)) {
            if (std::strcmp(e->d_name, ".") != 0 && std::strcmp(e->d_name, "..") != 0) names->emplace_back(e->d_name);
            errno = 0;
        }
        *err = errno;
        ::closedir(d);
        std::sort(names->begin(), names->end());
        return true;
    };
    auto join = [](const std::vector<std::string>& v) {
        std::string s;
        for (const auto& n : v) {
            if (!s.empty()) s += ' ';
            s += n;
        }
        return s;
    };
    // The archive folder in whatever case it has.
    std::vector<std::string> top;
    int err = 0;
    if (!list(game_root, &top, &err)) {
        CYP_LOGW(kTag, "Game archives: cannot list '%s' (errno=%d)", game_root.c_str(), err);
        return;
    }
    std::vector<std::string> archive_dirs;
    for (const auto& n : top) {
        if (strcasecmp(n.c_str(), "archive") == 0) archive_dirs.push_back(n);
    }
    if (archive_dirs.empty()) {
        CYP_LOGW(kTag, "Game archives: '%s' has no archive folder (entries: %s)", game_root.c_str(), join(top).c_str());
        return;
    }
    for (const auto& a : archive_dirs) {
        const std::string adir = game_root + "/" + a;
        std::vector<std::string> platforms;
        list(adir, &platforms, &err);
        CYP_LOGI(kTag, "Game archives: '%s' holds: %s%s", adir.c_str(), join(platforms).c_str(),
                 err ? " - LISTING ENDED BY A READ ERROR" : "");
        for (const auto& p : platforms) {
            const std::string pdir = adir + "/" + p;
            std::vector<std::string> subs;
            if (!list(pdir, &subs, &err)) continue;
            for (const auto& s : subs) {
                const std::string sdir = pdir + "/" + s;
                std::vector<std::string> files;
                if (!list(sdir, &files, &err)) continue;
                std::vector<std::string> archives;
                long long bytes = 0;
                for (const auto& f : files) {
                    if (f.size() <= 8 || strcasecmp(f.c_str() + f.size() - 8, ".archive") != 0) continue;
                    archives.push_back(f);
                    struct stat st {};
                    if (::stat((sdir + "/" + f).c_str(), &st) == 0) bytes += st.st_size;
                }
                CYP_LOGI(kTag, "Game archives: '%s': %zu entries, %zu .archive (%.2f GB)%s: %s", sdir.c_str(),
                         files.size(), archives.size(), static_cast<double>(bytes) / 1e9,
                         err ? " - LISTING ENDED BY A READ ERROR" : "", join(archives).c_str());
            }
        }
    }
}

void set_game_file_override(const std::string& suffix, const std::string& host_path) {
    std::lock_guard lock(g_path_mutex);
    for (auto it = g_file_overrides.begin(); it != g_file_overrides.end(); ++it) {
        if (it->suffix == suffix) {
            g_file_overrides.erase(it);
            break;
        }
    }
    if (!suffix.empty() && !host_path.empty()) g_file_overrides.push_back({suffix, host_path, false});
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

// One line per folder entry whose letter case differed from the game's request (e.g. archive/mac -> archive/Mac).
void log_case_resolved_once(const std::string& dir, const std::string& asked, const std::string& found) {
    static std::mutex s_mutex;
    static std::vector<std::string> s_seen;
    const std::string key = dir + "/" + found;
    {
        std::lock_guard lock(s_mutex);
        if (std::find(s_seen.begin(), s_seen.end(), key) != s_seen.end()) return;
        if (s_seen.size() >= 64) return;
        s_seen.push_back(key);
    }
    CYP_LOGW(kTag, "Path case: '%s' found as '%s' in '%s' (this storage tells letter case apart; macOS does not, "
             "and the game relies on that)", asked.c_str(), found.c_str(), dir.c_str());
}

// macOS volumes are case-insensitive by default and the game relies on it: it opens archive/mac/... while the install
// copied from a PC or a GOG download has archive/Mac. Android shared storage is case-insensitive on most phones but not
// on all (friend's Xiaomi, Android 16, log cyport_20261202_213057: archive/Mac with all 61 files present, yet
// archive/mac/content -> ENOENT and the game stopped itself 0.8 s after start).
//
// A path that does not exist as written is resolved one component at a time. A component that exists as written is kept
// without listing its folder; only a missing one is looked up, case-insensitively, among its folder's entries. Until
// 0.1.256 every folder from "/" down was listed, and an app may not list /storage/emulated, so the walk gave up there,
// long before the game folder, and returned the path unchanged.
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

        if (!out.empty() && out.back() != '/') out.push_back('/');
        std::string matched = tok;
        if (still_exists && tok != "." && tok != "..") {
            struct stat st {};
            if (::lstat((out + tok).c_str(), &st) != 0) {
                // Not there as written: the folder's entry with the same name in another letter case, if any.
                const std::string dir_path = out.empty() ? std::string(".") : out;
                bool found = false;
                if (DIR* dir = ::opendir(dir_path.c_str())) {
                    while (struct dirent* de = ::readdir(dir)) {
                        if (ascii_ieq(de->d_name, tok.c_str())) {
                            matched = de->d_name;
                            found = true;
                            break;
                        }
                    }
                    ::closedir(dir);
                }
                if (found) {
                    std::string shown = dir_path;
                    if (shown.size() > 1 && shown.back() == '/') shown.pop_back();
                    log_case_resolved_once(shown, tok, matched);
                } else {
                    still_exists = false;
                }
            }
        }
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
    // Game files the runtime serves changed copies of (set_game_file_override), e.g. the platform options.json of the
    // launcher's FSR 3 test.
    {
        std::lock_guard lock(g_path_mutex);
        for (auto& o : g_file_overrides) {
            if (!ends_with_ci(o.suffix.c_str())) continue;
            if (!o.logged) {
                o.logged = true;
                CYP_LOGI(kTag, "Game file override: '%s' served from '%s'", p.c_str(), o.host_path.c_str());
            }
            return o.host_path;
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

namespace {

// Darwin <sys/fcntl.h> commands that differ from Linux or do not exist there.
constexpr int kDarwinFRdAdvise = 44;
constexpr int kDarwinFRdAhead = 45;
constexpr int kDarwinFNoCache = 48;
constexpr int kDarwinFGetPath = 50;
constexpr int kDarwinFFullFsync = 51;
constexpr int kDarwinFDupFdCloexec = 67;
constexpr int kDarwinFBarrierFsync = 85;
constexpr size_t kDarwinMaxPathLen = 1024;  // MAXPATHLEN: F_GETPATH's buffer size

struct DarwinRadvisory {  // struct radvisory (F_RDADVISE)
    int64_t ra_offset;
    int32_t ra_count;
};

// One bit per fcntl command value (values >= 127 share the last bit): first use of a command is logged once.
std::atomic<uint64_t> g_fcntl_cmd_logged[2];

bool first_fcntl_use(int cmd) {
    const unsigned idx = (cmd >= 0 && cmd < 127) ? static_cast<unsigned>(cmd) : 127u;
    const uint64_t bit = 1ull << (idx & 63u);
    return (g_fcntl_cmd_logged[idx >> 6].fetch_or(bit, std::memory_order_relaxed) & bit) == 0;
}

std::string fd_host_path(int fd) {
    char link[32];
    std::snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
    char buf[4096];
    ssize_t n = ::readlink(link, buf, sizeof(buf) - 1);
    if (n < 0) return {};
    return std::string(buf, static_cast<size_t>(n));
}

std::atomic<uint64_t> g_fadvise_failure_logged;  // bit per fcntl command (all users are < 64)

// posix_fadvise() returns an error number instead of setting errno. A bad descriptor fails as on Darwin; anything
// else (a pipe, a file system without advice support) only loses the hint and is logged.
int apply_fadvise(int fd, int cmd, off_t offset, off_t len, int advice) {
    const int err = ::posix_fadvise(fd, offset, len, advice);
    if (err == 0) return 0;
    if (err == EBADF) {
        g_darwin_errno = kDarwinEBADF;
        return -1;
    }
    const uint64_t bit = 1ull << (static_cast<unsigned>(cmd) & 63u);
    if ((g_fadvise_failure_logged.fetch_or(bit, std::memory_order_relaxed) & bit) == 0) {
        CYP_LOGW(kTag, "fcntl cmd=%d: posix_fadvise(advice=%d) on fd=%d failed (%s); hint ignored (logged once)", cmd,
                 advice, fd, ::strerror(err));
    }
    return 0;
}

}  // namespace

// Reached from cyp_darwin_fcntl (darwin_crt.cpp) by a tail branch, so the return address is the game's call site.
extern "C" int darwin_fcntl_arg(int fd, int cmd, intptr_t arg) {
    switch (cmd) {
        case 0: /* F_DUPFD */ {
            int r = ::fcntl(fd, F_DUPFD, static_cast<int>(arg));
            if (r < 0) sync_darwin_errno_from_host();
            return r;
        }
        case 1: /* F_GETFD */ {
            int r = ::fcntl(fd, F_GETFD);
            if (r < 0) sync_darwin_errno_from_host();
            return r;
        }
        case 2: /* F_SETFD */ {
            int r = ::fcntl(fd, F_SETFD, static_cast<int>(arg));
            if (r < 0) sync_darwin_errno_from_host();
            return r;
        }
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
        case kDarwinFRdAdvise: {
            const auto* ra = reinterpret_cast<const DarwinRadvisory*>(arg);
            if (!ra) {
                g_darwin_errno = kDarwinEFAULT;
                return -1;
            }
            if (first_fcntl_use(cmd)) {
                CYP_LOGI(kTag, "fcntl F_RDADVISE first use: fd=%d '%s' offset=%lld count=%d (posix_fadvise WILLNEED)",
                         fd, fd_host_path(fd).c_str(), static_cast<long long>(ra->ra_offset), ra->ra_count);
            }
            return apply_fadvise(fd, cmd, static_cast<off_t>(ra->ra_offset), static_cast<off_t>(ra->ra_count),
                                 POSIX_FADV_WILLNEED);
        }
        case kDarwinFRdAhead:
            if (first_fcntl_use(cmd)) {
                CYP_LOGI(kTag, "fcntl F_RDAHEAD first use: fd=%d '%s' on=%d", fd, fd_host_path(fd).c_str(),
                         static_cast<int>(arg != 0));
            }
            return apply_fadvise(fd, cmd, 0, 0, arg != 0 ? POSIX_FADV_NORMAL : POSIX_FADV_RANDOM);
        case kDarwinFNoCache:
            // Darwin turns the unified buffer cache off for this descriptor. Linux has no per-descriptor switch
            // short of O_DIRECT (aligned I/O only), so the reads stay cached; FADV_NOREUSE marks them as
            // use-once where the kernel supports it (Linux 6.3+). See docs/workarounds.md.
            if (first_fcntl_use(cmd)) {
                CYP_LOGI(kTag, "fcntl F_NOCACHE first use: fd=%d '%s' on=%d (page cache stays on; FADV_NOREUSE)", fd,
                         fd_host_path(fd).c_str(), static_cast<int>(arg != 0));
            }
            if (arg != 0) return apply_fadvise(fd, cmd, 0, 0, POSIX_FADV_NOREUSE);
            return 0;
        case kDarwinFGetPath: {
            char* out = reinterpret_cast<char*>(arg);
            if (!out) {
                g_darwin_errno = kDarwinEFAULT;
                return -1;
            }
            char link[32];
            std::snprintf(link, sizeof(link), "/proc/self/fd/%d", fd);
            char buf[kDarwinMaxPathLen + 1];
            ssize_t n = ::readlink(link, buf, sizeof(buf));
            if (n < 0) {
                // A closed descriptor makes the /proc link disappear: report it as Darwin does.
                if (errno == ENOENT) errno = EBADF;
                sync_darwin_errno_from_host();
                return -1;
            }
            if (static_cast<size_t>(n) >= kDarwinMaxPathLen) {
                g_darwin_errno = kDarwinENOSPC;  // XNU build_path() runs out of the MAXPATHLEN buffer with ENOSPC
                return -1;
            }
            std::memcpy(out, buf, static_cast<size_t>(n));
            out[n] = '\0';
            if (first_fcntl_use(cmd)) CYP_LOGI(kTag, "fcntl F_GETPATH first use: fd=%d -> '%s'", fd, out);
            return 0;
        }
        case kDarwinFFullFsync:
        case kDarwinFBarrierFsync: {
            if (first_fcntl_use(cmd)) {
                CYP_LOGI(kTag, "fcntl %s first use: fd=%d '%s' (fsync)",
                         cmd == kDarwinFFullFsync ? "F_FULLFSYNC" : "F_BARRIERFSYNC", fd, fd_host_path(fd).c_str());
            }
            int r = ::fsync(fd);
            if (r < 0) sync_darwin_errno_from_host();
            return r;
        }
        case kDarwinFDupFdCloexec: {
            int r = ::fcntl(fd, F_DUPFD_CLOEXEC, static_cast<int>(arg));
            if (r < 0) sync_darwin_errno_from_host();
            return r;
        }
        default:
            // Not translated: still reported as success (the behaviour so far), but each command value is logged
            // once with its call site so the next step can be decided from the log.
            if (first_fcntl_use(cmd)) {
                CYP_LOGW(kTag, "Unhandled fcntl cmd=%d on fd=%d '%s' arg=0x%llx caller=%p: returning 0 (logged once "
                         "per cmd)", cmd, fd, fd_host_path(fd).c_str(), static_cast<unsigned long long>(arg),
                         __builtin_return_address(0));
            }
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
    if (is_archive_listing(mapped)) {
        wrap->record = true;
        wrap->path = mapped;
    }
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
            const int err = errno;
            CYP_LOGW(kTag, "readdir failed after %zu entries: '%s' (errno=%d): the listing the game gets is cut short",
                     wrap->names.size(), wrap->path.empty() ? "?" : wrap->path.c_str(), err);
            wrap->read_error = true;
            errno = err;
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
    if (wrap->record && wrap->names.size() < 4096) wrap->names.emplace_back(e->d_name);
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
    if (wrap->record) log_dir_listing(*wrap);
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

namespace {

// Message for a Darwin errno value, or nullptr when the value is not a Darwin errno (Apple then prints
// "Unknown error: N"; 0 is "Undefined error: 0").
const char* darwin_errno_message(int darwin_err) {
    if (const char* msg = darwin_only_errno_message(darwin_err)) return msg;
    if (darwin_err > 0 && darwin_err <= kDarwinELAST && kDarwinToHost[darwin_err] != 0) {
        return ::strerror(kDarwinToHost[darwin_err]);
    }
    return nullptr;
}

thread_local char g_strerror_buf[64];

}  // namespace

extern "C" const char* darwin_strerror(int darwin_err) {
    if (const char* msg = darwin_errno_message(darwin_err)) return msg;
    std::snprintf(g_strerror_buf, sizeof(g_strerror_buf), "%s error: %d", darwin_err == 0 ? "Undefined" : "Unknown",
                  darwin_err);
    return g_strerror_buf;
}

// Apple: EINVAL for an unknown value (the "Unknown error: N" text is still written), ERANGE when truncated.
extern "C" int darwin_strerror_r(int darwin_err, char* buf, size_t len) {
    if (!buf || len == 0) return kDarwinERANGE;
    const char* msg = darwin_errno_message(darwin_err);
    int n = msg ? std::snprintf(buf, len, "%s", msg)
                : std::snprintf(buf, len, "%s error: %d", darwin_err == 0 ? "Undefined" : "Unknown", darwin_err);
    if (n < 0 || static_cast<size_t>(n) >= len) return kDarwinERANGE;
    return (msg || darwin_err == 0) ? 0 : kDarwinEINVAL;
}

}  // namespace cyport::darwin
