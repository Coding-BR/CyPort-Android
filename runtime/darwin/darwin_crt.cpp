#include "darwin_crt.hpp"
#include "darwin_abi.hpp"
#include "thread_policy.hpp"

#include <arpa/inet.h>
#include <atomic>
#include <cmath>
#include <csetjmp>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fenv.h>
#include <fnmatch.h>
#include <ifaddrs.h>
#include <libgen.h>
#include <locale.h>
#include <net/if.h>
#include <netdb.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <strings.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
#include <utime.h>
#include <wchar.h>

#include "../core/logger.hpp"
#include "../loader/tls_manager.hpp"

namespace cyport::darwin {

// Declarations of wrappers defined in other runtime/darwin/*.cpp translation units
void init_darwin_sys_context(loader::DyldRuntime* dyld, const std::string& exe_path);

extern "C" {
int* darwin___error();
FILE* darwin_fopen(const char*, const char*);
int darwin_open_mode(const char*, int, int);
int darwin_fcntl_arg(int, int, intptr_t);
int darwin_open(const char*, int, ...);
int darwin_close(int);
ssize_t darwin_read(int, void*, size_t);
ssize_t darwin_write(int, const void*, size_t);
ssize_t darwin_pread(int, void*, size_t, off_t);
ssize_t darwin_pwrite(int, const void*, size_t, off_t);
off_t darwin_lseek(int, off_t, int);
int darwin_stat(const char*, DarwinStat*);
int darwin_lstat(const char*, DarwinStat*);
int darwin_fstat(int, DarwinStat*);
int darwin_access(const char*, int);
int darwin_mkdir(const char*, mode_t);
int darwin_unlink(const char*);
int darwin_rmdir(const char*);
int darwin_rename(const char*, const char*);
int darwin_chmod(const char*, mode_t);
int darwin_fsync(int);
int darwin_ftruncate(int, off_t);
int darwin_truncate(const char*, off_t);
char* darwin_realpath(const char*, char*);
int darwin_fcntl(int, int, ...);
void* darwin_opendir(const char*);
DarwinDirent* darwin_readdir(void*);
int darwin_readdir_r(void*, DarwinDirent*, DarwinDirent**);
int darwin_closedir(void*);
int darwin_statvfs(const char*, DarwinStatvfs*);
const char* darwin_strerror(int);
int darwin_strerror_r(int, char*, size_t);

void* darwin_mmap(void*, size_t, int, int, int, off_t);
int darwin_munmap(void*, size_t);
int darwin_mprotect(void*, size_t, int);
int darwin_madvise(void*, size_t, int);
void darwin_memset_pattern16(void*, const void*, size_t);
void darwin_bzero(void*, size_t);

int darwin_pthread_mutexattr_init(DarwinPthreadMutexAttr*);
int darwin_pthread_mutexattr_destroy(DarwinPthreadMutexAttr*);
int darwin_pthread_mutexattr_settype(DarwinPthreadMutexAttr*, int);
int darwin_pthread_mutexattr_setprotocol(DarwinPthreadMutexAttr*, int);
int darwin_pthread_mutex_init(DarwinPthreadMutex*, const DarwinPthreadMutexAttr*);
int darwin_pthread_mutex_destroy(DarwinPthreadMutex*);
int darwin_pthread_mutex_lock(DarwinPthreadMutex*);
int darwin_pthread_mutex_trylock(DarwinPthreadMutex*);
int darwin_pthread_mutex_unlock(DarwinPthreadMutex*);
int darwin_pthread_condattr_init(DarwinPthreadCondAttr*);
int darwin_pthread_condattr_destroy(DarwinPthreadCondAttr*);
int darwin_pthread_cond_init(DarwinPthreadCond*, const DarwinPthreadCondAttr*);
int darwin_pthread_cond_destroy(DarwinPthreadCond*);
int darwin_pthread_cond_wait(DarwinPthreadCond*, DarwinPthreadMutex*);
int darwin_pthread_cond_timedwait(DarwinPthreadCond*, DarwinPthreadMutex*, const DarwinTimespec*);
int darwin_pthread_cond_timedwait_relative_np(DarwinPthreadCond*, DarwinPthreadMutex*, const DarwinTimespec*);
int darwin_pthread_cond_signal(DarwinPthreadCond*);
int darwin_pthread_cond_broadcast(DarwinPthreadCond*);
int darwin_pthread_rwlock_init(DarwinPthreadRwlock*, const void*);
int darwin_pthread_rwlock_destroy(DarwinPthreadRwlock*);
int darwin_pthread_rwlock_rdlock(DarwinPthreadRwlock*);
int darwin_pthread_rwlock_wrlock(DarwinPthreadRwlock*);
int darwin_pthread_rwlock_unlock(DarwinPthreadRwlock*);
int darwin_pthread_once(DarwinPthreadOnce*, void (*)());
int darwin_pthread_attr_init(DarwinPthreadAttr*);
int darwin_pthread_attr_destroy(DarwinPthreadAttr*);
int darwin_pthread_attr_setstacksize(DarwinPthreadAttr*, size_t);
int darwin_pthread_attr_setdetachstate(DarwinPthreadAttr*, int);
int darwin_pthread_attr_setinheritsched(DarwinPthreadAttr*, int);
int darwin_pthread_attr_getinheritsched(const DarwinPthreadAttr*, int*);
int darwin_pthread_attr_setschedpolicy(DarwinPthreadAttr*, int);
int darwin_pthread_attr_setschedparam(DarwinPthreadAttr*, const sched_param*);
int darwin_pthread_attr_getschedparam(const DarwinPthreadAttr*, sched_param*);
int darwin_pthread_create(pthread_t*, const DarwinPthreadAttr*, void* (*)(void*), void*);
int darwin_pthread_setname_np(const char*);
int darwin_pthread_set_qos_class_self_np(int, int);
uint32_t darwin_pthread_mach_thread_np(pthread_t);

void darwin_os_unfair_lock_lock_with_flags(uint32_t*, uint32_t);
bool darwin_os_unfair_lock_trylock(uint32_t*);
void darwin_os_unfair_lock_unlock(uint32_t*);
int darwin_os_sync_wait_on_address(void*, uint64_t, size_t, uint32_t);
int darwin_os_sync_wake_by_address_any(void*, size_t, uint32_t);
int darwin_os_sync_wake_by_address_all(void*, size_t, uint32_t);
uint64_t darwin_mach_absolute_time();
int darwin_mach_timebase_info(DarwinMachTimebaseInfo*);
int darwin_clock_gettime(int, DarwinTimespec*);
int darwin_mach_semaphore_create(uint32_t, uint32_t*, int, int);
int darwin_mach_semaphore_destroy(uint32_t, uint32_t);
int darwin_mach_semaphore_signal(uint32_t);
int darwin_mach_semaphore_wait(uint32_t);
int darwin_thread_policy_set(uint32_t, uint32_t, void*, uint32_t);
void darwin_chkstk_darwin();

extern void* darwin_NSConcreteGlobalBlock[32];
extern void* darwin_NSConcreteStackBlock[32];
extern void* darwin_NSConcreteMallocBlock[32];
extern uint8_t darwin_dispatch_main_q[256];
void darwin_Block_object_assign(void*, const void*, int);
void darwin_Block_object_dispose(const void*, int);
void darwin_dispatch_once(void*, void*);
void darwin_dispatch_once_f(void*, void*, void (*)(void*));
void* darwin_dispatch_get_global_queue(long, unsigned long);
void* darwin_dispatch_queue_create(const char*, void*);
void darwin_dispatch_set_target_queue(void*, void*);
void darwin_dispatch_async(void*, void*);
void darwin_dispatch_release(void*);
void* darwin_dispatch_semaphore_create(long);
long darwin_dispatch_semaphore_signal(void*);
long darwin_dispatch_semaphore_wait(void*, uint64_t);
void* darwin_dispatch_data_create(const void*, size_t, void*, void*);

int darwin_sysctlbyname(const char*, void*, size_t*, const void*, size_t);
int darwin_sysctl(const int*, unsigned int, void*, size_t*, const void*, size_t);
long darwin_sysconf(int);
int darwin_NSGetExecutablePath(char*, uint32_t*);
bool darwin_availability_version_check(uint32_t, const void*);
void* darwin_dlopen(const char*, int);
void* darwin_dlsym(void*, const char*);
int darwin_dlclose(void*);
const char* darwin_dlerror();
int darwin_dladdr(const void*, void*);
int darwin_kqueue();
int darwin_kevent(int, const void*, int, void*, int, const DarwinTimespec*);
int darwin_kevent64(int, const void*, int, void*, int, unsigned int, const DarwinTimespec*);
int darwin_getpwuid_r(uid_t, struct passwd*, char*, size_t, struct passwd**);
const char* darwin_getlogin();

int darwin_sigprocmask(int, const uint32_t*, uint32_t*);
int darwin_pthread_sigmask(int, const uint32_t*, uint32_t*);
int darwin_sigaction(int, const void*, void*);
void* darwin_signal(int, void*);
int darwin_setjmp(void*);
void darwin_longjmp(void*, int);
int darwin_sigsetjmp(void*, int);
void darwin_siglongjmp(void*, int);
}  // extern "C"

namespace {

constexpr const char* kTag = "CYP_CRT";

// macOS serves malloc() requests above its "large" threshold (127 KiB) from freshly mapped, zero-filled VM, and the
// game leans on that. Its error-info registry is one malloc(0x280008) block (65536 entries of 40 bytes plus a counter
// at +0x280000) that it never clears: the dump function reads the counter and the lookup at 0x1000034ac walks every
// committed slot, skipping blank ones. bionic hands such a block back from its cache with the previous owner's
// contents, so a slot the game left unwritten held text and the first lookup (end of the built-in benchmark, 0.1.106)
// called strcmp on it. calloc costs nothing for a fresh mapping and one memset for a recycled block.
constexpr size_t kDarwinLargeMallocBytes = 127u * 1024u;
std::atomic<uint64_t> g_large_malloc_count{0};
std::atomic<uint64_t> g_large_malloc_bytes{0};

void* darwin_malloc(size_t size) {
    if (size < kDarwinLargeMallocBytes) return std::malloc(size);
    g_large_malloc_count.fetch_add(1, std::memory_order_relaxed);
    g_large_malloc_bytes.fetch_add(size, std::memory_order_relaxed);
    return std::calloc(1, size);
}

// Darwin RuneLocale (__runetype[256] at offset 60 / 0x3c on LP64, no padding after invalid_rune)
struct DarwinRuneLocale {
    char magic[8];
    char encoding[32];
    void* sgetrune;
    void* sputrune;
    int32_t invalid_rune;
    uint32_t runetype[256];
    int32_t maplower[256];
    int32_t mapupper[256];
    uint8_t extra[2112];
};
static_assert(offsetof(DarwinRuneLocale, runetype) == 0x3c, "Darwin __DefaultRuneLocale.__runetype offset mismatch");

DarwinRuneLocale init_rune_locale() {
    DarwinRuneLocale r{};
    std::memcpy(r.magic, "RuneMagA", 8);
    std::memcpy(r.encoding, "UTF-8", 5);
    r.invalid_rune = 0xFFFD;
    for (int c = 0; c < 256; ++c) {
        r.maplower[c] = (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c;
        r.mapupper[c] = (c >= 'a' && c <= 'z') ? (c - 'a' + 'A') : c;
        uint32_t f = 0x40000000u;  // _CTYPE_SW1 (matches Darwin UTF-8 default locale)
        if (c < 0x80) {
            if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z')) f |= 0x0100u;  // ALPHA
            if (c < 0x20 || c == 0x7F) f |= 0x0200u;                             // CNTRL
            if (c >= '0' && c <= '9') f |= 0x0400u;                              // DIGIT
            if (c >= 0x21 && c <= 0x7E) f |= 0x0800u;                            // GRAPH
            if (c >= 'a' && c <= 'z') f |= 0x1000u;                              // LOWER
            if ((c >= 0x21 && c <= 0x2F) || (c >= 0x3A && c <= 0x40) ||
                (c >= 0x5B && c <= 0x60) || (c >= 0x7B && c <= 0x7E)) f |= 0x2000u;  // PUNCT
            if (c == ' ' || (c >= 0x09 && c <= 0x0D)) f |= 0x4000u;              // SPACE
            if (c >= 'A' && c <= 'Z') f |= 0x8000u;                              // UPPER
            if ((c >= '0' && c <= '9') || (c >= 'A' && c <= 'F') || (c >= 'a' && c <= 'f')) f |= 0x10000u;  // XDIGIT
            if (c == ' ' || c == '\t') f |= 0x20000u;                            // BLANK
            if (c >= 0x20 && c <= 0x7E) f |= 0x40000u;                           // PRINT
        }
        r.runetype[c] = f;
    }
    return r;
}

DarwinRuneLocale g_default_rune_locale = init_rune_locale();

#if defined(__aarch64__)
struct Aarch64VaList {
    void* stack;
    void* gr_top;
    void* vr_top;
    int gr_offs;
    int vr_offs;
};

static va_list make_stack_va(void* darwin_sp) {
    Aarch64VaList v{darwin_sp, nullptr, nullptr, 0, 0};
    va_list ap;
    std::memcpy(&ap, &v, sizeof(ap));
    return ap;
}

extern "C" {
int cyp_vprintf_stk(const char* fmt, void* stk) {
    va_list ap = make_stack_va(stk);
    char buf[1024];
    int r = std::vsnprintf(buf, sizeof(buf), fmt ? fmt : "", ap);
    CYP_LOGI("CYP_STDIO", "printf: %s", buf);
    std::fputs(buf, stdout);
    return r;
}
int cyp_vfprintf_stk(FILE* fp, const char* fmt, void* stk) {
    va_list ap = make_stack_va(stk);
    if (fp == stdout || fp == stderr) {
        char buf[1024];
        int r = std::vsnprintf(buf, sizeof(buf), fmt ? fmt : "", ap);
        CYP_LOGI("CYP_STDIO", "fprintf(%s): %s", fp == stderr ? "stderr" : "stdout", buf);
        std::fputs(buf, fp);
        return r;
    }
    return std::vfprintf(fp, fmt, ap);
}
int cyp_vsprintf_stk(char* dst, const char* fmt, void* stk) {
    va_list ap = make_stack_va(stk);
    return std::vsprintf(dst, fmt, ap);
}
int cyp_vsnprintf_stk(char* dst, size_t n, const char* fmt, void* stk) {
    va_list ap = make_stack_va(stk);
    return std::vsnprintf(dst, n, fmt, ap);
}
int cyp_vsscanf_stk(const char* s, const char* fmt, void* stk) {
    va_list ap = make_stack_va(stk);
    return std::vsscanf(s, fmt, ap);
}
int cyp_vswprintf_stk(wchar_t* dst, size_t n, const wchar_t* fmt, void* stk) {
    va_list ap = make_stack_va(stk);
    return std::vswprintf(dst, n, fmt, ap);
}
int cyp_vsprintf_chk_stk(char* dst, int /*flag*/, size_t dstlen, const char* fmt, void* stk) {
    va_list ap = make_stack_va(stk);
    return (dstlen == static_cast<size_t>(-1)) ? std::vsprintf(dst, fmt, ap)
                                               : std::vsnprintf(dst, dstlen, fmt, ap);
}
int cyp_vsnprintf_chk_stk(char* dst, size_t n, int /*flag*/, size_t /*dstlen*/, const char* fmt, void* stk) {
    va_list ap = make_stack_va(stk);
    return std::vsnprintf(dst, n, fmt, ap);
}
void cyp_vsyslog_stk(int /*pri*/, const char* fmt, void* stk) {
    char buf[1024];
    va_list ap = make_stack_va(stk);
    std::vsnprintf(buf, sizeof(buf), fmt ? fmt : "", ap);
    CYP_LOGI("CYP_SYSLOG", "%s", buf);
}

int cyp_darwin_printf(const char*, ...);
int cyp_darwin_fprintf(FILE*, const char*, ...);
int cyp_darwin_sprintf(char*, const char*, ...);
int cyp_darwin_snprintf(char*, size_t, const char*, ...);
int cyp_darwin_sscanf(const char*, const char*, ...);
void cyp_darwin_syslog(int, const char*, ...);
int cyp_darwin_sprintf_chk(char*, int, size_t, const char*, ...);
int cyp_darwin_snprintf_chk(char*, size_t, int, size_t, const char*, ...);
int cyp_darwin_open(const char*, int, ...);
int cyp_darwin_fcntl(int, int, ...);
}

__asm__(
    ".text\n"
    ".align 2\n"
    ".global cyp_darwin_printf\n"
    "cyp_darwin_printf:\n"
    "  mov x1, sp\n"
    "  b cyp_vprintf_stk\n"
    ".global cyp_darwin_fprintf\n"
    "cyp_darwin_fprintf:\n"
    "  mov x2, sp\n"
    "  b cyp_vfprintf_stk\n"
    ".global cyp_darwin_sprintf\n"
    "cyp_darwin_sprintf:\n"
    "  mov x2, sp\n"
    "  b cyp_vsprintf_stk\n"
    ".global cyp_darwin_snprintf\n"
    "cyp_darwin_snprintf:\n"
    "  mov x3, sp\n"
    "  b cyp_vsnprintf_stk\n"
    ".global cyp_darwin_sscanf\n"
    "cyp_darwin_sscanf:\n"
    "  mov x2, sp\n"
    "  b cyp_vsscanf_stk\n"
    ".global cyp_darwin_syslog\n"
    "cyp_darwin_syslog:\n"
    "  mov x2, sp\n"
    "  b cyp_vsyslog_stk\n"
    ".global cyp_darwin_sprintf_chk\n"
    "cyp_darwin_sprintf_chk:\n"
    "  mov x4, sp\n"
    "  b cyp_vsprintf_chk_stk\n"
    ".global cyp_darwin_snprintf_chk\n"
    "cyp_darwin_snprintf_chk:\n"
    "  mov x5, sp\n"
    "  b cyp_vsnprintf_chk_stk\n"
    ".global cyp_darwin_open\n"
    "cyp_darwin_open:\n"
    "  ldr w2, [sp]\n"
    "  b darwin_open_mode\n"
    ".global cyp_darwin_fcntl\n"
    "cyp_darwin_fcntl:\n"
    "  ldr x2, [sp]\n"
    "  b darwin_fcntl_arg\n"
);
#endif

void darwin_openlog(const char* /*ident*/, int /*logopt*/, int /*facility*/) {}
void darwin_closelog() {}
void darwin_vsyslog(int pri, const char* fmt, void* stk) {
#if defined(__aarch64__)
    cyp_vsyslog_stk(pri, fmt, stk);
#else
    (void)pri; (void)fmt; (void)stk;
#endif
}

struct SincosDouble {
    double s;
    double c;
};
struct SincosFloat {
    float s;
    float c;
};

SincosDouble darwin_sincos_stret(double x) {
    return {std::sin(x), std::cos(x)};
}

SincosFloat darwin_sincosf_stret(float x) {
    return {std::sinf(x), std::cosf(x)};
}

double darwin_exp10(double x) { return std::pow(10.0, x); }
float darwin_exp10f(float x) { return std::powf(10.0f, x); }

int darwin_maskrune(int c, unsigned long f) {
    if (c < 0 || c >= 256) return 0;
    return (g_default_rune_locale.runetype[c] & f) != 0;
}

int darwin_tolower(int c) { return (c >= 'A' && c <= 'Z') ? (c - 'A' + 'a') : c; }
int darwin_toupper(int c) { return (c >= 'a' && c <= 'z') ? (c - 'a' + 'A') : c; }

void* darwin_memcpy_chk(void* dst, const void* src, size_t n, size_t /*dstlen*/) {
    return std::memcpy(dst, src, n);
}
void* darwin_memmove_chk(void* dst, const void* src, size_t n, size_t /*dstlen*/) {
    return std::memmove(dst, src, n);
}
void* darwin_memset_chk(void* dst, int c, size_t n, size_t /*dstlen*/) {
    return std::memset(dst, c, n);
}
char* darwin_strcpy_chk(char* dst, const char* src, size_t /*dstlen*/) {
    return std::strcpy(dst, src);
}
char* darwin_strncpy_chk(char* dst, const char* src, size_t n, size_t /*dstlen*/) {
    return std::strncpy(dst, src, n);
}
char* darwin_strcat_chk(char* dst, const char* src, size_t /*dstlen*/) {
    return std::strcat(dst, src);
}
int darwin_sprintf_chk(char* str, int /*flag*/, size_t /*strlen*/, const char* fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = std::vsprintf(str, fmt, ap);
    va_end(ap);
    return r;
}

void darwin_assert_rtn(const char* func, const char* file, int line, const char* msg) {
    CYP_LOGE(kTag, "Darwin assertion failed: %s (%s:%d in %s)",
             msg ? msg : "", file ? file : "?", line, func ? func : "?");
    std::abort();
}

// --- errno of the libc calls bound straight to bionic -------------------------------------------------------------
// Those calls set bionic's errno, but the game reads errno through ___error(), which is the separate Darwin errno
// (darwin_errno_fs.cpp). Until phase 1 a failing socket(), strtol(), fseek(), ... left the game reading a stale
// value. ErrnoSync<fn, mode>::call clears bionic's errno, calls fn and, when the call failed by `mode` and set
// errno, stores the translated value as the Darwin errno. Success leaves the Darwin errno alone, as Apple's libc does.
enum class Fails {
    kMinusOne,  // -1 / EOF (int, long, ssize_t, off_t, time_t)
    kNull,      // nullptr
    kNonZero,   // setvbuf
    kErrnoSet,  // errno is the only report (strto*: ERANGE / EINVAL)
};

template <Fails M, typename R>
bool call_failed(R r) {
    if constexpr (M == Fails::kMinusOne) {
        return r == static_cast<R>(-1);
    } else if constexpr (M == Fails::kNull) {
        return r == nullptr;
    } else if constexpr (M == Fails::kNonZero) {
        return r != 0;
    } else {
        (void)r;
        return true;
    }
}

template <auto Fn, Fails M>
struct ErrnoSync;

template <typename R, typename... A, R (*Fn)(A...), Fails M>
struct ErrnoSync<Fn, M> {
    static R call(A... args) {
        errno = 0;
        R r = Fn(args...);
        if (errno != 0 && call_failed<M>(r)) sync_darwin_errno_from_host();
        return r;
    }
};

template <typename R, typename... A, R (*Fn)(A...) noexcept, Fails M>
struct ErrnoSync<Fn, M> {
    static R call(A... args) {
        errno = 0;
        R r = Fn(args...);
        if (errno != 0 && call_failed<M>(r)) sync_darwin_errno_from_host();
        return r;
    }
};

template <auto Fn, Fails M>
constexpr auto errno_synced = &ErrnoSync<Fn, M>::call;

// fread / fwrite report an error by a short count (errno set) and the end of file by a short count without errno.
size_t darwin_fread(void* ptr, size_t size, size_t n, FILE* f) {
    errno = 0;
    size_t r = std::fread(ptr, size, n, f);
    if (r < n && errno != 0) sync_darwin_errno_from_host();
    return r;
}

size_t darwin_fwrite(const void* ptr, size_t size, size_t n, FILE* f) {
    errno = 0;
    size_t r = std::fwrite(ptr, size, n, f);
    if (r < n && errno != 0) sync_darwin_errno_from_host();
    return r;
}

// perror prints the errno the game sees (Darwin's), not bionic's.
void darwin_perror(const char* s) {
    const char* msg = darwin_strerror(*darwin_errno_ptr());
    if (s && *s) {
        std::fprintf(stderr, "%s: %s\n", s, msg);
    } else {
        std::fprintf(stderr, "%s\n", msg);
    }
}

// pthread calls that return an error number: the number is translated (Linux EAGAIN 11 is Darwin EDEADLK).
int darwin_pthread_join(pthread_t th, void** ret) {
    CYP_LOGI("CYP_CRT", "pthread_join(th=%p)", reinterpret_cast<void*>(th));
    return linux_errno_to_darwin(pthread_join(th, ret));
}

int darwin_pthread_detach(pthread_t th) {
    return linux_errno_to_darwin(pthread_detach(th));
}

// Darwin's pthread_key_t is an unsigned long (8 bytes), bionic's an int: all 8 bytes of the game's key are written.
int darwin_pthread_key_create(unsigned long* key, void (*destructor)(void*)) {
    pthread_key_t k{};
    int r = pthread_key_create(&k, destructor);
    if (r == 0 && key) *key = static_cast<unsigned long>(static_cast<uint32_t>(k));
    return linux_errno_to_darwin(r);
}

int darwin_pthread_key_delete(unsigned long key) {
    return linux_errno_to_darwin(pthread_key_delete(static_cast<pthread_key_t>(key)));
}

int darwin_pthread_setspecific(unsigned long key, const void* value) {
    return linux_errno_to_darwin(pthread_setspecific(static_cast<pthread_key_t>(key), value));
}

// --- thread scheduling requests (accepted, not applied yet; logged) ------------------------------------------------
constexpr uint32_t kSchedLogLimit = 16;
std::atomic<uint32_t> g_setschedparam_logs{0}, g_cancel_logs{0}, g_prio_range_logs{0};

// Name of `th` for the log. Only the calling thread is looked up: bionic aborts on a pthread_t of a thread that is
// gone, and a log line must not be able to kill the game.
void describe_thread(pthread_t th, char* buf, size_t n) {
    if (pthread_equal(th, pthread_self())) {
        char name[32] = "?";
        pthread_getname_np(th, name, sizeof(name));
        std::snprintf(buf, n, "'%s' (self)", name);
    } else {
        std::snprintf(buf, n, "other thread %p", reinterpret_cast<void*>(th));
    }
}

const char* darwin_policy_name(int policy) {
    switch (policy) {  // Darwin: SCHED_OTHER 1, SCHED_RR 2, SCHED_FIFO 4
        case 1: return "SCHED_OTHER";
        case 2: return "SCHED_RR";
        case 4: return "SCHED_FIFO";
        default: return "unknown";
    }
}

int darwin_pthread_setschedparam(pthread_t th, int policy, const sched_param* param) {
    if (g_setschedparam_logs.fetch_add(1, std::memory_order_relaxed) < kSchedLogLimit) {
        char who[64];
        describe_thread(th, who, sizeof(who));
        CYP_LOGI(kTag, "pthread_setschedparam(%s, policy=%d %s, priority=%d) caller=%p: not applied (first %u logged)",
                 who, policy, darwin_policy_name(policy), param ? param->sched_priority : -1,
                 __builtin_return_address(0), kSchedLogLimit);
    }
    return 0;
}

// Deferred cancellation is not implemented: the request is logged and reported as accepted (behaviour so far).
int darwin_pthread_cancel(pthread_t th) {
    if (g_cancel_logs.fetch_add(1, std::memory_order_relaxed) < kSchedLogLimit) {
        char who[64];
        describe_thread(th, who, sizeof(who));
        CYP_LOGW(kTag, "pthread_cancel(%s) caller=%p: cancellation is not implemented, the thread runs on (first %u "
                 "logged)", who, __builtin_return_address(0), kSchedLogLimit);
    }
    return 0;
}

// Darwin's libpthread returns default_priority -16 / +16 (15 / 47) for every policy. The Darwin policy numbers
// (OTHER 1, RR 2, FIFO 4) mean other policies to bionic (1 = SCHED_FIFO -> 1..99), so they are not passed on.
int darwin_sched_get_priority_min(int policy) {
    if (g_prio_range_logs.fetch_add(1, std::memory_order_relaxed) < 4) {
        CYP_LOGI(kTag, "sched_get_priority_min(%d %s) -> 15 caller=%p", policy, darwin_policy_name(policy),
                 __builtin_return_address(0));
    }
    return 15;
}

int darwin_sched_get_priority_max(int policy) {
    if (g_prio_range_logs.fetch_add(1, std::memory_order_relaxed) < 4) {
        CYP_LOGI(kTag, "sched_get_priority_max(%d %s) -> 47 caller=%p", policy, darwin_policy_name(policy),
                 __builtin_return_address(0));
    }
    return 47;
}

uintptr_t g_stack_chk_guard = 0x595A4D3244323037ULL;
uint32_t g_mach_task_self = 0x103u;
FILE* g_stdinp = nullptr;
FILE* g_stdoutp = nullptr;
FILE* g_stderrp = nullptr;
fenv_t g_fe_dfl_env{};

}  // namespace

// For the periodic "Process memory" log line: how many malloc() calls took the zero-filled path and their total size.
extern "C" void darwin_large_malloc_stats(uint64_t* count, uint64_t* bytes) {
    if (count) *count = g_large_malloc_count.load(std::memory_order_relaxed);
    if (bytes) *bytes = g_large_malloc_bytes.load(std::memory_order_relaxed);
}

void register_darwin_symbols(
    loader::SymbolResolver& resolver,
    loader::DyldRuntime* dyld,
    const std::string& executable_path) {
    init_darwin_sys_context(dyld, executable_path);
    g_stdinp = stdin;
    g_stdoutp = stdout;
    g_stderrp = stderr;
    fegetenv(&g_fe_dfl_env);

    auto reg = [&](const char* name, auto ptr) {
        resolver.register_host_library_symbol("libSystem.B.dylib", name, reinterpret_cast<void*>(ptr));
    };

    // Runtime / TLS / ABI / Blocks
    reg("dyld_stub_binder", +[]() {
        CYP_LOGE(kTag, "Unexpected call to dyld_stub_binder (lazy bind should be eager)");
        std::abort();
    });
    reg("__tlv_bootstrap", &loader::cyport_tlv_bootstrap);
    reg("__tlv_atexit", &loader::cyport_tlv_atexit);
    reg("___chkstk_darwin", &darwin_chkstk_darwin);
    reg("___error", &darwin___error);
    reg("___stack_chk_guard", &g_stack_chk_guard);
    reg("___stack_chk_fail", +[]() { std::abort(); });
    reg("___assert_rtn", &darwin_assert_rtn);
    reg("__availability_version_check", &darwin_availability_version_check);
    reg("__NSGetExecutablePath", &darwin_NSGetExecutablePath);
    reg("___stdinp", &g_stdinp);
    reg("___stdoutp", &g_stdoutp);
    reg("___stderrp", &g_stderrp);
    reg("__DefaultRuneLocale", &g_default_rune_locale);
    reg("__FE_DFL_ENV", &g_fe_dfl_env);
    reg("_mach_task_self_", &g_mach_task_self);
    reg("__NSConcreteGlobalBlock", darwin_NSConcreteGlobalBlock);
    reg("__NSConcreteStackBlock", darwin_NSConcreteStackBlock);
    reg("__NSConcreteMallocBlock", darwin_NSConcreteMallocBlock);
    reg("__Block_object_assign", &darwin_Block_object_assign);
    reg("__Block_object_dispose", &darwin_Block_object_dispose);
    reg("__dispatch_main_q", darwin_dispatch_main_q);

    // Memory
    reg("_mmap", &darwin_mmap);
    reg("_munmap", &darwin_munmap);
    reg("_mprotect", &darwin_mprotect);
    reg("_madvise", &darwin_madvise);
    reg("_malloc", &darwin_malloc);
    reg("_calloc", &std::calloc);
    reg("_realloc", &std::realloc);
    reg("_free", &std::free);
    reg("_posix_memalign", &posix_memalign);
    reg("_memset_pattern16", &darwin_memset_pattern16);
    reg("_bzero", &darwin_bzero);
    reg("_memchr", static_cast<void* (*)(void*, int, size_t)>(&std::memchr));
    reg("_memcmp", &std::memcmp);
    reg("_memcpy", &std::memcpy);
    reg("_memmove", &std::memmove);
    reg("_memset", &std::memset);
    reg("___memcpy_chk", &darwin_memcpy_chk);
    reg("___memmove_chk", &darwin_memmove_chk);
    reg("___memset_chk", &darwin_memset_chk);

    // Filesystem / POSIX IO
#if defined(__aarch64__)
    reg("_open", &cyp_darwin_open);
#else
    reg("_open", &darwin_open);
#endif
    reg("_close", &darwin_close);
    reg("_read", &darwin_read);
    reg("_write", &darwin_write);
    reg("_pread", &darwin_pread);
    reg("_pwrite", &darwin_pwrite);
    reg("_lseek", &darwin_lseek);
    reg("_stat", &darwin_stat);
    reg("_lstat", &darwin_lstat);
    reg("_fstat", &darwin_fstat);
    reg("_access", &darwin_access);
    reg("_mkdir", &darwin_mkdir);
    reg("_unlink", &darwin_unlink);
    reg("_rmdir", &darwin_rmdir);
    reg("_rename", &darwin_rename);
    reg("_chmod", &darwin_chmod);
    reg("_fsync", &darwin_fsync);
    reg("_ftruncate", &darwin_ftruncate);
    reg("_truncate", &darwin_truncate);
    reg("_realpath$DARWIN_EXTSN", &darwin_realpath);
#if defined(__aarch64__)
    reg("_fcntl", &cyp_darwin_fcntl);
#else
    reg("_fcntl", &darwin_fcntl);
#endif
    reg("_opendir", &darwin_opendir);
    reg("_readdir", &darwin_readdir);
    reg("_readdir_r", &darwin_readdir_r);
    reg("_closedir", &darwin_closedir);
    reg("_statvfs", &darwin_statvfs);
    reg("_strerror", &darwin_strerror);
    reg("_strerror_r", &darwin_strerror_r);
    reg("_getcwd", errno_synced<&getcwd, Fails::kNull>);
    reg("_chdir", errno_synced<&chdir, Fails::kMinusOne>);
    reg("_getenv", +[](const char* name) -> char* {
        char* v = std::getenv(name);
        if (name) {
            CYP_LOGI("CYP_CRT", "getenv('%s') -> '%s'", name, v ? v : "<null>");
        }
        return v;
    });
    reg("_readlink", errno_synced<&readlink, Fails::kMinusOne>);
    reg("_symlink", errno_synced<&symlink, Fails::kMinusOne>);
    reg("_link", errno_synced<&link, Fails::kMinusOne>);
    reg("_dirname", &dirname);
    reg("_basename", &basename);
    reg("_pathconf", errno_synced<&pathconf, Fails::kMinusOne>);
    reg("_pipe", errno_synced<&pipe, Fails::kMinusOne>);
    reg("_dup2", errno_synced<&dup2, Fails::kMinusOne>);

    // Stdio
    reg("_fopen", &darwin_fopen);
    reg("_freopen", errno_synced<&std::freopen, Fails::kNull>);
    reg("_fdopen", errno_synced<&fdopen, Fails::kNull>);
    reg("_fclose", errno_synced<&std::fclose, Fails::kMinusOne>);
    reg("_fread", &darwin_fread);
    reg("_fwrite", &darwin_fwrite);
    reg("_fseek", errno_synced<&std::fseek, Fails::kMinusOne>);
    reg("_fseeko", errno_synced<&fseeko, Fails::kMinusOne>);
    reg("_ftell", errno_synced<&std::ftell, Fails::kMinusOne>);
    reg("_ftello", errno_synced<&ftello, Fails::kMinusOne>);
    reg("_fflush", errno_synced<&std::fflush, Fails::kMinusOne>);
    reg("_feof", &std::feof);
    reg("_ferror", &std::ferror);
    reg("_clearerr", &std::clearerr);
    reg("_rewind", &std::rewind);
    reg("_fgetc", errno_synced<&std::fgetc, Fails::kMinusOne>);
    reg("_getc", errno_synced<&std::getc, Fails::kMinusOne>);
    reg("_ungetc", errno_synced<&std::ungetc, Fails::kMinusOne>);
    reg("_fgets", errno_synced<&std::fgets, Fails::kNull>);
    reg("_fputc", errno_synced<&std::fputc, Fails::kMinusOne>);
    reg("_fputs", errno_synced<&std::fputs, Fails::kMinusOne>);
    reg("_fputws", errno_synced<&std::fputws, Fails::kMinusOne>);
    reg("_puts", errno_synced<&std::puts, Fails::kMinusOne>);
#if defined(__aarch64__)
    reg("_printf", &cyp_darwin_printf);
    reg("_vprintf", &cyp_vprintf_stk);
    reg("_fprintf", &cyp_darwin_fprintf);
    reg("_vfprintf", &cyp_vfprintf_stk);
    reg("_sprintf", &cyp_darwin_sprintf);
    reg("_vsprintf", &cyp_vsprintf_stk);
    reg("_snprintf", &cyp_darwin_snprintf);
    reg("_vsnprintf", &cyp_vsnprintf_stk);
    reg("_sscanf", &cyp_darwin_sscanf);
    reg("_vsscanf", &cyp_vsscanf_stk);
    reg("_vswprintf", &cyp_vswprintf_stk);
    reg("_fileno", errno_synced<&fileno, Fails::kMinusOne>);
    reg("_perror", &darwin_perror);
    reg("_remove", errno_synced<static_cast<int (*)(const char*)>(&std::remove), Fails::kMinusOne>);
    reg("_setbuf", &std::setbuf);
    reg("_setvbuf", errno_synced<&std::setvbuf, Fails::kNonZero>);
    reg("___sprintf_chk", &cyp_darwin_sprintf_chk);
    reg("___vsprintf_chk", &cyp_vsprintf_chk_stk);
    reg("___snprintf_chk", &cyp_darwin_snprintf_chk);
    reg("___vsnprintf_chk", &cyp_vsnprintf_chk_stk);
#else
    reg("_printf", &std::printf);
    reg("_fprintf", &std::fprintf);
    reg("_vfprintf", &std::vfprintf);
    reg("_sprintf", &std::sprintf);
    reg("_snprintf", &std::snprintf);
    reg("_vsnprintf", &std::vsnprintf);
    reg("_sscanf", &std::sscanf);
    reg("_vsscanf", &std::vsscanf);
    reg("_vswprintf", &std::vswprintf);
    reg("_fileno", errno_synced<&fileno, Fails::kMinusOne>);
    reg("_perror", &darwin_perror);
    reg("_remove", errno_synced<static_cast<int (*)(const char*)>(&std::remove), Fails::kMinusOne>);
    reg("_setbuf", &std::setbuf);
    reg("_setvbuf", errno_synced<&std::setvbuf, Fails::kNonZero>);
    reg("___sprintf_chk", &darwin_sprintf_chk);
#endif

    // Strings / Ctype / Locale / Process
    reg("___maskrune", &darwin_maskrune);
    reg("___tolower", &darwin_tolower);
    reg("___toupper", &darwin_toupper);
    reg("___strcpy_chk", &darwin_strcpy_chk);
    reg("___strncpy_chk", &darwin_strncpy_chk);
    reg("___strcat_chk", &darwin_strcat_chk);
    reg("_strcasecmp", &strcasecmp);
    reg("_strncasecmp", &strncasecmp);
    reg("_strcat", &std::strcat);
    reg("_strncat", &std::strncat);
    reg("_strchr", static_cast<char* (*)(char*, int)>(&std::strchr));
    reg("_strrchr", static_cast<char* (*)(char*, int)>(&std::strrchr));
    reg("_strcmp", &std::strcmp);
    reg("_strncmp", &std::strncmp);
    reg("_strcpy", &std::strcpy);
    reg("_strncpy", &std::strncpy);
    reg("_strdup", errno_synced<&strdup, Fails::kNull>);
    reg("_strlen", &std::strlen);
    reg("_strnlen", &strnlen);
    reg("_strcspn", &std::strcspn);
    reg("_strspn", &std::strspn);
    reg("_strpbrk", static_cast<char* (*)(char*, const char*)>(&std::strpbrk));
    reg("_strstr", static_cast<char* (*)(char*, const char*)>(&std::strstr));
    reg("_strtok", &std::strtok);
    reg("_strtok_r", &strtok_r);
    reg("_strtod", errno_synced<&std::strtod, Fails::kErrnoSet>);
    reg("_strtod_l", errno_synced<&strtod_l, Fails::kErrnoSet>);
    reg("_strtof", errno_synced<&std::strtof, Fails::kErrnoSet>);
    reg("_strtol", errno_synced<&std::strtol, Fails::kErrnoSet>);
    reg("_strtoll", errno_synced<&std::strtoll, Fails::kErrnoSet>);
    reg("_strtoul", errno_synced<&std::strtoul, Fails::kErrnoSet>);
    reg("_strtoull", errno_synced<&std::strtoull, Fails::kErrnoSet>);
    reg("_atof", &std::atof);
    reg("_atoi", &std::atoi);
    reg("_atol", &std::atol);
    reg("_qsort", &std::qsort);
    reg("_rand", &std::rand);
    reg("_arc4random", &arc4random);
    reg("_wcslen", &std::wcslen);
    reg("_wcstombs", &std::wcstombs);
    reg("_wmemset", &std::wmemset);
    reg("_fnmatch", &fnmatch);
    reg("_setlocale", errno_synced<&setlocale, Fails::kNull>);
    reg("_newlocale", errno_synced<&newlocale, Fails::kNull>);
    reg("_freelocale", &freelocale);
    reg("_localeconv", &localeconv);
    reg("_abort", &std::abort);
    reg("_exit", +[](int code) {
        CYP_LOGW("CYP_CRT", "Guest called exit(%d) from %p", code, __builtin_return_address(0));
        // The logger writes from its own thread; without this the line (and the ones before it) can be lost when the
        // process ends, and a run that the game ended itself looks like a silent kill.
        cyport::flush_log();
        std::exit(code);
    });
    reg("_atexit", &std::atexit);
    reg("_popen", +[](const char* cmd, const char*) -> FILE* {
        if (cmd && (std::strstr(cmd, "SPDisplaysDataType") || std::strstr(cmd, "system_profiler"))) {
            static const char kResp[] = "      Chipset Model: Apple M2 Max\n";
            return ::fmemopen(const_cast<char*>(kResp), sizeof(kResp) - 1, "r");
        }
        return ::fmemopen(const_cast<char*>(""), 0, "r");
    });
    reg("_pclose", +[](FILE* f) -> int { return f ? ::fclose(f) : -1; });
    reg("_utime", +[](const char*, const void*) -> int { return 0; });
    reg("_syscall", +[](long n) -> long {
        CYP_LOGW(kTag, "Unimplemented Darwin syscall(%ld)", n);
        return -1;
    });
    reg("_getpid", &getpid);
    reg("_getuid", &getuid);
    reg("_geteuid", &geteuid);
    reg("_getgid", &getgid);
    reg("_getegid", &getegid);
    reg("_getpwuid_r", &darwin_getpwuid_r);
    reg("_getlogin", &darwin_getlogin);
    reg("_sleep", &sleep);
    reg("_usleep", errno_synced<&usleep, Fails::kMinusOne>);
    reg("_nanosleep", errno_synced<&nanosleep, Fails::kMinusOne>);
    reg("_time", errno_synced<&std::time, Fails::kMinusOne>);
    reg("_gettimeofday", errno_synced<&gettimeofday, Fails::kMinusOne>);
    reg("_gmtime", errno_synced<&std::gmtime, Fails::kNull>);
    reg("_gmtime_r", errno_synced<&gmtime_r, Fails::kNull>);
    reg("_localtime", errno_synced<&std::localtime, Fails::kNull>);
    reg("_localtime_r", errno_synced<&localtime_r, Fails::kNull>);
    reg("_mktime", errno_synced<&std::mktime, Fails::kMinusOne>);
    reg("_timegm", errno_synced<&timegm, Fails::kMinusOne>);
    reg("_strftime", &std::strftime);
    reg("_tzset", &tzset);
    reg("_tzname", tzname);
    reg("_timezone", &timezone);

    // Math
    reg("___sincos_stret", &darwin_sincos_stret);
    reg("___sincosf_stret", &darwin_sincosf_stret);
    reg("___exp10", &darwin_exp10);
    reg("___exp10f", &darwin_exp10f);
    reg("_acos", static_cast<double (*)(double)>(&std::acos));
    reg("_acosf", &std::acosf);
    reg("_asin", static_cast<double (*)(double)>(&std::asin));
    reg("_asinf", &std::asinf);
    reg("_atan", static_cast<double (*)(double)>(&std::atan));
    reg("_atanf", &std::atanf);
    reg("_atan2", static_cast<double (*)(double, double)>(&std::atan2));
    reg("_atan2f", &std::atan2f);
    reg("_cos", static_cast<double (*)(double)>(&std::cos));
    reg("_cosf", &std::cosf);
    reg("_sin", static_cast<double (*)(double)>(&std::sin));
    reg("_sinf", &std::sinf);
    reg("_tan", static_cast<double (*)(double)>(&std::tan));
    reg("_tanf", &std::tanf);
    reg("_exp", static_cast<double (*)(double)>(&std::exp));
    reg("_expf", &std::expf);
    reg("_exp2", static_cast<double (*)(double)>(&std::exp2));
    reg("_exp2f", &std::exp2f);
    reg("_log", static_cast<double (*)(double)>(&std::log));
    reg("_logf", &std::logf);
    reg("_log2", static_cast<double (*)(double)>(&std::log2));
    reg("_log2f", &std::log2f);
    reg("_log10", static_cast<double (*)(double)>(&std::log10));
    reg("_log10f", &std::log10f);
    reg("_pow", static_cast<double (*)(double, double)>(&std::pow));
    reg("_powf", &std::powf);
    reg("_cbrtf", &std::cbrtf);
    reg("_fmod", static_cast<double (*)(double, double)>(&std::fmod));
    reg("_fmodf", &std::fmodf);
    reg("_modf", static_cast<double (*)(double, double*)>(&std::modf));
    reg("_modff", &std::modff);
    reg("_frexp", static_cast<double (*)(double, int*)>(&std::frexp));
    reg("_ldexp", static_cast<double (*)(double, int)>(&std::ldexp));
    reg("_ldexpf", &std::ldexpf);
    reg("_remainderf", &std::remainderf);
    reg("_div", static_cast<div_t (*)(int, int)>(&std::div));
    reg("___powidf2", +[](double a, int b) -> double { return std::pow(a, static_cast<double>(b)); });
#if defined(__SIZEOF_INT128__)
    reg("___udivti3", +[](unsigned __int128 a, unsigned __int128 b) -> unsigned __int128 { return b ? (a / b) : 0; });
#endif
    reg("_fegetenv", &fegetenv);
    reg("_fesetenv", &fesetenv);

    // Threads, Sync, Mach Time, Dispatch
    reg("_pthread_mutexattr_init", &darwin_pthread_mutexattr_init);
    reg("_pthread_mutexattr_destroy", &darwin_pthread_mutexattr_destroy);
    reg("_pthread_mutexattr_settype", &darwin_pthread_mutexattr_settype);
    reg("_pthread_mutexattr_setprotocol", &darwin_pthread_mutexattr_setprotocol);
    reg("_pthread_mutex_init", &darwin_pthread_mutex_init);
    reg("_pthread_mutex_destroy", &darwin_pthread_mutex_destroy);
    reg("_pthread_mutex_lock", &darwin_pthread_mutex_lock);
    reg("_pthread_mutex_trylock", &darwin_pthread_mutex_trylock);
    reg("_pthread_mutex_unlock", &darwin_pthread_mutex_unlock);
    reg("_pthread_condattr_init", &darwin_pthread_condattr_init);
    reg("_pthread_condattr_destroy", &darwin_pthread_condattr_destroy);
    reg("_pthread_cond_init", &darwin_pthread_cond_init);
    reg("_pthread_cond_destroy", &darwin_pthread_cond_destroy);
    reg("_pthread_cond_wait", &darwin_pthread_cond_wait);
    reg("_pthread_cond_timedwait", &darwin_pthread_cond_timedwait);
    reg("_pthread_cond_timedwait_relative_np", &darwin_pthread_cond_timedwait_relative_np);
    reg("_pthread_cond_signal", &darwin_pthread_cond_signal);
    reg("_pthread_cond_broadcast", &darwin_pthread_cond_broadcast);
    reg("_pthread_rwlock_init", &darwin_pthread_rwlock_init);
    reg("_pthread_rwlock_destroy", &darwin_pthread_rwlock_destroy);
    reg("_pthread_rwlock_rdlock", &darwin_pthread_rwlock_rdlock);
    reg("_pthread_rwlock_wrlock", &darwin_pthread_rwlock_wrlock);
    reg("_pthread_rwlock_unlock", &darwin_pthread_rwlock_unlock);
    reg("_pthread_once", &darwin_pthread_once);
    reg("_pthread_attr_init", &darwin_pthread_attr_init);
    reg("_pthread_attr_destroy", &darwin_pthread_attr_destroy);
    reg("_pthread_attr_setstacksize", &darwin_pthread_attr_setstacksize);
    reg("_pthread_attr_setdetachstate", &darwin_pthread_attr_setdetachstate);
    reg("_pthread_attr_setinheritsched", &darwin_pthread_attr_setinheritsched);
    reg("_pthread_attr_getinheritsched", &darwin_pthread_attr_getinheritsched);
    reg("_pthread_attr_setschedpolicy", &darwin_pthread_attr_setschedpolicy);
    reg("_pthread_attr_setschedparam", &darwin_pthread_attr_setschedparam);
    reg("_pthread_attr_getschedparam", &darwin_pthread_attr_getschedparam);
    reg("_pthread_setschedparam", &darwin_pthread_setschedparam);
    reg("_pthread_create", &darwin_pthread_create);
    reg("_pthread_join", &darwin_pthread_join);
    reg("_pthread_cancel", &darwin_pthread_cancel);
    reg("_pthread_detach", &darwin_pthread_detach);
    reg("_pthread_exit", &pthread_exit);
    reg("_pthread_self", &pthread_self);
    reg("_pthread_equal", &pthread_equal);
    reg("_pthread_key_create", &darwin_pthread_key_create);
    reg("_pthread_key_delete", &darwin_pthread_key_delete);
    reg("_pthread_getspecific", &pthread_getspecific);
    reg("_pthread_setspecific", &darwin_pthread_setspecific);
    reg("_pthread_setname_np", &darwin_pthread_setname_np);
    reg("_pthread_set_qos_class_self_np", &darwin_pthread_set_qos_class_self_np);
    reg("_pthread_mach_thread_np", &darwin_pthread_mach_thread_np);
    // Counted, and staged under the D2 experiment (darwin_threads.cpp, thread_policy.hpp); plain sched_yield otherwise.
    reg("_sched_yield", &darwin_sched_yield);
    reg("_sched_get_priority_max", &darwin_sched_get_priority_max);
    reg("_sched_get_priority_min", &darwin_sched_get_priority_min);

    reg("_os_unfair_lock_lock_with_flags", &darwin_os_unfair_lock_lock_with_flags);
    reg("_os_unfair_lock_trylock", &darwin_os_unfair_lock_trylock);
    reg("_os_unfair_lock_unlock", &darwin_os_unfair_lock_unlock);
    reg("_os_sync_wait_on_address", &darwin_os_sync_wait_on_address);
    reg("_os_sync_wake_by_address_any", &darwin_os_sync_wake_by_address_any);
    reg("_os_sync_wake_by_address_all", &darwin_os_sync_wake_by_address_all);
    reg("_mach_absolute_time", &darwin_mach_absolute_time);
    reg("_mach_timebase_info", &darwin_mach_timebase_info);
    reg("_clock_gettime", &darwin_clock_gettime);
    reg("_semaphore_create", &darwin_mach_semaphore_create);
    reg("_semaphore_destroy", &darwin_mach_semaphore_destroy);
    reg("_semaphore_signal", &darwin_mach_semaphore_signal);
    reg("_semaphore_wait", &darwin_mach_semaphore_wait);
    reg("_thread_policy_set", &darwin_thread_policy_set);

    reg("_dispatch_once", &darwin_dispatch_once);
    reg("_dispatch_once_f", &darwin_dispatch_once_f);
    reg("_dispatch_get_global_queue", &darwin_dispatch_get_global_queue);
    reg("_dispatch_queue_create", &darwin_dispatch_queue_create);
    reg("_dispatch_set_target_queue", &darwin_dispatch_set_target_queue);
    reg("_dispatch_async", &darwin_dispatch_async);
    reg("_dispatch_release", &darwin_dispatch_release);
    reg("_dispatch_semaphore_create", &darwin_dispatch_semaphore_create);
    reg("_dispatch_semaphore_signal", &darwin_dispatch_semaphore_signal);
    reg("_dispatch_semaphore_wait", &darwin_dispatch_semaphore_wait);
    reg("_dispatch_data_create", &darwin_dispatch_data_create);

    // Sysctl / Dyld / Kqueue / Network
    reg("_sysctlbyname", &darwin_sysctlbyname);
    reg("_openlog", &darwin_openlog);
    reg("_vsyslog", &darwin_vsyslog);
#if defined(__aarch64__)
    reg("_syslog", &cyp_darwin_syslog);
#endif
    reg("_closelog", &darwin_closelog);
    reg("_sysctl", &darwin_sysctl);
    reg("_sysconf", &darwin_sysconf);
    reg("_dlopen", &darwin_dlopen);
    reg("_dlsym", &darwin_dlsym);
    reg("_dlclose", &darwin_dlclose);
    reg("_dlerror", &darwin_dlerror);
    reg("_dladdr", &darwin_dladdr);
    reg("_kqueue", &darwin_kqueue);
    reg("_kevent", &darwin_kevent);
    reg("_kevent64", &darwin_kevent64);
    reg("_socket", errno_synced<&socket, Fails::kMinusOne>);
    reg("_socketpair", errno_synced<&socketpair, Fails::kMinusOne>);
    reg("_select", errno_synced<&select, Fails::kMinusOne>);
    reg("_connect", errno_synced<&connect, Fails::kMinusOne>);
    reg("_bind", errno_synced<&bind, Fails::kMinusOne>);
    reg("_listen", errno_synced<&listen, Fails::kMinusOne>);
    reg("_accept", errno_synced<&accept, Fails::kMinusOne>);
    reg("_send", errno_synced<&send, Fails::kMinusOne>);
    reg("_sendto", errno_synced<&sendto, Fails::kMinusOne>);
    reg("_recv", errno_synced<&recv, Fails::kMinusOne>);
    reg("_recvfrom", errno_synced<&recvfrom, Fails::kMinusOne>);
    reg("_shutdown", errno_synced<&shutdown, Fails::kMinusOne>);
    reg("_poll", errno_synced<&poll, Fails::kMinusOne>);
    reg("_getaddrinfo", &getaddrinfo);  // EAI_* codes are returned (bionic uses the BSD numbers Darwin has)
    reg("_freeaddrinfo", &freeaddrinfo);
    reg("_gethostname", errno_synced<&gethostname, Fails::kMinusOne>);
    reg("_inet_pton", errno_synced<&inet_pton, Fails::kMinusOne>);
    reg("_inet_ntop", errno_synced<&inet_ntop, Fails::kNull>);
    reg("_in6addr_any", const_cast<in6_addr*>(&in6addr_any));

    // Signals & setjmp/longjmp
    reg("_sigprocmask", &darwin_sigprocmask);
    reg("_pthread_sigmask", &darwin_pthread_sigmask);
    reg("_sigaction", &darwin_sigaction);
    reg("_signal", &darwin_signal);
    reg("_setjmp", &darwin_setjmp);
    reg("__setjmp", &darwin_setjmp);
    reg("_longjmp", &darwin_longjmp);
    reg("__longjmp", &darwin_longjmp);
    reg("_sigsetjmp", &darwin_sigsetjmp);
    reg("_siglongjmp", &darwin_siglongjmp);
}

}  // namespace cyport::darwin
