#include "cp2077_runner.hpp"
#include "bink_trace.hpp"
#include "cp2077_cvars.hpp"
#include "cp2077_markers.hpp"
#include "cp2077_memory_budget.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cctype>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <iterator>
#include <link.h>
#include <memory>
#include <mutex>
#include <poll.h>
#include <string>
#include <time.h>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/auxv.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/sysinfo.h>
#include <thread>
#include <ucontext.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include "../audio/audio_shim.hpp"
#include "../core/device_info.hpp"
#include "../core/logger.hpp"
#include "../core/trampoline_pool.hpp"
#include "../darwin/darwin_abi.hpp"
#include "../darwin/darwin_crt.hpp"
#include "../darwin/darwin_sync.hpp"
#include "../darwin/libcxx_bridge.hpp"
#include "../darwin/thread_policy.hpp"
#include "../frameworks/frameworks_core.hpp"
#include "../frameworks/frameworks_ext.hpp"
#include "../graphics/metal/metal_api.hpp"
#include "../graphics/metal/metal_shaders.hpp"
#include "../graphics/framegen/lsfg_host.hpp"
#include "../graphics/vulkan/gpu_turbo.hpp"
#include "../graphics/vulkan/perf_hint.hpp"
#include "../graphics/metal/spirv_relaxed.hpp"
#include "../graphics/vulkan/vk_context.hpp"
#include "../loader/dyld_compat.hpp"
#include "../loader/symbol_resolver.hpp"
#include "../objc/objc_runtime.hpp"

extern "C" void darwin_set_reported_memory(uint64_t bytes);  // darwin_sysctl_env.cpp
extern "C" uint64_t darwin_reported_memory_override();       // darwin_sysctl_env.cpp: 0 = the device's RAM

extern "C" void darwin_set_qos_mapping_enabled(bool enabled);  // darwin_threads.cpp
extern "C" void darwin_set_game_services_enabled(bool enabled);  // darwin_sysctl_env.cpp

// Calls fn(arg) with the stack pointer at stack_top (16-byte aligned) and returns on the caller's stack. An ordinary
// out-of-line call for the compiler (every caller-saved register, v0-v31 included, is clobbered as by any call;
// x19 / x29 / x30 are saved here), with CFI through the frame pointer so unwinders (C++ exceptions, debuggerd)
// get from the new stack back to the caller's. It replaced inline asm whose register inputs and clobber list the
// compiler could not fully see (x4 / x5 inputs left as if unchanged, v-registers undeclared).
extern "C" void cyp_call_on_stack(void* arg, void (*fn)(void*), void* stack_top);
#if defined(__aarch64__)
__asm__(
    ".text\n"
    ".p2align 2\n"
    ".global cyp_call_on_stack\n"
    ".hidden cyp_call_on_stack\n"
    ".type cyp_call_on_stack, %function\n"
    "cyp_call_on_stack:\n"
    "  .cfi_startproc\n"
    "  stp x29, x30, [sp, #-32]!\n"
    "  .cfi_def_cfa_offset 32\n"
    "  .cfi_offset w30, -24\n"
    "  .cfi_offset w29, -32\n"
    "  str x19, [sp, #16]\n"
    "  .cfi_offset w19, -16\n"
    "  mov x29, sp\n"
    "  .cfi_def_cfa w29, 32\n"
    "  mov x19, sp\n"
    "  mov sp, x2\n"
    "  blr x1\n"
    "  mov sp, x19\n"
    "  ldr x19, [sp, #16]\n"
    "  ldp x29, x30, [sp], #32\n"
    "  .cfi_def_cfa wsp, 0\n"
    "  .cfi_restore w19\n"
    "  .cfi_restore w29\n"
    "  .cfi_restore w30\n"
    "  ret\n"
    "  .cfi_endproc\n"
    ".size cyp_call_on_stack, .-cyp_call_on_stack\n");
#else
extern "C" void cyp_call_on_stack(void* arg, void (*fn)(void*), void*) { fn(arg); }
#endif

namespace cyport::game {
namespace {

constexpr const char* kTag = "CYP_RUN";
loader::DyldRuntime* g_dyld_for_crash = nullptr;
char g_crash_dump_dir[512] = {};  // folder of the log file: crash_*.spv go there (set before handlers)

// Return addresses of PAC-enabled host libraries (e.g. vulkan.adreno.so) carry the signature in the bits
// above the virtual address size. Android arm64 kernels use 39- or 48-bit user VAs; set at install time.
uintptr_t g_va_mask = ~static_cast<uintptr_t>(0);

void init_va_mask() {
    int probe = 0;
    const auto stack_addr = reinterpret_cast<uintptr_t>(&probe);
    g_va_mask = (stack_addr < (1ULL << 39)) ? ((1ULL << 39) - 1) : ((1ULL << 48) - 1);
}

void emit_crash_line(const char* line) {
    if (!line) return;
    size_t len = std::strlen(line);
    // stderr is redirected into the log file when file logging is on: write once.
    if (get_log_file_fd() >= 0) {
        write_raw_log(line, len);
    } else {
        std::fwrite(line, 1, len, stderr);
    }
}

// Host libraries (address range and file name), copied with dl_iterate_phdr when the crash handlers are installed.
// The crash handler names host addresses from this table: dladdr takes the dynamic linker's lock, and a fault while
// another thread holds it (dlopen of a Vulkan driver, of a shader compiler library) would hang the handler and lose
// both our report and debuggerd's tombstone. Libraries loaded later show as bare addresses in our report; the
// tombstone that follows it names them.
struct HostModule {
    uintptr_t start;
    uintptr_t end;
    char name[80];
};
constexpr int kMaxHostModules = 512;
HostModule g_host_modules[kMaxHostModules];
std::atomic<int> g_host_module_count{0};

int collect_host_module(dl_phdr_info* info, size_t, void* data) {
    auto* n = static_cast<int*>(data);
    if (*n >= kMaxHostModules) return 1;
    uintptr_t lo = UINTPTR_MAX, hi = 0;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr)& ph = info->dlpi_phdr[i];
        if (ph.p_type != PT_LOAD) continue;
        lo = std::min<uintptr_t>(lo, info->dlpi_addr + ph.p_vaddr);
        hi = std::max<uintptr_t>(hi, info->dlpi_addr + ph.p_vaddr + ph.p_memsz);
    }
    if (lo >= hi) return 0;
    HostModule& m = g_host_modules[*n];
    m.start = lo;
    m.end = hi;
    const char* path = (info->dlpi_name && info->dlpi_name[0]) ? info->dlpi_name : "<main program>";
    const char* slash = std::strrchr(path, '/');
    std::snprintf(m.name, sizeof(m.name), "%s", slash ? slash + 1 : path);
    ++*n;
    return 0;
}

void snapshot_host_modules() {
    g_host_module_count.store(0, std::memory_order_release);  // a crash meanwhile sees no host names, not torn ones
    int n = 0;
    dl_iterate_phdr(&collect_host_module, &n);
    g_host_module_count.store(n, std::memory_order_release);
}

// Async-signal-safe: the runtime's image table (lock-free) and the host module snapshot; no dladdr.
void describe_addr(uintptr_t addr, const char* prefix) {
    char buf[256];
    uintptr_t base = 0;
    const char* img_name = nullptr;
    if (g_dyld_for_crash && g_dyld_for_crash->find_image_for_address(addr, base, img_name)) {
        std::snprintf(buf, sizeof(buf), "  %s0x%llx (%s + 0x%llx)\n", prefix, static_cast<unsigned long long>(addr),
                      img_name ? img_name : "<macho>", static_cast<unsigned long long>(addr - base));
        emit_crash_line(buf);
        return;
    }
    const int n = g_host_module_count.load(std::memory_order_acquire);
    for (int i = 0; i < n; ++i) {
        const HostModule& m = g_host_modules[i];
        if (addr >= m.start && addr < m.end) {
            std::snprintf(buf, sizeof(buf), "  %s0x%llx (%s + 0x%llx)\n", prefix, static_cast<unsigned long long>(addr),
                          m.name, static_cast<unsigned long long>(addr - m.start));
            emit_crash_line(buf);
            return;
        }
    }
    std::snprintf(buf, sizeof(buf), "  %s0x%llx (<unknown>)\n",
                  prefix, static_cast<unsigned long long>(addr));
    emit_crash_line(buf);
}

// Reads 16 bytes for the crash handler's frame walk without faulting (write(2) on a pipe returns EFAULT for
// unmapped memory): a second fault inside the handler would be fatal at once, without any report or tombstone.
// Its own pipe: the stall sampler's may be in use on another thread.
int g_crash_probe_pipe[2] = {-1, -1};

bool crash_probe_read16(uintptr_t addr, uintptr_t out[2]) {
    if (g_crash_probe_pipe[1] < 0) return false;
    const ssize_t w = ::write(g_crash_probe_pipe[1], reinterpret_cast<const void*>(addr), 16);
    if (w <= 0) return false;
    const ssize_t r = ::read(g_crash_probe_pipe[0], out, static_cast<size_t>(w));  // drains a partial write too
    return w == 16 && r == 16;
}

// The fatal signals we report on. Their previous actions (debuggerd's handler as bionic and ART's sigchain hand
// them back) are kept: after our report the signal goes on to that handler, which writes the tombstone and ends the
// process with the original signal, as without us.
constexpr int kCrashSignals[] = {SIGSEGV, SIGBUS, SIGILL, SIGABRT, SIGFPE, SIGTRAP, SIGSYS};
struct sigaction g_prev_actions[NSIG];
bool g_prev_saved[NSIG] = {};
std::atomic<pid_t> g_crash_tid{0};      // thread writing the report; 0 = none yet
std::atomic<bool> g_crash_report_done{false};

bool is_real_handler(const struct sigaction& sa) {
    return (sa.sa_flags & SA_SIGINFO) ? sa.sa_sigaction != nullptr
                                      : (sa.sa_handler != SIG_DFL && sa.sa_handler != SIG_IGN);
}

// Hands a fatal signal on to the action before ours. Without one, the default action is restored and the signal
// raised again for software signals (abort, kill); a hardware fault simply happens again when the handler returns.
void chain_to_previous(int sig, siginfo_t* info, void* uctx) {
    if (sig > 0 && sig < NSIG && g_prev_saved[sig] && is_real_handler(g_prev_actions[sig])) {
        const struct sigaction& prev = g_prev_actions[sig];
        if (prev.sa_flags & SA_SIGINFO) {
            prev.sa_sigaction(sig, info, uctx);
        } else {
            prev.sa_handler(sig);
        }
        return;
    }
    struct sigaction dfl{};
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    sigaction(sig, &dfl, nullptr);
    if (!info || info->si_code <= 0) {
        syscall(SYS_rt_tgsigqueueinfo, getpid(), gettid(), sig, info);
    }
}

void crash_handler(int sig, siginfo_t* info, void* uctx_raw) {
    const int saved_errno = errno;
    auto* uc = static_cast<ucontext_t*>(uctx_raw);
    const auto self = static_cast<pid_t>(gettid());
    // The KGSL power setting outlives the process: put it back first, whatever happens below.
    gfx::vk::restore_gpu_power_signal_safe();
    // One report at a time. A fault inside our own report (same thread) goes straight on to the previous handler;
    // another thread that faults meanwhile waits for the report (up to 2 s, so debuggerd does not stop the process
    // in the middle of it), adds one line and then goes on as well.
    pid_t expected = 0;
    if (!g_crash_tid.compare_exchange_strong(expected, self, std::memory_order_acq_rel)) {
        if (expected != self) {
            for (int i = 0; i < 200 && !g_crash_report_done.load(std::memory_order_acquire); ++i) {
                const timespec ts{0, 10'000'000};
                nanosleep(&ts, nullptr);
            }
            char line[160];
            std::snprintf(line, sizeof(line), "[CRASH SIGNAL %d on thread %d as well, during the report of thread %d] "
                          "addr=%p\n", sig, static_cast<int>(self), static_cast<int>(expected),
                          info ? info->si_addr : nullptr);
            emit_crash_line(line);
#if defined(__aarch64__)
            if (uc) describe_addr(static_cast<uintptr_t>(uc->uc_mcontext.pc) & g_va_mask, "PC: ");
#endif
        }
        errno = saved_errno;
        chain_to_previous(sig, info, uctx_raw);
        return;
    }
#if defined(__aarch64__)
    uintptr_t pc = uc ? static_cast<uintptr_t>(uc->uc_mcontext.pc) : 0;
    uintptr_t lr = uc ? static_cast<uintptr_t>(uc->uc_mcontext.regs[30]) : 0;
    uintptr_t fp = uc ? static_cast<uintptr_t>(uc->uc_mcontext.regs[29]) : 0;
    uintptr_t sp = uc ? static_cast<uintptr_t>(uc->uc_mcontext.sp) : 0;
    uintptr_t x0 = uc ? static_cast<uintptr_t>(uc->uc_mcontext.regs[0]) : 0;
    uintptr_t x1 = uc ? static_cast<uintptr_t>(uc->uc_mcontext.regs[1]) : 0;
#else
    uintptr_t pc = 0, lr = 0, fp = 0, sp = 0, x0 = 0, x1 = 0;
#endif
    flush_log_from_crash();  // queued log lines go before the crash report
    char thread_name[17] = {};
    prctl(PR_GET_NAME, thread_name, 0, 0, 0);
    char hdr[320];
    // SIGALRM is the launcher's test timer ("alarm" setting), not a fault: say so in the header.
    if (sig == SIGALRM) {
        std::snprintf(hdr, sizeof(hdr),
                      "\n[TEST TIMER EXPIRED: launcher alarm, signal %d - not a crash] addr=%p SP=0x%llx "
                      "x0=0x%llx x1=0x%llx\n",
                      sig, info ? info->si_addr : nullptr, static_cast<unsigned long long>(sp),
                      static_cast<unsigned long long>(x0), static_cast<unsigned long long>(x1));
    } else {
        // si_code tells a fault (SEGV_MAPERR 1, SEGV_ACCERR 2, BUS_ADRALN 1, TRAP_BRKPT 1, SYS_SECCOMP 1, ...) from a
        // signal sent by a thread (negative: abort, tgkill); for SIGSYS the refused system call is named.
        int n = std::snprintf(hdr, sizeof(hdr), "\n[CRASH SIGNAL %d code %d] thread %d '%s' addr=%p SP=0x%llx "
                              "x0=0x%llx x1=0x%llx", sig, info ? info->si_code : 0, static_cast<int>(self),
                              thread_name, info ? info->si_addr : nullptr, static_cast<unsigned long long>(sp),
                              static_cast<unsigned long long>(x0), static_cast<unsigned long long>(x1));
        if (sig == SIGSYS && info && n > 0 && static_cast<size_t>(n) < sizeof(hdr)) {
            n += std::snprintf(hdr + n, sizeof(hdr) - static_cast<size_t>(n), " syscall=%d (refused by seccomp)",
                               info->si_syscall);
        }
        if (n > 0 && static_cast<size_t>(n) < sizeof(hdr)) {
            std::snprintf(hdr + n, sizeof(hdr) - static_cast<size_t>(n), "\n");
        }
    }
    emit_crash_line(hdr);
#if defined(__aarch64__)
    // Every general register: a bad pointer usually sits in a callee-saved one (table base, loop cursor), and x0/x1
    // alone did not say which slot of the game's registry was garbage in the 0.1.106 benchmark crash.
    if (uc && sig != SIGALRM) {
        char regs[160];
        for (int r = 2; r <= 28; r += 4) {
            int n = 0;
            for (int k = r; k < r + 4 && k <= 28; ++k) {
                n += std::snprintf(regs + n, sizeof(regs) - static_cast<size_t>(n), "  x%d=0x%llx", k,
                                   static_cast<unsigned long long>(uc->uc_mcontext.regs[k]));
            }
            std::snprintf(regs + n, sizeof(regs) - static_cast<size_t>(n), "\n");
            emit_crash_line(regs);
        }
    }
#endif
    describe_addr(pc & g_va_mask, "PC: ");
    describe_addr(lr & g_va_mask, "LR: ");
    for (int depth = 0; depth < 24 && fp >= sp && fp < sp + 8ULL * 1024 * 1024 && (fp & 0x7) == 0; ++depth) {
        uintptr_t frame[2];
        if (!crash_probe_read16(fp, frame)) break;
        uintptr_t next_fp = frame[0];
        uintptr_t ret_lr = frame[1] & g_va_mask;
        if (ret_lr == 0) break;
        char tag[16];
        std::snprintf(tag, sizeof(tag), "#%02d ", depth);
        describe_addr(ret_lr, tag);
        if (next_fp <= fp) break;
        fp = next_fp;
    }
    // A fault inside the Vulkan driver's shader compiler: name the pipeline(s) and dump the SPIR-V.
    gfx::metal::report_pipelines_in_flight(static_cast<int>(self), g_crash_dump_dir, emit_crash_line);
    if (sig != SIGALRM) {
        emit_crash_line("  (the signal goes on to the system's crash handler: the tombstone has every thread)\n");
    }
    int fd = get_log_file_fd();
    if (fd >= 0) ::fsync(fd);
    g_crash_report_done.store(true, std::memory_order_release);
    if (sig == SIGALRM) _exit(128 + sig);  // the test timer ends the run quietly, as before
    errno = saved_errno;
    chain_to_previous(sig, info, uctx_raw);
}

// SIGTERM (the system or a debugger stopping the process; the low-memory killer and force-stop use SIGKILL, which
// nothing can catch): GPU power management back, the queued log lines out, then the previous action.
void term_handler(int sig, siginfo_t* info, void* uctx) {
    const int saved_errno = errno;
    gfx::vk::restore_gpu_power_signal_safe();
    flush_log_from_crash();
    emit_crash_line("\n[SIGTERM: the process is being stopped; GPU power management restored]\n");
    errno = saved_errno;
    chain_to_previous(sig, info, uctx);
}

// bionic gives the main thread and every thread it creates (pthread_create, which the game's threads also go
// through, and the Java-created runner thread) an alternate signal stack (32 KiB on 64-bit), and SA_ONSTACK runs
// the handlers on it, so a stack overflow is reported too. This checks the runner thread (the size is logged) and
// adds a stack where none is set.
void ensure_alt_signal_stack() {
    stack_t cur{};
    if (sigaltstack(nullptr, &cur) == 0 && !(cur.ss_flags & SS_DISABLE) && cur.ss_size >= 16 * 1024) {
        CYP_LOGI(kTag, "Crash handlers run on the thread's alternate signal stack (%zu KiB)", cur.ss_size / 1024);
        return;
    }
    constexpr size_t kAltStack = 64 * 1024;
    void* mem = mmap(nullptr, kAltStack, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
        CYP_LOGW(kTag, "No alternate signal stack on this thread and mmap for one failed (errno %d)", errno);
        return;
    }
    stack_t ss{};
    ss.ss_sp = mem;
    ss.ss_size = kAltStack;
    if (sigaltstack(&ss, nullptr) != 0) {
        CYP_LOGW(kTag, "sigaltstack failed (errno %d): crash handlers run on the faulting stack", errno);
        munmap(mem, kAltStack);
        return;
    }
    CYP_LOGW(kTag, "This thread had no alternate signal stack (flags 0x%x, %zu bytes); a %zu KiB one was added",
             cur.ss_flags, cur.ss_size, kAltStack / 1024);
}

// --- Frame-stall sampler ---------------------------------------------------------------------------
// When no frame has been presented for kStallNs, every thread is interrupted once with kSampleSig and its
// frame-pointer chain is captured; threads with guest (Cyberpunk2077) or runtime frames are logged. This
// shows what the game waits on during multi-second stalls (e.g. the 5 s cadence seen in the intro).
constexpr int64_t kStallNs = 2'500'000'000LL;
constexpr int kMaxStallDumps = 3;
constexpr int kMaxSampleFrames = 24;

struct ThreadSample {
    std::atomic<int> state{0};  // 0 idle, 1 requested, 2 captured
    std::atomic<pid_t> tid{0};
    int count = 0;
    uintptr_t frames[kMaxSampleFrames]{};
};
ThreadSample g_sample;
int g_probe_pipe[2] = {-1, -1};

int sample_signal() { return SIGRTMIN + 7; }

// Reads 16 bytes at `addr` without faulting: write(2) on a pipe returns EFAULT for unmapped memory.
bool probe_read16(uintptr_t addr, uintptr_t out[2]) {
    if (g_probe_pipe[1] < 0) return false;
    if (::write(g_probe_pipe[1], reinterpret_cast<const void*>(addr), 16) != 16) return false;
    return ::read(g_probe_pipe[0], out, 16) == 16;
}

void sample_handler(int, siginfo_t*, void* uctx_raw) {
    const int saved_errno = errno;
    if (g_sample.state.load(std::memory_order_acquire) == 1 &&
        g_sample.tid.load(std::memory_order_acquire) == static_cast<pid_t>(syscall(SYS_gettid))) {
#if defined(__aarch64__)
        auto* uc = static_cast<ucontext_t*>(uctx_raw);
        int n = 0;
        g_sample.frames[n++] = static_cast<uintptr_t>(uc->uc_mcontext.pc) & g_va_mask;
        g_sample.frames[n++] = static_cast<uintptr_t>(uc->uc_mcontext.regs[30]) & g_va_mask;
        uintptr_t fp = static_cast<uintptr_t>(uc->uc_mcontext.regs[29]);
        const uintptr_t sp = static_cast<uintptr_t>(uc->uc_mcontext.sp);
        while (n < kMaxSampleFrames && fp >= sp && fp < sp + 16ULL * 1024 * 1024 && (fp & 0x7) == 0) {
            uintptr_t rec[2];
            if (!probe_read16(fp, rec)) break;
            const uintptr_t ret = rec[1] & g_va_mask;
            if (ret == 0) break;
            g_sample.frames[n++] = ret;
            if (rec[0] <= fp) break;
            fp = rec[0];
        }
        g_sample.count = n;
#else
        (void)uctx_raw;
        g_sample.count = 0;
#endif
        g_sample.state.store(2, std::memory_order_release);
    }
    errno = saved_errno;
}

// "Cyberpunk2077+0x3a89f8c" / "libcyport.so+0x1234" / "0x...". Sampler thread only (not signal safe).
std::string short_addr(uintptr_t addr, bool* is_guest, bool* is_runtime) {
    char buf[160];
    uintptr_t base = 0;
    const char* name = nullptr;
    if (g_dyld_for_crash && g_dyld_for_crash->find_image_for_address(addr, base, name)) {
        const char* slash = name ? std::strrchr(name, '/') : nullptr;
        std::snprintf(buf, sizeof(buf), "%s+0x%llx", slash ? slash + 1 : (name ? name : "macho"),
                      static_cast<unsigned long long>(addr - base));
        if (is_guest) *is_guest = true;
        return buf;
    }
    Dl_info dli{};
    if (dladdr(reinterpret_cast<const void*>(addr), &dli) && dli.dli_fname) {
        const char* slash = std::strrchr(dli.dli_fname, '/');
        const char* base_name = slash ? slash + 1 : dli.dli_fname;
        if (is_runtime && std::strstr(base_name, "cyport")) *is_runtime = true;
        std::snprintf(buf, sizeof(buf), "%s+0x%llx", base_name,
                      static_cast<unsigned long long>(addr - reinterpret_cast<uintptr_t>(dli.dli_fbase)));
        return buf;
    }
    std::snprintf(buf, sizeof(buf), "0x%llx", static_cast<unsigned long long>(addr));
    return buf;
}

std::string thread_name(pid_t tid) {
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/task/%d/comm", static_cast<int>(tid));
    char name[32] = {};
    if (FILE* f = std::fopen(path, "re")) {
        if (std::fgets(name, sizeof(name), f)) {
            name[std::strcspn(name, "\n")] = '\0';
        }
        std::fclose(f);
    }
    return name;
}

void dump_all_thread_stacks(double stall_s, uint64_t frame, bool compiling) {
    std::vector<pid_t> tids;
    if (DIR* d = opendir("/proc/self/task")) {
        while (dirent* e = readdir(d)) {
            if (e->d_name[0] >= '0' && e->d_name[0] <= '9') tids.push_back(static_cast<pid_t>(std::atoi(e->d_name)));
        }
        closedir(d);
    }
    const auto self = static_cast<pid_t>(syscall(SYS_gettid));
    CYP_LOGW(kTag, "Frame stall: no present for %.1f s after frame %llu%s -- sampling %zu threads "
             "(PC, LR, then return addresses)",
             stall_s, static_cast<unsigned long long>(frame), compiling ? " (a pipeline compile is in progress)" : "",
             tids.size());
    std::string others;
    uint32_t shown = 0, silent = 0;
    for (pid_t tid : tids) {
        if (tid == self) continue;
        // Drain stale bytes a late handler might have left in the probe pipe.
        uintptr_t junk[2];
        while (::read(g_probe_pipe[0], junk, sizeof(junk)) > 0) {}
        g_sample.count = 0;
        g_sample.tid.store(tid, std::memory_order_release);
        g_sample.state.store(1, std::memory_order_release);
        if (syscall(SYS_tgkill, getpid(), tid, sample_signal()) != 0) {
            g_sample.state.store(0, std::memory_order_release);
            continue;
        }
        bool captured = false;
        for (int i = 0; i < 100; ++i) {  // up to ~100 ms
            if (g_sample.state.load(std::memory_order_acquire) == 2) {
                captured = true;
                break;
            }
            usleep(1000);
        }
        g_sample.state.store(0, std::memory_order_release);
        const std::string name = thread_name(tid);
        if (!captured) {
            ++silent;
            others += name + "(no reply) ";
            continue;
        }
        bool guest = false, runtime = false;
        std::string line;
        for (int i = 0; i < g_sample.count; ++i) {
            if (i) line += i == 1 ? " | " : " < ";
            line += short_addr(g_sample.frames[i], &guest, &runtime);
        }
        if (guest || runtime) {
            ++shown;
            CYP_LOGW(kTag, "  [tid %d '%s'] %s", static_cast<int>(tid), name.c_str(), line.c_str());
        } else {
            others += name + " ";
        }
    }
    CYP_LOGW(kTag, "Frame stall: %u threads with game/runtime frames shown, %u silent; other threads: %s", shown,
             silent, others.c_str());
}

void stall_sampler_main() {
    int dumps = 0;
    bool in_stall = false;
    int64_t stall_from = 0;  // last_present_ns when the stall was detected
    while (dumps < kMaxStallDumps || in_stall) {
        usleep(250 * 1000);
        gfx::metal::MetalPerfStats ps;
        gfx::metal::get_perf_stats(ps);
        if (ps.total_frames == 0 || ps.last_present_ns == 0) continue;
        const int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count();
        const int64_t gap = now - ps.last_present_ns;
        if (!in_stall && gap >= kStallNs && !ps.surface_lost) {
            in_stall = true;
            stall_from = ps.last_present_ns;
            ++dumps;
            dump_all_thread_stacks(static_cast<double>(gap) * 1e-9, ps.total_frames, ps.compiling_pipeline);
        } else if (in_stall && ps.last_present_ns != stall_from) {
            in_stall = false;
            CYP_LOGW(kTag, "Frame stall ended: %.2f s between frames %llu and %llu",
                     static_cast<double>(ps.last_present_ns - stall_from) * 1e-9,
                     static_cast<unsigned long long>(ps.total_frames - 1),
                     static_cast<unsigned long long>(ps.total_frames));
        }
    }
    CYP_LOGI(kTag, "Frame-stall sampler finished (%d dumps)", dumps);
}

void start_stall_sampler() {
    if (pipe2(g_probe_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        CYP_LOGW(kTag, "Frame-stall sampler disabled: pipe2 failed (errno=%d)", errno);
        return;
    }
    struct sigaction sa{};
    sa.sa_sigaction = &sample_handler;
    sa.sa_flags = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);
    if (sigaction(sample_signal(), &sa, nullptr) != 0) {
        CYP_LOGW(kTag, "Frame-stall sampler disabled: sigaction(%d) failed (errno=%d)", sample_signal(), errno);
        return;
    }
    std::thread(stall_sampler_main).detach();
    CYP_LOGI(kTag, "Frame-stall sampler armed (signal %d, threshold %.1f s, up to %d dumps)", sample_signal(),
             static_cast<double>(kStallNs) * 1e-9, kMaxStallDumps);
}

// Called twice (before the PSO warm-up and again where the game starts, with the test timer): the actions found the
// first time are the ones chained to; the host module table is refreshed each time (the Vulkan driver is loaded in
// between).
void install_crash_handlers(uint32_t alarm_seconds) {
    init_va_mask();
    if (g_crash_probe_pipe[0] < 0 && pipe2(g_crash_probe_pipe, O_NONBLOCK | O_CLOEXEC) != 0) {
        CYP_LOGW(kTag, "Crash report: pipe2 failed (errno %d), the frame walk is skipped", errno);
    }
    snapshot_host_modules();
    ensure_alt_signal_stack();
    auto install = [](int sig, void (*fn)(int, siginfo_t*, void*)) {
        struct sigaction sa{};
        sa.sa_sigaction = fn;
        sa.sa_flags = SA_SIGINFO | SA_ONSTACK;
        sigemptyset(&sa.sa_mask);
        struct sigaction old{};
        if (sigaction(sig, &sa, &old) != 0) {
            CYP_LOGW(kTag, "sigaction(%d) failed (errno %d): no crash report for this signal", sig, errno);
            return;
        }
        const bool ours = (old.sa_flags & SA_SIGINFO) && old.sa_sigaction == fn;
        if (!ours && !g_prev_saved[sig]) {
            g_prev_actions[sig] = old;
            g_prev_saved[sig] = true;
        }
    };
    int chained = 0;
    for (int sig : kCrashSignals) {
        install(sig, &crash_handler);
        chained += g_prev_saved[sig] && is_real_handler(g_prev_actions[sig]);
    }
    install(SIGALRM, &crash_handler);
    install(SIGTERM, &term_handler);
    CYP_LOGI(kTag, "Crash handlers: %zu fatal signals (SEGV BUS ILL ABRT FPE TRAP SYS), %d of them hand on to the "
             "system's handler afterwards (tombstone); SIGTERM restores GPU power management; %d host libraries known",
             std::size(kCrashSignals), chained, g_host_module_count.load(std::memory_order_relaxed));
    if (alarm_seconds > 0) {
        alarm(alarm_seconds);
    }
}

void ensure_dir(const std::string& path) {
    if (path.empty()) return;
    std::string cur;
    cur.reserve(path.size());
    for (size_t i = 0; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if ((path[i] == '/' || i + 1 == path.size()) && cur.size() > 1) {
            ::mkdir(cur.c_str(), 0755);
        }
    }
}

struct VerifiedInsnPatch {
    const char* name;
    uint64_t vm_off;
    uint32_t expected;
    uint32_t replacement;
};

// Writes one group of verified instruction words, whole or not at all: every word is compared first, then every
// page the group touches is made writable before the first word changes, so a refused mprotect leaves the code as
// it was instead of half-patched (the FSR 3 group spans four pages). Every mprotect failure is logged.
bool apply_patch_group(uintptr_t base, const VerifiedInsnPatch* patches, size_t count, const char* group) {
    for (size_t i = 0; i < count; ++i) {
        const uint32_t found = *reinterpret_cast<const uint32_t*>(base + patches[i].vm_off);
        if (found != patches[i].expected) {
            CYP_LOGW(kTag, "Skipped patch %s (found 0x%08x != expected 0x%08x)%s%s", patches[i].name, found,
                     patches[i].expected, count > 1 ? "; nothing of group " : "", count > 1 ? group : "");
            return false;
        }
    }
    const uintptr_t page_sz = static_cast<uintptr_t>(getpagesize());
    std::vector<uintptr_t> pages;
    for (size_t i = 0; i < count; ++i) {
        const uintptr_t pg = (base + patches[i].vm_off) & ~(page_sz - 1);
        if (std::find(pages.begin(), pages.end(), pg) == pages.end()) pages.push_back(pg);
    }
    size_t opened = 0;
    for (; opened < pages.size(); ++opened) {
        if (mprotect(reinterpret_cast<void*>(pages[opened]), page_sz, PROT_READ | PROT_WRITE) != 0) {
            CYP_LOGE(kTag, "Patch %s: mprotect(0x%llx, RW) failed (errno %d); none of its %zu words written", group,
                     static_cast<unsigned long long>(pages[opened]), errno, count);
            break;
        }
    }
    const bool writable = opened == pages.size();
    if (writable) {
        for (size_t i = 0; i < count; ++i) {
            auto* insn_ptr = reinterpret_cast<uint32_t*>(base + patches[i].vm_off);
            *insn_ptr = patches[i].replacement;
            __builtin___clear_cache(reinterpret_cast<char*>(insn_ptr), reinterpret_cast<char*>(insn_ptr + 1));
        }
    }
    for (size_t i = 0; i < opened; ++i) {
        if (mprotect(reinterpret_cast<void*>(pages[i]), page_sz, PROT_READ | PROT_EXEC) != 0) {
            CYP_LOGE(kTag, "Patch %s: restoring r-x on page 0x%llx failed (errno %d); running code there will fault",
                     group, static_cast<unsigned long long>(pages[i]), errno);
        }
    }
    if (writable) {
        for (size_t i = 0; i < count; ++i) {
            CYP_LOGI(kTag, "Applied verified patch: %s @ 0x%llx", patches[i].name,
                     static_cast<unsigned long long>(base + patches[i].vm_off));
        }
    }
    return writable;
}

// CPUs without FEAT_SHA3 (no HWCAP_SHA3; the game is built for Apple M1, which has it): the main binary uses EOR3
// (three-way vector XOR, 91 sites, e.g. the hash loop at 0x101027eb8) unconditionally, so such a phone dies with
// SIGILL ILL_ILLOPC the first time one runs (2026-12-04 crash report, thread redDispatcher5). Each EOR3 becomes a
// branch to a stub of two plain EORs (or one ORR) that branches back to the next instruction: same result, same
// registers, no flags touched. The stubs live in one page allocated within branch range (+-128 MiB) of every site,
// just below the image (the game's __text is ~83 MiB). Sites are found by encoding in the image's instruction
// sections; the group is written whole or not at all (apply_patch_group compares every word first).
// CPUs without FEAT_FRINTTS (no HWCAP2_FRINT, ARMv8.2 cores such as Snapdragon 865 / 870 / 888): the main binary has 31
// vector FRINT32X (0x100fbc6bc.., 0x103f24aec..), each directly followed by FCVTZS to int32 (clang's lrintf). FRINT32X
// becomes FRINTX in place (same rounding mode and inexact flag, ARMv8.0): for values that fit in int32 the FCVTZS result
// is identical; outside int32 (undefined behaviour in the source) FCVTZS saturates instead of giving INT_MIN, and NaN
// gives 0 instead of INT_MIN. FRINT64X becomes FRINTX the same way. One word each, verified, no stubs.
void patch_frint_without_frintts(loader::LoadedImage* img) {
#if defined(__aarch64__)
#ifndef HWCAP2_FRINT
#define HWCAP2_FRINT (1 << 8)
#endif
    if ((getauxval(AT_HWCAP2) & HWCAP2_FRINT) != 0) return;
    const auto base = static_cast<uintptr_t>(img->base);
    std::vector<VerifiedInsnPatch> patches;
    for (const auto& seg : img->parsed.segments) {
        for (const auto& sec : seg.sections) {
            if ((sec.flags & 0x80000400u) == 0 || sec.size < 4) continue;
            auto* host = static_cast<const uint32_t*>(img->vm_to_host(sec.addr));
            if (!host) continue;
            const size_t n = static_cast<size_t>(sec.size / 4);
            for (size_t i = 0; i < n; ++i) {
                // FRINT32X / FRINT64X (vector, 2S / 4S / 2D): 0 Q 1 01110 0 sz 1 00001 1111o 10 Rn Rd
                if ((host[i] & 0xBFBFEC00u) == 0x2E21E800u) {
                    const auto addr = reinterpret_cast<uintptr_t>(host + i);
                    patches.push_back({"frint32x_to_frintx", addr - base, host[i], (host[i] & ~0xF000u) | 0x9000u});
                }
            }
        }
    }
    if (patches.empty()) return;
    const bool ok = apply_patch_group(base, patches.data(), patches.size(), "frint_without_frintts");
    CYP_LOGI(kTag, "CPU without FRINTTS: %zu FRINT32X/FRINT64X instructions of the game %s", patches.size(),
             ok ? "now run as FRINTX" : "NOT patched (the game will stop with SIGILL when it runs one)");
#else
    (void)img;
#endif
}

void patch_eor3_without_sha3(loader::LoadedImage* img) {
#if defined(__aarch64__)
#ifndef HWCAP_SHA3
#define HWCAP_SHA3 (1 << 17)
#endif
#ifndef MAP_FIXED_NOREPLACE
#define MAP_FIXED_NOREPLACE 0x100000
#endif
    if ((getauxval(AT_HWCAP) & HWCAP_SHA3) != 0) return;
    const auto base = static_cast<uintptr_t>(img->base);
    struct Site {
        uintptr_t addr;
        uint32_t word;
    };
    std::vector<Site> sites;
    for (const auto& seg : img->parsed.segments) {
        for (const auto& sec : seg.sections) {
            if ((sec.flags & 0x80000400u) == 0 || sec.size < 4) continue;  // S_ATTR_(PURE|SOME)_INSTRUCTIONS
            auto* host = static_cast<const uint32_t*>(img->vm_to_host(sec.addr));
            if (!host) continue;
            const size_t n = static_cast<size_t>(sec.size / 4);
            for (size_t i = 0; i < n; ++i) {
                if ((host[i] & 0xFFE08000u) == 0xCE000000u) {  // EOR3 Vd.16B, Vn.16B, Vm.16B, Va.16B
                    sites.push_back({reinterpret_cast<uintptr_t>(host + i), host[i]});
                }
            }
        }
    }
    if (sites.empty()) {
        CYP_LOGI(kTag, "CPU without SHA3: the game binary has no EOR3; nothing to patch");
        return;
    }
    uintptr_t lo = sites.front().addr, hi = sites.front().addr;
    for (const Site& s : sites) {
        lo = std::min(lo, s.addr);
        hi = std::max(hi, s.addr);
    }
    const uintptr_t page_sz = static_cast<uintptr_t>(getpagesize());
    const size_t bytes = ((sites.size() * 3 * 4) + page_sz - 1) & ~(page_sz - 1);
    constexpr intptr_t kRange = (128ll << 20) - (1 << 20);  // B reach, with a margin
    auto in_range = [&](uintptr_t p) {
        return static_cast<intptr_t>(hi - p) < kRange && static_cast<intptr_t>(p + bytes - lo) < kRange;
    };
    uint32_t* pool = nullptr;
    for (int k = 1; k <= 96 && !pool; ++k) {
        const uintptr_t want = (img->span_start - static_cast<uintptr_t>(k) * (1u << 20) - bytes) & ~(page_sz - 1);
        if (!in_range(want)) break;
        void* p = mmap(reinterpret_cast<void*>(want), bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p == MAP_FAILED) continue;
        if (reinterpret_cast<uintptr_t>(p) == want || in_range(reinterpret_cast<uintptr_t>(p))) {
            pool = static_cast<uint32_t*>(p);
        } else {
            munmap(p, bytes);  // an old kernel took the address as a hint and put it elsewhere
        }
    }
    if (!pool) {
        CYP_LOGE(kTag, "CPU without SHA3: no free memory within branch range of the game's %zu EOR3 instructions; "
                 "the game will stop with SIGILL when it runs one", sites.size());
        return;
    }
    auto vec_eor = [](uint32_t d, uint32_t n, uint32_t m) { return 0x6E201C00u | (m << 16) | (n << 5) | d; };
    auto branch = [](uintptr_t from, uintptr_t to) {
        return 0x14000000u | (static_cast<uint32_t>((static_cast<intptr_t>(to) - static_cast<intptr_t>(from)) >> 2) &
                              0x03FFFFFFu);
    };
    std::vector<VerifiedInsnPatch> patches;
    patches.reserve(sites.size());
    uint32_t* w = pool;
    for (const Site& s : sites) {
        const uint32_t d = s.word & 31u, n = (s.word >> 5) & 31u, a = (s.word >> 10) & 31u, m = (s.word >> 16) & 31u;
        uint32_t* stub = w;
        if (d != a) {  // d = n ^ m (d may be n or m), then d ^= a (a untouched)
            *w++ = vec_eor(d, n, m);
            *w++ = vec_eor(d, d, a);
        } else if (d != m) {  // d is a: d ^= n, then d ^= m (m untouched)
            *w++ = vec_eor(d, d, n);
            *w++ = vec_eor(d, d, m);
        } else {  // d = a = m: n ^ a ^ a = n
            *w++ = 0x4EA01C00u | (n << 16) | (n << 5) | d;  // ORR Vd.16B, Vn.16B, Vn.16B (MOV)
        }
        *w = branch(reinterpret_cast<uintptr_t>(w), s.addr + 4);
        ++w;
        patches.push_back({"eor3_to_stub", s.addr - base, s.word, branch(s.addr, reinterpret_cast<uintptr_t>(stub))});
    }
    __builtin___clear_cache(reinterpret_cast<char*>(pool), reinterpret_cast<char*>(w));
    if (mprotect(pool, bytes, PROT_READ | PROT_EXEC) != 0) {
        CYP_LOGE(kTag, "CPU without SHA3: making the EOR3 stubs executable failed (errno %d); not patched", errno);
        munmap(pool, bytes);
        return;
    }
#if defined(PR_SET_VMA) && defined(PR_SET_VMA_ANON_NAME)
    prctl(PR_SET_VMA, PR_SET_VMA_ANON_NAME, reinterpret_cast<uintptr_t>(pool), bytes,
          reinterpret_cast<uintptr_t>("cyport eor3 stubs"));
#endif
    const bool ok = apply_patch_group(base, patches.data(), patches.size(), "eor3_without_sha3");
    CYP_LOGI(kTag, "CPU without SHA3: %zu EOR3 instructions of the game %s (stubs at %p, %zu bytes)", sites.size(),
             ok ? "now run as two EORs" : "NOT patched (the game will stop with SIGILL when it runs one)",
             static_cast<void*>(pool), bytes);
#else
    (void)img;
#endif
}

// Set by prepare_fsr3_upscaler_option when the served options.json lists FSR 3 in Resolution Scaling.
std::atomic<bool> g_fsr3_upscaler_listed{false};
// The served options.json has the FSR 3 quality list Auto / NativeAA / Quality / Balanced / Performance / Dynamic
// (the first-run default "Quality" is position 2 of it).
std::atomic<bool> g_fsr3_quality_list_known{false};
constexpr char kMacOptionsSuffix[] = "/r6/config/settings/platform/mac/options.json";

// The quoted strings of the JSON array whose '[' is at `open` (the names in it have no escapes); *close = its ']'.
bool json_string_array(const std::string& s, size_t open, size_t* close, std::vector<std::string>* out) {
    out->clear();
    for (size_t i = open + 1; i < s.size();) {
        const char c = s[i];
        if (c == ']') {
            *close = i;
            return true;
        }
        if (c == '"') {
            const size_t e = s.find('"', i + 1);
            if (e == std::string::npos) return false;
            out->push_back(s.substr(i + 1, e - i - 1));
            i = e + 1;
        } else if (c == ',' || std::isspace(static_cast<unsigned char>(c))) {
            ++i;
        } else {
            return false;
        }
    }
    return false;
}

// AMD FSR 3 in Resolution Scaling (0.1.240 behind the launcher's FSR 3 test switch, always since 0.1.241 and the
// first-run default): this macOS build defines the Resolution Scaling setting in the game's
// r6/config/settings/platform/mac/options.json as "Off", "FSR2", "MetalFX" (is_dynamic false), so the menu never offers
// FSR 3, although the game has the FSR 3 upscaler (UpscalingType 3, the FSR manager's Upscale 0x104395adc) and the
// same file carries its sub-settings ("FSR3" quality with NativeAA, "FSR3_Sharpness"). The FSR 3 frame generator gets
// its render sizes only from that upscaler (0.1.239, log 232849: with the MetalFX upscaler one of its passes asks
// 67108864 x 67108864 groups every frame). A copy of the file with "FSR3" inserted before "MetalFX" (the order of the
// game's own GetAvailableResolutionScalingTechniques 0x1047bacf0) is written to <data>/config_overrides/ and served in
// its place; the game folder stays read-only. Both arrays are compared with the expected lists first; anything else
// leaves the game's file in use. apply_cp2077_patches then makes the position -> type formulas count FSR 3. Ran in
// 0.1.240 (logs 235115, 235340): upscaler set up, Performance 640x360 -> 1280x720, NativeAA at full size.
void prepare_fsr3_upscaler_option(const RunnerConfig& cfg) {
    const std::string src = darwin::remap_darwin_path((cfg.game_root + kMacOptionsSuffix).c_str());
    auto fail = [&](const char* why) {
        CYP_LOGW(kTag, "Resolution Scaling: AMD FSR 3 not added (%s, '%s'); the menu keeps Off / FSR 2 / MetalFX and the "
                 "first run keeps the game's defaults", why, src.c_str());
    };
    std::string text;
    if (FILE* f = std::fopen(src.c_str(), "rb")) {
        char buf[65536];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), f)) > 0) text.append(buf, n);
        std::fclose(f);
    }
    if (text.empty()) return fail("file not read");
    const size_t name = text.find("\"name\": \"ResolutionScaling\"");
    if (name == std::string::npos) return fail("no ResolutionScaling setting");
    size_t block_end = text.find("\"name\"", name + 8);
    if (block_end == std::string::npos) block_end = text.size();
    const size_t values = text.find("\"values\"", name);
    const size_t display = text.find("\"display_values\"", name);
    if (values == std::string::npos || display == std::string::npos || values > block_end || display > block_end) {
        return fail("values not found in the setting");
    }
    const size_t v_open = text.find('[', values), d_open = text.find('[', display);
    size_t v_close = 0, d_close = 0;
    std::vector<std::string> v, d;
    if (v_open > block_end || d_open > block_end || !json_string_array(text, v_open, &v_close, &v) ||
        !json_string_array(text, d_open, &d_close, &d)) {
        return fail("values not readable");
    }
    const std::vector<std::string> want_v = {"Off", "FSR2", "MetalFX"};
    const std::vector<std::string> want_d = {"UI-Settings-Video-QualitySetting-Off", "UI-Settings-Video-Advanced-FSR2",
                                             "UI-Settings-Video-Advanced-MFX"};
    if (v != want_v || d != want_d) return fail("values are not Off / FSR2 / MetalFX");
    // The FSR 3 quality list, for the first-run default "Quality" (position 2; apply_cp2077_patches). Read before the
    // insertions below move the text.
    {
        const size_t q = text.find("\"name\": \"FSR3\"");
        size_t q_end = q == std::string::npos ? std::string::npos : text.find("\"name\"", q + 8);
        if (q_end == std::string::npos) q_end = text.size();
        const size_t q_values = q == std::string::npos ? std::string::npos : text.find("\"values\"", q);
        const size_t q_open = q_values == std::string::npos ? std::string::npos : text.find('[', q_values);
        size_t q_close = 0;
        std::vector<std::string> qv;
        const std::vector<std::string> want_q = {"Auto", "NativeAA", "Quality", "Balanced", "Performance", "Dynamic"};
        if (q_open != std::string::npos && q_open < q_end && json_string_array(text, q_open, &q_close, &qv) &&
            qv == want_q) {
            g_fsr3_quality_list_known.store(true, std::memory_order_relaxed);
        } else {
            CYP_LOGW(kTag, "Resolution Scaling: the FSR 3 quality list is not Auto / NativeAA / Quality / Balanced / "
                     "Performance / Dynamic; the first run keeps the game's FSR 3 quality");
        }
    }
    // display_values follow values in the file: insert there first so the earlier offset stays valid.
    const size_t d_mfx = text.find("\"UI-Settings-Video-Advanced-MFX\"", d_open);
    const size_t v_mfx = text.find("\"MetalFX\"", v_open);
    if (d_mfx > d_close || v_mfx > v_close || v_close > d_open) return fail("unexpected layout");
    text.insert(d_mfx, "\"UI-Settings-Video-Advanced-FSR3\", ");
    text.insert(v_mfx, "\"FSR3\", ");
    const std::string dir = cfg.data_dir + "/config_overrides";
    ensure_dir(dir);
    const std::string out = dir + "/mac_options_fsr3.json";
    FILE* f = std::fopen(out.c_str(), "wb");
    if (!f) return fail("copy not writable");
    const bool ok = std::fwrite(text.data(), 1, text.size(), f) == text.size();
    if (std::fclose(f) != 0 || !ok) return fail("copy not written");
    darwin::set_game_file_override(kMacOptionsSuffix, out);
    g_fsr3_upscaler_listed.store(true, std::memory_order_relaxed);
    // The game's first run (InGameConfig::IsFirstRun) picks its own graphics defaults; without a saved settings file
    // this start is one. Only for the log: the first-run defaults are a code patch (apply_cp2077_patches).
    const std::string user_settings =
        cfg.data_dir + "/home/Library/Application Support/CD Projekt Red/Cyberpunk 2077/UserSettings.json";
    const bool first_run = ::access(user_settings.c_str(), F_OK) != 0;
    CYP_LOGI(kTag, "Resolution Scaling lists Off / FSR2 / FSR3 / MetalFX (options.json served from '%s', %zu bytes); "
             "saved settings %s", out.c_str(), text.size(),
             first_run ? "absent: the game's first run, defaults AMD FSR 3 Quality without frame generation"
                       : "present: the game keeps the player's choice");
}

// ray_tracing: the Vulkan device has ray queries (docs/raytracing.md). MetalFX Frame Interpolation is always reported
// as supported (docs/metalfx_frame_interpolation.md; the off marker of 0.1.182-0.1.197 is gone).
void apply_cp2077_patches(loader::LoadedImage* main_img, bool ray_tracing) {
    patch_eor3_without_sha3(main_img);
    patch_frint_without_frintts(main_img);
    std::vector<VerifiedInsnPatch> patches = {
        {"pool_16gb_to_4gb", 0x0000ee28ULL, 0xd2c00088u, 0xd2c00028u},
        {"pool_64gb_to_4gb", 0x0000ee68ULL, 0xd2c00209u, 0xd2c00029u},
        {"pool_32gb_to_4gb", 0x0000eeacULL, 0xd2c00109u, 0xd2c00029u},
        {"watchdog_skip",    0x03c567ecULL, 0xf001cc61u, 0x14000018u},
    };
    if (ray_tracing) {
        // The game's device capability function (0x103a71c04..0x103a71d5c) allows ray tracing only when
        // recommendedMaxWorkingSetSize is above 0x1800FFFFF (about 6 GiB): `cmp x9, x25 ; ccmp w8, #0, #4, hi`. The
        // runtime reports 3 GiB on purpose (the same value sizes the game's heaps, and it marks the device as low
        // on memory below that threshold), so that one comparison becomes `cmp x9, #0`: any non-zero working set
        // passes, and the other conditions (supportsRaytracing, device name, OS version) stay.
        patches.push_back({"rt_working_set_gate", 0x03a71d20ULL, 0xeb19013fu, 0xf100013fu});
    }
    const auto base = static_cast<uintptr_t>(main_img->base);
    std::vector<VerifiedInsnPatch> fsr3_upscaler_group;  // FSR 3 in Resolution Scaling, one group after the single patches
    {
        // The same device capability function stores "MetalFX Frame Interpolation supported" (device data + 0x10,
        // read by GetHardwareMFXFrameInterpolationSupport 0x1045ff5e8) as (operatingSystemVersion.major > 26):
        // `cmp x8, #0x1a ; cset w8, gt ; ... ; strb w8, [x24, #0x10]` at 0x103a71dac..0x103a71db8. The runtime
        // reports macOS 15.5, so the game never offers MetalFX in its Frame Generation setting. Only the cset
        // becomes `mov w8, #1`; the denoiser flag next to it (+0xf, from the same version) stays 0, and the
        // reported OS version does not change (other paths depend on it). The neighbouring instructions are
        // compared first, so another build of the game is left alone.
        const auto* w = reinterpret_cast<const uint32_t*>(base + 0x03a71dacULL);
        if (w[0] == 0xf100691fu && w[3] == 0x39004308u) {
            patches.push_back({"metalfx_frame_interpolation_supported", 0x03a71db0ULL, 0x1a9fd7e8u, 0x52800028u});
        } else {
            CYP_LOGW(kTag, "MetalFX frame generation: the capability code at 0x103a71dac is not the expected one "
                     "(0x%08x, 0x%08x); not patched", w[0], w[3]);
        }
    }
    {
        // FSR 3 frame generation is always offered (0.1.243, the player's wish; 0.1.238-0.1.242 behind a launcher test
        // switch, 0.1.182-0.1.237 hidden from the list by the 32-word group hide_fsr3, see docs/workarounds.md item 43).
        // GetAvailableFrameGenerationTechniques (0x1047bc3ac) lists "Off" and "FSR3" unconditionally and "MetalFX" when
        // supported (patch above). The renderer (0x10458c888..0x10458c89c, the only caller of the FSR 3 manager's Reset)
        // turns FSR 3 FG on only when the mode at start AND the requested type are both 2. The requested type is a
        // FrameGenerationType (FSR3 = 2), but the mode at start is the setting's POSITION in
        // GetAllFrameGenerationTechniques, which this macOS build fills with "Off", "FSR3", "MetalFX": FSR 3 is position
        // 1, so the two never match. It is also fixed at start-up: a player who starts with MetalFX (position 2) and
        // picks FSR 3 in the menu gets nothing (0.1.238, log 231713). The accessor FrameGenerationModeOnStart
        // (0x104606c68) has two callers, both here (== 2 and == 3); the stored byte (renderer + 0x7d74, written at
        // 0x1045fcf1c) is otherwise only copied into a settings snapshot. So the start-mode condition is dropped: the
        // `b.ne` after `bl 0x104606c68 ; cmp w0, #2` becomes a nop, and FSR 3 FG follows the requested type alone
        // (`cmp w21, #2`), like the MetalFX path does. MetalFX (5) and Off (0) still fail that check. The frame
        // generator gets its render sizes only from the FSR 3 upscaler (UpscalingType 3 runs the manager's Upscale).
        constexpr uint32_t kNop = 0xd503201fu;
        if (*reinterpret_cast<const uint32_t*>(base + 0x0458c88cULL) == 0x9401e8f7u &&
            *reinterpret_cast<const uint32_t*>(base + 0x0458c890ULL) == 0x7100081fu &&
            *reinterpret_cast<const uint32_t*>(base + 0x0458c898ULL) == 0x71000abfu) {
            patches.push_back({"fsr3_fg_ignore_mode_at_start", 0x0458c894ULL, 0x54000221u, kNop});
            CYP_LOGI(kTag, "FSR 3 frame generation: offered in the Frame Generation list and follows the menu without "
                     "the start-up mode; it needs Graphics -> Resolution Scaling = AMD FSR 3");
        } else {
            CYP_LOGW(kTag, "FSR 3 frame generation: the renderer's check at 0x10458c88c..0x10458c898 is not the "
                     "expected code; not patched (the game will not switch FSR 3 FG on)");
        }
    }
    // FSR 3 in Resolution Scaling (prepare_fsr3_upscaler_option served options.json with Off / FSR2 / FSR3 / MetalFX).
    // Two copies of the list position -> UpscalingType formula, in GetUpscalingType (0x1047bd45c) and
    // OnResolutionScalingChanged (0x1047c03dc): `csinc w8, wzr, wP, eq ; cmp w8, #2 ; cinc wT, w8, hi ; ...` count Off 0
    // and FSR2 2, then skip type 3 (FSR 3) and, without FSR 4, types 4..6, so position 2 is MetalFX (7). The `cinc` that
    // skips type 3 becomes `mov wT, w8`: position 2 -> 3 (FSR 3), position 3 -> 7 (MetalFX). The way back
    // (SetResolutionScaling 0x1047ba980) already gives 3 -> 2 and clamps MetalFX to the last position. The graphics
    // presets (SetResolutionScalingBasedOnPreset 0x1047ba3d8) set position 1 for a preset with FSR 2 and
    // SetResolutionScaling(7) - the last position - for one with MetalFX (no longer called with the FSR 3 upscaler
    // listed: presets_keep_upscaler below). FSR 4 (renderer vtable +0x60) is never
    // supported here (the runtime reports macOS 15); with it, position 3 would be FSR 4. The `cmp w8, #2` before each
    // word is compared as well; on any mismatch the game's options.json is served again, so the menu and the formula
    // never disagree.
    std::vector<VerifiedInsnPatch> first_run_group;  // first-run defaults, only together with the upscaler group
    std::vector<VerifiedInsnPatch> preset_group;     // quick presets leave the upscaler alone, same condition
    if (g_fsr3_upscaler_listed.load(std::memory_order_relaxed)) {
        if (*reinterpret_cast<const uint32_t*>(base + 0x047bd4d0ULL) == 0x7100091fu &&
            *reinterpret_cast<const uint32_t*>(base + 0x047c03e4ULL) == 0x7100091fu) {
            fsr3_upscaler_group = {
                {"upscaler_pos_to_type_fsr3_1", 0x047bd4d4ULL, 0x1a889513u, 0x2a0803f3u},
                {"upscaler_pos_to_type_fsr3_2", 0x047c03e8ULL, 0x1a889515u, 0x2a0803f5u},
            };
        } else {
            darwin::set_game_file_override(kMacOptionsSuffix, "");
            CYP_LOGW(kTag, "Resolution Scaling: the formulas at 0x1047bd4d0 / 0x1047c03e4 are not the expected code; "
                     "AMD FSR 3 not added (the game's options.json is used)");
        }
        // First-run defaults (the player's wish, 2026-12-02): AMD FSR 3, quality "Quality", no frame generation.
        // SelectQualityLevel (0x1047d487c) calls OnDetectCapabilitiesOnFreshStart_GraphicsTab (0x1047c2a2c) only when
        // InGameConfig::IsFirstRun; that function sets list settings to their LAST position (`ldr w8, [xV, #0x9c]`
        // = the value count ; `cmp w8, #1 ; csinc w8, w8, wzr, lt ; sub w8, w8, #1`): the FSR 2 and FSR 3 quality
        // lists (CNames from the globals 0x109665420 "FSR2" / 0x109665428 "FSR3", filled at 0x1047c7cdc / 0x1047c7d54)
        // to "Dynamic", Resolution Scaling to MetalFX, Frame Generation to MetalFX. The three `sub` become a fixed
        // position: FSR 3 quality 2 ("Quality" of Auto / NativeAA / Quality / ..., checked in options.json), Resolution
        // Scaling 2 (FSR 3 in the served list), Frame Generation 0 ("Off" heads the list in every variant). The
        // instruction that names each variable is compared too (ldr x1, [x22, #0x218] for FSR3; the top movk of the
        // ResolutionScaling / FrameGeneration CName).
        // The same start then applies the detected quick preset, and its preset-change listener (0x104609e80 ->
        // OnPresetChanged 0x1047bf7b0, the Apple Silicon preset: GetRenderSettings_AppleSilicon, upscaler type 7 at
        // +0x19c) writes Resolution Scaling TWICE, so MetalFX replaced the first-run FSR 3:
        //  1. MapRenderingSettingsToInGameSettings (0x1047d61f4, called only from OnPresetChanged at 0x1047bf864) ends
        //     with `ResolutionScaling = min(settings +0x19c, count - 1)` - the TYPE used as a list position, so 7 is
        //     clamped to the last position, MetalFX - through the list setter 0x1012d35dc (`bl` at 0x1047d7410), then
        //     the FSR 2 / MetalFX quality lists from +0x184 / +0x198;
        //  2. SetResolutionScalingBasedOnPreset (0x1047ba3d8; its only caller is the `bl` at 0x1047bf874) sets the
        //     upscaler again from the same +0x19c (2 -> FSR 2, 7 -> MetalFX, else Off).
        // Log 005937 (0.1.241): all three first_run_* patches applied, MetalFX temporal scaler 12 s later. 0.1.242 NOPed
        // only call 2 and log 081603 (0.1.243, first run) still had MetalFX from call 1 - which therefore is the LAST
        // write of the first run. 0.1.244 NOPed call 1 as well and log 082628 (first run) had NO upscaler (type 0,
        // "Off" in the menu) until the player picked FSR 3: something between the first-run function and the preset
        // leaves Off, and on the Mac only the preset's write covered it (the FSR 3 quality from first_run_fsr3_quality
        // did survive: "quality 1" = 1280x720 from 1080p). So call 1 now sets FSR 3 instead of the preset's type:
        // `ldrb w8, [x19, #0x19c]` -> `mov w8, #2` (presets_upscaler_fsr3; the following `min(w8, count - 1)`, the
        // empty-list -1 and the setter are kept), and call 2 stays a NOP (presets_keep_upscaler). A quick preset - on the
        // first run, on "restore defaults" or picked in the menu - selects AMD FSR 3 as the game's presets selected
        // MetalFX before. Normal launches do not apply a preset (logs 002942 / 003651 / 080326 / 080738 with saved
        // settings: FSR 3 from the start on 0.1.241-0.1.242). The words around each site are compared too: the
        // ResolutionScaling CName (movz/movk), the list lookup, the argument move and the setter call after the load;
        // the MapRenderingSettingsToInGameSettings call, argument moves and the notification around call 2.
        const auto word = [base](uint64_t off) { return *reinterpret_cast<const uint32_t*>(base + off); };
        if (!fsr3_upscaler_group.empty()) {
            const bool map_site = word(0x047d73d4ULL) == 0xd28b1308u && word(0x047d73e0ULL) == 0xf2f32248u &&
                                  word(0x047d73e8ULL) == 0xaa1503e0u && word(0x047d73ecULL) == 0x972bb6f4u &&
                                  word(0x047d73f4ULL) == 0xb9409c09u && word(0x047d740cULL) == 0xaa1403e2u &&
                                  word(0x047d7410ULL) == 0x972bf073u && word(0x047d7414ULL) == 0x3940a2e8u;
            const bool by_preset_site = word(0x047bf864ULL) == 0x94005a64u && word(0x047bf868ULL) == 0x910843e0u &&
                                        word(0x047bf86cULL) == 0xaa1403e1u && word(0x047bf870ULL) == 0xaa1303e2u &&
                                        word(0x047bf878ULL) == 0xaa1503e0u && word(0x047bf87cULL) == 0x528000c1u;
            if (map_site && by_preset_site) {
                preset_group = {
                    {"presets_upscaler_fsr3", 0x047d73f0ULL, 0x39467268u, 0x52800048u},
                    {"presets_keep_upscaler", 0x047bf874ULL, 0x97ffead9u, 0xd503201fu},
                };
            } else {
                CYP_LOGW(kTag, "Quick presets: %s is not the expected code; presets keep setting the upscaler (MetalFX)",
                         map_site ? "OnPresetChanged at 0x1047bf864..0x1047bf87c"
                                  : "MapRenderingSettingsToInGameSettings at 0x1047d73d4..0x1047d7414");
            }
        }
        const bool rs_site = word(0x047c2be0ULL) == 0xf2f32248u && word(0x047c2c08ULL) == 0xb9409e88u &&
                             word(0x047c2c0cULL) == 0x7100051fu && word(0x047c2c10ULL) == 0x1a9fb508u;
        const bool fg_site = word(0x047c2c6cULL) == 0xf2e359c8u && word(0x047c2c8cULL) == 0xb9409e88u &&
                             word(0x047c2c90ULL) == 0x7100051fu && word(0x047c2c94ULL) == 0x1a9fb508u;
        const bool q_site = word(0x047c2b48ULL) == 0xf9410ec1u && word(0x047c2b68ULL) == 0xf2e92828u &&
                            word(0x047c2b7cULL) == 0xb9409ea8u && word(0x047c2b80ULL) == 0x7100051fu &&
                            word(0x047c2b84ULL) == 0x1a9fb508u;
        if (!fsr3_upscaler_group.empty() && rs_site && fg_site) {
            first_run_group = {
                {"first_run_upscaler_fsr3", 0x047c2c14ULL, 0x51000508u, 0x52800048u},
                {"first_run_frame_generation_off", 0x047c2c98ULL, 0x51000508u, 0x52800008u},
            };
            if (q_site && g_fsr3_quality_list_known.load(std::memory_order_relaxed)) {
                first_run_group.push_back({"first_run_fsr3_quality", 0x047c2b88ULL, 0x51000508u, 0x52800048u});
            } else {
                CYP_LOGW(kTag, "First-run defaults: the FSR 3 quality site at 0x1047c2b48..0x1047c2b88 or the quality "
                         "list is not the expected one; the first run keeps the game's FSR 3 quality");
            }
        } else if (!fsr3_upscaler_group.empty()) {
            CYP_LOGW(kTag, "First-run defaults: OnDetectCapabilitiesOnFreshStart_GraphicsTab at 0x1047c2be0..0x1047c2c98 "
                     "is not the expected code; the first run keeps the game's defaults (MetalFX)");
        }
    }
    for (const auto& p : patches) {
        apply_patch_group(base, &p, 1, p.name);
    }
    bool fsr3_upscaler_ok = false;
    if (!fsr3_upscaler_group.empty()) {
        fsr3_upscaler_ok = apply_patch_group(base, fsr3_upscaler_group.data(), fsr3_upscaler_group.size(), "fsr3_upscaler");
        if (fsr3_upscaler_ok) {
            CYP_LOGI(kTag, "Resolution Scaling: AMD FSR 3 added (position 2 -> UpscalingType 3, MetalFX position 3 -> 7)");
        } else {
            darwin::set_game_file_override(kMacOptionsSuffix, "");
            CYP_LOGW(kTag, "Resolution Scaling: AMD FSR 3 not added (patch refused, see above); the game's options.json "
                     "is used");
        }
    }
    if (fsr3_upscaler_ok && !first_run_group.empty()) {
        if (apply_patch_group(base, first_run_group.data(), first_run_group.size(), "first_run_defaults")) {
            CYP_LOGI(kTag, "First-run defaults: Resolution Scaling = AMD FSR 3, %s, Frame Generation = Off (they apply "
                     "only when the game has no saved settings)",
                     first_run_group.size() == 3 ? "FSR 3 quality = Quality" : "FSR 3 quality = the game's");
        } else {
            CYP_LOGW(kTag, "First-run defaults: patch refused (see above); the first run keeps the game's defaults");
        }
    }
    if (fsr3_upscaler_ok && !preset_group.empty()) {
        if (apply_patch_group(base, preset_group.data(), preset_group.size(), "presets_keep_upscaler")) {
            CYP_LOGI(kTag, "Quick presets: Resolution Scaling from a preset is AMD FSR 3 (the Apple Silicon preset used to "
                     "set MetalFX twice, in MapRenderingSettingsToInGameSettings and SetResolutionScalingBasedOnPreset; "
                     "the first run applies a preset after its defaults)");
        } else {
            CYP_LOGW(kTag, "Quick presets: patch refused (see above); presets keep setting the upscaler (MetalFX)");
        }
    }
}

// The launcher's "Memory for the game" as a floor on the game's texture mip skip (cp2077_memory_budget.hpp). The game
// keeps one global, GlobalTextureSettings at 0x109d1cda0: +0x10 the number of top mips every texture it creates leaves
// out, +0x11 "console variants" (adds the texture's own console mip offset). Both texture creation paths read it
// (0x104589ac8 and 0x10458a198: skip = +0x10 [+ console offset], 0 for texture group 0xc) and clamp it themselves
// (0x10458a8d8: at most mips - 1; block-compressed formats step back until both dimensions stay multiples of 4), so a
// larger skip only drops more top mips. Its only writer is SelectTextureQualityLevel (0x1047d4660; called at start-up
// and when Texture Quality changes in the menu, level = the menu's position + 2): Console 0x100, ConsoleSafe 0x101,
// Low 2, Medium 1, High `strh wzr`, SafeMode 5, Auto by its memory figure (< 2 GiB 5, < 4 GiB 2, < 6 GiB 1, else 0).
// Each constant below the floor becomes the floor: `mov w9, #F` (High: `adrp x9` -> `mov w9, #F` and its `strh wzr`
// -> `b 0x1047d4750`, the store the other levels share; x9 is not read after it, x8 stays the global). The shared
// store (`adrp x10 ; strh w9, [x10, #0xdb0]`), the `b` after High's store, the level compare and the Auto result's
// store are compared as well. Applies only to textures created afterwards: before the first load at start-up.
bool apply_texture_mip_floor(loader::LoadedImage* main_img, int floor) {
    if (floor <= 0) return true;
    const auto base = static_cast<uintptr_t>(main_img->base);
    const auto word = [base](uint64_t off) { return *reinterpret_cast<const uint32_t*>(base + off); };
    if (word(0x047d46bcULL) != 0x71000a7fu || word(0x047d46e4ULL) != 0x1400001du ||
        word(0x047d4750ULL) != 0x9002aa4au || word(0x047d4754ULL) != 0x791b6149u ||
        word(0x047d4794ULL) != 0x39004109u) {
        CYP_LOGW(kTag, "Texture mip floor: SelectTextureQualityLevel at 0x1047d46bc..0x1047d4794 is not the expected "
                 "code; not patched (the game's Texture Quality alone decides)");
        return false;
    }
    const auto mov_w9 = [](uint32_t imm) { return 0x52800009u | (imm << 5); };
    const uint32_t f = static_cast<uint32_t>(std::min(floor, 4));
    std::vector<VerifiedInsnPatch> group = {
        {"tex_mip_floor_high", 0x047d46dcULL, 0x9002aa49u, mov_w9(f)},
        {"tex_mip_floor_high_store", 0x047d46e0ULL, 0x791b613fu, 0x1400001cu},  // b 0x1047d4750
        {"tex_mip_floor_console", 0x047d472cULL, 0x52802009u, mov_w9(0x100 + f)},
        {"tex_mip_floor_auto_6gib", 0x047d4784ULL, 0x1a9f27e9u, mov_w9(f)},     // was cset w9, lo (0 or 1)
    };
    if (f >= 2) {
        group.push_back({"tex_mip_floor_medium", 0x047d4734ULL, 0x52800029u, mov_w9(f)});
        group.push_back({"tex_mip_floor_console_safe", 0x047d474cULL, 0x52802029u, mov_w9(0x100 + f)});
    }
    if (f >= 3) {
        group.push_back({"tex_mip_floor_low", 0x047d46fcULL, 0x52800049u, mov_w9(f)});
        group.push_back({"tex_mip_floor_auto_4gib", 0x047d4778ULL, 0x52800049u, mov_w9(f)});
    }
    if (!apply_patch_group(base, group.data(), group.size(), "texture_mip_floor")) {
        CYP_LOGW(kTag, "Texture mip floor: patch refused (see above); the game's Texture Quality alone decides");
        return false;
    }
    CYP_LOGI(kTag, "Texture mip floor: every texture the game creates skips at least %u top mip(s) (%zu words in "
             "SelectTextureQualityLevel; menu Texture Quality High / Medium / Low = %u / %u / %u)", f, group.size(), f,
             std::max(1u, f), std::max(2u, f));
    return true;
}

// The game's own frame generation (FSR 3) as its GPU layer sees it, logged whenever it changes. Read-only.
// The state is an object inside the layer's device data: a pointer at vm 0x109a281a8, object at +0x10fea68. Its
// layout comes from the disassembly of SetFrameGenerationConfig (0x103a96c4c: +0x16b enabled, +0xe4 switch
// pending, +0x140 the dispatch callback), the present function (0x103a96d44: +0x16a "the game renders into the
// generator's textures", copied from +0x16b at every present; +0x114 presents in flight; +0x120 the minimum time
// per shown frame) and the present thread (0x103a96518: +0xe5 thread started, +0x10c frames queued for it; it
// takes two drawables per queued frame). The accessor IsFrameGenerationRedirectingBackBuffer at 0x103a73618
// (adrp + ldr of the pointer, mov + movk of +0x10febd2, ldrb, ret) is compared word by word first, so another
// build of the game leaves this off instead of reading somewhere else.
//
// Above that layer the renderer decides (0x10458c888..0x10458c8e8, the only caller of the FSR 3 manager's Reset
// 0x104395800): frame generation is on only when "the mode at start" equals the requested type, both 2 (FSR 3; or
// both 3). The requested type comes from the setting through a table (0x1047b96a4: entry 1 "FSR3" -> 2, entry 2
// "MetalFX" -> 5). The mode at start is a byte the renderer stores once at start-up (renderer + 0x7d74, written at
// 0x1045fcf1c from GetFrameGenerationTypeOnStart 0x1047c60a8) and that function returns the setting's position in
// the list of all techniques, which this build fills with "Off", "FSR3", "MetalFX": 1 for FSR 3. Read statically
// that never equals 2; the log line below shows what the running game really holds. The renderer is the pointer
// at vm 0x109d239a8, the FSR 3 manager at renderer + 0x7678 with its flags at +0x190000 (0x2c1 enabled, 0x2c2 off
// for now, 0x2c8 swapchain replaced, 0x2b1 set up); the code that defines these places is compared first.
//
// Setting that byte to 2 was tried (0.1.148..0.1.151, marker file cyport_game_framegen, since removed): FSR 3
// frame generation then switches on completely and hangs the GPU on its first frame, because its render sizes
// (+0x2e0..+0x2ec) are written only by the FSR 3 upscaler pass (Upscale, 0x104395adc), and that run used another
// upscaler. The upscaler list does offer FSR 3 (correction 2026-12-01); since 0.1.238 a verified code patch
// (fsr3_fg_ignore_mode_at_start, always on since 0.1.243) fixes the check instead of writing the byte. This function
// only reads. See "Исправлено (для истории)" in docs/workarounds.md.
// FSR 3 frame generation over the MetalFX upscaler (ours or SGSR 2), 0.1.247. The generator's prepare pass
// (PrepareFrameGeneration 0x1043977a4) takes four sizes from the FSR 3 manager (manager + 0x190000 + 0x2e0..0x2ec:
// ldr w23/w26 [x24, #0x2e8/#0x2ec], ldr d1 [x24, #0x2e0]) and the output size Reset stored at +0x2b8; jitter, camera and
// textures come from the frame. Only FSR 3's own upscaler pass (Upscale 0x104395adc) writes the four sizes: +0x2e0/+0x2e4
// = the frame's render size (its largest one when the dynamic-resolution flag +0x2a8 is set), +0x2e8/+0x2ec = the size
// rendered this frame (ldur d0 [frame, #0x2c]; str d0 [x24, #0x2e8]). With the MetalFX upscaler they stayed 0, the
// generator worked on an empty frame and every generated frame was a copy (logs 232849, 233835). The MetalFX encode is
// told the same two sizes (the scaler's input texture and its content size), so its hook stores them for the generator
// whenever FSR 3 frame generation is on and FSR 3's upscaler is not the one in use. Logs 080326 / 080738 (FSR 3
// upscaler): +0x2e0 = +0x2e8 = the render size without the flag; 235340 with it: 1280x720 / 640x360.
namespace fsr3_fg_sizes {

uintptr_t g_base = 0;
int g_probe[2] = {-1, -1};  // its own pipe: the hook runs on the game's render thread, the state log on its own
std::mutex g_mtx;
uint32_t g_last_written[4] = {};  // under g_mtx
uint64_t g_writes = 0;             // under g_mtx

// Reads game heap memory that may have been freed: through the pipe, a stale pointer fails instead of faulting.
bool peek(uintptr_t addr, void* out, size_t len) {
    const ssize_t w = ::write(g_probe[1], reinterpret_cast<const void*>(addr), len);
    if (w <= 0) return false;
    const ssize_t r = ::read(g_probe[0], out, static_cast<size_t>(w));
    return w == static_cast<ssize_t>(len) && r == w;
}

void on_mtlfx_temporal(uint32_t tex_w, uint32_t tex_h, uint32_t content_w, uint32_t content_h, uint32_t out_w,
                       uint32_t out_h) {
    std::lock_guard lk(g_mtx);
    const auto renderer = *reinterpret_cast<const uintptr_t*>(g_base + 0x09d239a8ULL);
    uintptr_t mgr = 0;
    if (!renderer || !peek(renderer + 0x7678, &mgr, sizeof(mgr)) || !mgr) return;
    uint8_t f[0x50] = {};  // manager + 0x190000 + 0x2a0 .. 0x2ef
    const uintptr_t flags = mgr + 0x190000 + 0x2a0;
    if (!peek(flags, f, sizeof(f))) return;
    const bool fg_enabled = (f[0x2c1 - 0x2a0] & 1u) != 0;
    const uint8_t upscaler_in_use = f[0x2b3 - 0x2a0];  // 3 = FSR 3's own upscaler: its Upscale writes the sizes
    if (!fg_enabled || upscaler_in_use == 3 || content_w == 0 || content_h == 0) return;
    const bool dynamic_res = f[0x2a8 - 0x2a0] != 0;
    const uint32_t want[4] = {dynamic_res ? tex_w : content_w, dynamic_res ? tex_h : content_h, content_w, content_h};
    uint32_t now[4];
    std::memcpy(now, f + (0x2e0 - 0x2a0), sizeof(now));
    if (std::memcmp(now, want, sizeof(want)) == 0) return;
    std::memcpy(reinterpret_cast<void*>(flags + (0x2e0 - 0x2a0)), want, sizeof(want));
    ++g_writes;
    if (std::memcmp(g_last_written, want, sizeof(want)) != 0 || g_writes <= 3 || (g_writes & (g_writes - 1)) == 0) {
        std::memcpy(g_last_written, want, sizeof(want));
        CYP_LOGI(kTag, "FSR 3 frame generation over the MetalFX upscaler: generator sizes +0x2e0/+0x2e4 %ux%u, "
                 "+0x2e8/+0x2ec %ux%u written (were %ux%u / %ux%u; MetalFX %ux%u of %ux%u -> %ux%u, dynamic resolution "
                 "flag %u, upscaler in use %u; write #%llu)", want[0], want[1], want[2], want[3], now[0], now[1], now[2],
                 now[3], content_w, content_h, tex_w, tex_h, out_w, out_h, dynamic_res ? 1u : 0u,
                 static_cast<unsigned>(upscaler_in_use), static_cast<unsigned long long>(g_writes));
    }
}

// The code that defines the four fields, word by word: Upscale's stores and PrepareFrameGeneration's loads.
bool install(uintptr_t base) {
    struct Word {
        uint64_t off;
        uint32_t word;
    };
    static const Word kWords[] = {
        {0x04395b40ULL, 0x91464278u},  // Upscale: add x24, x19, #0x190, lsl #12
        {0x04395b84ULL, 0xb902e308u},  //   str w8, [x24, #0x2e0]
        {0x04395b8cULL, 0xb902e708u},  //   str w8, [x24, #0x2e4]
        {0x04395b90ULL, 0xfc42c120u},  //   ldur d0, [x9, #0x2c]
        {0x04395b94ULL, 0xfd017700u},  //   str d0, [x24, #0x2e8]
        {0x04397800ULL, 0x91464018u},  // PrepareFrameGeneration: add x24, x0, #0x190, lsl #12
        {0x04397830ULL, 0xb942eb17u},  //   ldr w23, [x24, #0x2e8]
        {0x04397834ULL, 0xb942ef1au},  //   ldr w26, [x24, #0x2ec]
        {0x04397858ULL, 0xfd417301u},  //   ldr d1, [x24, #0x2e0]
    };
    for (const Word& w : kWords) {
        uint32_t v = 0;
        std::memcpy(&v, reinterpret_cast<const void*>(base + w.off), 4);
        if (v != w.word) {
            CYP_LOGW(kTag, "FSR 3 frame generation over MetalFX: the code at 0x%llx is 0x%08x, expected 0x%08x; the "
                     "generator sizes are not filled (its frames stay copies with the MetalFX upscaler)",
                     static_cast<unsigned long long>(0x100000000ULL + w.off), v, w.word);
            return false;
        }
    }
    if (pipe2(g_probe, O_NONBLOCK | O_CLOEXEC) != 0) {
        CYP_LOGW(kTag, "FSR 3 frame generation over MetalFX: pipe2 failed (errno %d), sizes not filled", errno);
        return false;
    }
    g_base = base;
    gfx::metal::set_mtlfx_temporal_hook(&on_mtlfx_temporal);
    CYP_LOGI(kTag, "FSR 3 frame generation over the MetalFX upscaler (ours / SGSR 2): the generator's sizes are filled "
             "at every MetalFX encode while FSR 3 frame generation is on and FSR 3's upscaler is not in use");
    return true;
}

}  // namespace fsr3_fg_sizes

// The frame rate limit counts game frames (gfx::metal pace_next_drawable). The game's FSR 3 frame generation shows two
// drawables per game frame (the generated and the real one, each through its own nextDrawable); the Metal layer cannot
// see that by itself, so it asks here: the GPU layer's "enabled" byte (object + 0x16b, the "GPU layer: enabled" of the
// 2 s state log), read on demand through its own pipe. 0.1.249: before, a 30 fps limit held FSR 3
// frame generation at 30 shown frames (15 of the game).
namespace fsr3_fg_presenting {

uintptr_t g_dev_ptr_addr = 0;  // the device pointer's address in the image's __DATA
uint64_t g_object_off = 0;
int g_probe[2] = {-1, -1};
std::mutex g_mtx;

bool query() {
    std::lock_guard lk(g_mtx);
    const auto dev = *reinterpret_cast<const uintptr_t*>(g_dev_ptr_addr);
    if (!dev) return false;
    const uintptr_t addr = dev + g_object_off + 0x16b;
    uint8_t b = 0;
    if (::write(g_probe[1], reinterpret_cast<const void*>(addr), 1) != 1) return false;  // EFAULT: freed meanwhile
    return ::read(g_probe[0], &b, 1) == 1 && (b & 1u) != 0;
}

void install(uintptr_t dev_ptr_addr, uint64_t object_off) {
    if (pipe2(g_probe, O_NONBLOCK | O_CLOEXEC) != 0) {
        CYP_LOGW(kTag, "Frame rate limit: pipe2 failed (errno %d); with the game's FSR 3 frame generation the limit "
                 "counts shown frames, not game frames", errno);
        return;
    }
    g_dev_ptr_addr = dev_ptr_addr;
    g_object_off = object_off;
    gfx::metal::set_external_frame_gen_query(&query);
    CYP_LOGI(kTag, "Frame rate limit: counts game frames with the game's FSR 3 frame generation too (two drawables "
             "per game frame while its GPU layer is on)");
}

}  // namespace fsr3_fg_presenting

void start_frame_generation_state_log(loader::LoadedImage* main_img) {
    static const uint32_t kAccessor[6] = {0xb002fda8u, 0xf940d508u, 0x529d7a49u, 0x72a021e9u, 0x38696900u, 0xd65f03c0u};
    constexpr uint64_t kAccessorOff = 0x03a73618ULL, kDevicePtrOff = 0x09a281a8ULL, kObjectOff = 0x10fea68ULL;
    const auto base = static_cast<uintptr_t>(main_img->base);
    if (main_img->span_size < 0x09d239b0ULL ||
        std::memcmp(reinterpret_cast<const void*>(base + kAccessorOff), kAccessor, sizeof(kAccessor)) != 0) {
        CYP_LOGW(kTag, "Game frame generation state: the accessor at 0x103a73618 is not the expected code, the state "
                 "is not logged");
        return;
    }
    fsr3_fg_presenting::install(base + kDevicePtrOff, kObjectOff);  // the accessor above reads the same pointer
    // mov w8, #0x7d74 ; ldrb w0, [x0, x8] ; ret | adrp x23, 0x109d23000 ; add x23, x23, #0x9a8 |
    // ldr x20, [x0, #0x7678] | add x8, x0, #0x190000 ; ldrb w9, [x8, #0x2c1]
    struct Expect {
        uint64_t off;
        uint32_t words[3];
        uint32_t count;
    };
    static const Expect kUpper[] = {{0x04606c68ULL, {0x528fae88u, 0x38686800u, 0xd65f03c0u}, 3},
                                    {0x0458c6b4ULL, {0xf002bcb7u, 0x9126a2f7u, 0}, 2},
                                    {0x0458c880ULL, {0xf97b3c14u, 0, 0}, 1},
                                    {0x043959f8ULL, {0x91464008u, 0x394b0509u, 0}, 2}};
    bool upper_known = true;
    for (const Expect& e : kUpper) {
        upper_known = upper_known && std::memcmp(reinterpret_cast<const void*>(base + e.off), e.words, e.count * 4) == 0;
    }
    if (!upper_known) {
        CYP_LOGW(kTag, "Game frame generation state: the renderer's code is not the expected one, only the GPU layer's "
                 "state is logged");
    } else {
        fsr3_fg_sizes::install(base);  // the renderer -> FSR 3 manager path above is verified
    }
    // The two root pointers live in the image's __DATA (mapped for the whole run); everything behind them is game heap
    // that the game frees and re-creates (settings changes, shutdown). Those reads go through a pipe (write(2)
    // returns EFAULT for unmapped memory), so a stale pointer costs a skipped sample instead of the process.
    int probe[2] = {-1, -1};
    if (pipe2(probe, O_NONBLOCK | O_CLOEXEC) != 0) {
        CYP_LOGW(kTag, "Game frame generation state: pipe2 failed (errno %d), the state is not logged", errno);
        return;
    }
    std::thread([base, upper_known, probe] {
        auto peek = [&probe](uintptr_t addr, void* out, size_t len) {
            const ssize_t w = ::write(probe[1], reinterpret_cast<const void*>(addr), len);
            if (w <= 0) return false;
            const ssize_t r = ::read(probe[0], out, static_cast<size_t>(w));  // drains a partial write too
            return w == static_cast<ssize_t>(len) && r == w;
        };
        uint32_t last = ~0u;
        uint32_t last_sizes[7] = {};
        int32_t last_hudless = 0;
        uint32_t last_small = ~0u;  // the first sample is logged even when everything is zero
        for (uint32_t tick = 0;; ++tick) {
            // Fast at first: the game applies its settings in the first seconds.
            std::this_thread::sleep_for(std::chrono::milliseconds(tick < 600 ? 50 : 2000));
            uint32_t mode_on_start = 0xFF, mgr_state = 0;
            if (upper_known) {
                const auto renderer = *reinterpret_cast<const uintptr_t*>(base + 0x09d239a8ULL);
                uint8_t mode = 0;
                uintptr_t mgr = 0;
                if (renderer && peek(renderer + 0x7d74, &mode, 1) && peek(renderer + 0x7678, &mgr, sizeof(mgr))) {
                    mode_on_start = mode;
                    // f[x] = manager + 0x190000 + x: only 0x2a0..0x2ef are read (one read), and the frame state at +0x40.
                    uint8_t f[0x2f0] = {};
                    uint8_t frame_state = 0;
                    if (mgr && peek(mgr + 0x190000 + 0x2a0, f + 0x2a0, 0x50) && peek(mgr + 0x40, &frame_state, 1)) {
                        mgr_state = 1u | (f[0x2c1] & 1u) << 1 | (f[0x2c2] & 1u) << 2 | (f[0x2c8] & 1u) << 3 |
                                    (f[0x2b1] & 1u) << 4 | static_cast<uint32_t>(f[0x2b4]) << 8;
                        // The sizes the generator's passes are dispatched with. Reset (0x104395800) stores its two
                        // size arguments at +0x2b8 / +0x2bc (FinalizeFrameGen 0x1043955d8 zeroes them), Upscale
                        // (0x104395adc) stores +0x2e0..+0x2ec. A run with the mode forced lost the GPU on a pass
                        // whose group count was computed from +0x2b8 / +0x2bc being zero.
                        uint32_t now[7] = {};
                        std::memcpy(&now[0], f + 0x2b8, 8);
                        std::memcpy(&now[2], f + 0x2e0, 16);
                        std::memcpy(&now[6], f + 0x2a4, 4);
                        int32_t hudless = 0;
                        std::memcpy(&hudless, f + 0x2c4, 4);
                        const uint32_t small = static_cast<uint32_t>(f[0x2a8]) | static_cast<uint32_t>(f[0x2b0]) << 8 |
                                               static_cast<uint32_t>(f[0x2b3]) << 16 | static_cast<uint32_t>(f[0x2c0]) << 24;
                        if (std::memcmp(now, last_sizes, sizeof(now)) != 0 || hudless != last_hudless || small != last_small) {
                            std::memcpy(last_sizes, now, sizeof(now));
                            last_hudless = hudless;
                            last_small = small;
                            CYP_LOGI(kTag, "Game frame generation sizes: +0x2b8/+0x2bc (from Reset) %ux%u | +0x2e0/+0x2e4 "
                                     "%ux%u, +0x2e8/+0x2ec %ux%u (from Upscale) | quality %u, flag +0x2a8 %u, upscaler "
                                     "set up %u, upscaler type in use %u, HDR mode %u, HUD-less texture id %d | enabled=%u "
                                     "set up=%u frame state %u",
                                     now[0], now[1], now[2], now[3], now[4], now[5], now[6], small & 0xFFu,
                                     (small >> 8) & 0xFFu, (small >> 16) & 0xFFu, small >> 24, hudless, f[0x2c1] & 1u,
                                     f[0x2b1] & 1u, static_cast<unsigned>(frame_state));
                        }
                    }
                }
            }
            const auto dev = *reinterpret_cast<const uintptr_t*>(base + kDevicePtrOff);
            // fg[x] = the GPU layer's object + x: only 0xe0..0x16f are read, in one read.
            uint8_t fg[0x170] = {};
            if (!dev || !peek(dev + kObjectOff + 0xe0, fg + 0xe0, 0x90)) continue;
            int32_t queued = 0, in_flight = 0;
            float min_duration = 0;
            uintptr_t callback = 0;
            std::memcpy(&queued, fg + 0x10c, 4);
            std::memcpy(&in_flight, fg + 0x114, 4);
            std::memcpy(&min_duration, fg + 0x120, 4);
            std::memcpy(&callback, fg + 0x140, sizeof(callback));
            const uint32_t gpu_state = (fg[0x16b] & 1u) | (fg[0x16a] & 1u) << 1 | (fg[0xe4] & 1u) << 2 |
                                       (fg[0xe5] & 1u) << 3 | (callback != 0 ? 16u : 0u);
            const uint32_t state = gpu_state | mode_on_start << 8 | mgr_state << 16;
            if (state == last) continue;
            last = state;
            CYP_LOGI(kTag, "Game frame generation state: mode at start %u (position in Off/FSR3/MetalFX; the renderer "
                     "wants 2 for FSR 3, ignored with the launcher's FSR 3 FG test) | FSR 3 "
                     "manager %s: enabled=%u, off for now=%u, swapchain replaced=%u, set up=%u, type in use %u | GPU "
                     "layer: enabled=%u, game renders into the generator's textures=%u, switch pending=%u, present "
                     "thread started=%u, dispatch callback %s, frames queued %d, presents in flight %d, minimum time "
                     "per shown frame %.1f ms",
                     mode_on_start, (mgr_state & 1u) ? "exists" : "absent", (mgr_state >> 1) & 1u, (mgr_state >> 2) & 1u,
                     (mgr_state >> 3) & 1u, (mgr_state >> 4) & 1u, mgr_state >> 8, gpu_state & 1u, (gpu_state >> 1) & 1u,
                     (gpu_state >> 2) & 1u, (gpu_state >> 3) & 1u, callback ? "set" : "not set", queued, in_flight,
                     static_cast<double>(min_duration) * 1000.0);
        }
    }).detach();
}

// Mesa's own output into this log, through pipes of ours named as files (/proc/self/fd/N): nothing reaches the disk.
//  - MESA_LOG_FILE (src/util/log.c: fopen(path, "w"), fflush per message; by default Mesa logs only to logcat, which
//    nobody reads): Turnip's TU_DEBUG=perf warnings, driver errors. Label "Driver messages".
//  - MESA_GPU_TRACEFILE with MESA_GPU_TRACES=print (src/util/perf/u_trace.c), only with TU_DEBUG=perf: Turnip's GPU
//    tracepoints, among them end_render_pass with the reason a pass was forced to sysmem / GMEM and why LRZ was
//    disabled (tu_cmd_buffer.cc trace_end_render_pass). They cost a GPU timestamp each. Label "GPU trace".
// A reader thread per pipe groups the lines by kind (digit runs and 0x numbers blanked: one kind per message site and
// argument set) because they repeat for every draw or pass; each new kind is logged once with its first full text
// (up to 300 kinds), and every 10 s a summary lists the 12 kinds seen most often in that window.
void start_mesa_capture(const char* label, const char* file_var) {
    int fds[2];
    if (::pipe2(fds, O_CLOEXEC) != 0) {
        CYP_LOGW(kTag, "%s capture off: pipe2 failed (errno %d)", label, errno);
        return;
    }
#ifdef F_SETPIPE_SZ
    ::fcntl(fds[1], F_SETPIPE_SZ, 1 << 20);  // room for bursts (a full pipe makes the driver wait for the reader)
#endif
    char path[64];
    std::snprintf(path, sizeof(path), "/proc/self/fd/%d", fds[1]);
    ::setenv(file_var, path, 1);
    CYP_LOGI(kTag, "%s capture: %s=%s (Mesa drivers only; summary lines tagged CYP_MESA)", label, file_var, path);
    const int rfd = fds[0];  // fds[1] stays open: Mesa opens it again through the /proc path
    std::thread([rfd, label]() {
        struct Kind {
            uint64_t total = 0, window = 0;
            std::string example;
        };
        std::unordered_map<std::string, Kind> kinds;
        constexpr size_t kMaxKinds = 2000, kLogNewKinds = 300;
        std::string buf;
        char chunk[8192];
        uint64_t window_lines = 0, total_lines = 0;
        auto now_ns = [] {
            return std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::steady_clock::now().time_since_epoch()).count();
        };
        int64_t window_start = now_ns();
        // GPU trace: render passes summed by kind (start_render_pass + end_render_pass of u_trace's print format,
        // "<16-digit GPU ns> <delta>: <tracepoint> name=value, ..."). The kind is what decides the pass's cost on the
        // tiler: size, attachments, loads / stores, GMEM or sysmem and why, LRZ and why not.
        const bool rp_mode = std::strcmp(label, "GPU trace") == 0;
        struct PassKind {
            uint64_t count = 0, draws = 0;
            int64_t gpu_ns = 0;
        };
        std::unordered_map<std::string, PassKind> passes;
        std::string rp_start_key;
        int64_t rp_start_ns = -1;
        uint64_t rp_window_passes = 0;
        int64_t rp_window_ns = 0, rp_window_gmem_ns = 0;
        auto field = [](const std::string& s, const char* name) -> std::string {
            const std::string pat = std::string(name) + "=";
            size_t b = s.find(pat);
            if (b == std::string::npos) return {};
            b += pat.size();
            size_t e = s.find(',', b);
            return s.substr(b, e == std::string::npos ? std::string::npos : e - b);
        };
        auto line_ns = [](const std::string& s) -> int64_t {
            size_t i = 0;
            while (i < s.size() && s[i] == ' ') ++i;
            int64_t v = 0;
            size_t d = 0;
            for (; i < s.size() && std::isdigit(static_cast<unsigned char>(s[i])); ++i, ++d) v = v * 10 + (s[i] - '0');
            return d >= 10 ? v : -1;
        };
        // Returns true when the line was a render pass record (not counted as a message kind).
        auto take_render_pass = [&](const std::string& line) -> bool {
            if (line.find(": start_render_pass ") != std::string::npos) {
                rp_start_ns = line_ns(line);
                rp_start_key = field(line, "width") + "x" + field(line, "height") + " att=" +
                               field(line, "attachment_count") + " depth=" + field(line, "hasDepth") +
                               " clear/load/store B/px=" + field(line, "clearCPP") + "/" + field(line, "loadCPP") + "/" +
                               field(line, "storeCPP") + " ubwc=" + field(line, "ubwc");
                return true;
            }
            if (line.find(": end_render_pass ") == std::string::npos) return false;
            const int64_t end_ns = line_ns(line);
            const bool tiled = field(line, "tiledRender") == "true";
            std::string reason = field(line, "forceRenderModeReason");
            std::string lrz_off = field(line, "lrzDisableReason");
            std::string lrz_w_off = field(line, "lrzWriteDisableReason");
            const std::string key = (rp_start_key.empty() ? std::string("?") : rp_start_key) + " | " +
                                    (tiled ? "GMEM" : "sysmem") + (reason.empty() ? "" : " (" + reason + ")") +
                                    " | LRZ " + field(line, "lrz") +
                                    (lrz_off.empty() ? "" : ", off: " + lrz_off) +
                                    (lrz_w_off.empty() ? "" : ", write off: " + lrz_w_off);
            PassKind& pk = passes.size() < kMaxKinds || passes.count(key) ? passes[key] : passes["(other passes)"];
            ++pk.count;
            pk.draws += std::strtoull(field(line, "drawCount").c_str(), nullptr, 10);
            if (rp_start_ns >= 0 && end_ns > rp_start_ns && end_ns - rp_start_ns < 1'000'000'000LL) {
                pk.gpu_ns += end_ns - rp_start_ns;
                rp_window_ns += end_ns - rp_start_ns;
                if (tiled) rp_window_gmem_ns += end_ns - rp_start_ns;
            }
            ++rp_window_passes;
            rp_start_ns = -1;
            rp_start_key.clear();
            return true;
        };
        for (;;) {
            pollfd p{rfd, POLLIN, 0};
            const int r = ::poll(&p, 1, 1000);
            if (r < 0 && errno != EINTR) break;
            if (r > 0) {
                const ssize_t n = ::read(rfd, chunk, sizeof(chunk));
                if (n < 0 && errno == EINTR) continue;
                if (n <= 0) break;
                buf.append(chunk, static_cast<size_t>(n));
                size_t pos;
                while ((pos = buf.find('\n')) != std::string::npos) {
                    std::string line = buf.substr(0, pos);
                    buf.erase(0, pos + 1);
                    if (line.empty()) continue;
                    ++window_lines;
                    ++total_lines;
                    if (rp_mode && take_render_pass(line)) continue;
                    std::string key;
                    key.reserve(line.size());
                    for (size_t i = 0; i < line.size() && key.size() < 200;) {
                        if (line[i] == '0' && i + 1 < line.size() && (line[i + 1] == 'x' || line[i + 1] == 'X')) {
                            i += 2;
                            while (i < line.size() && std::isxdigit(static_cast<unsigned char>(line[i]))) ++i;
                            key += '#';
                        } else if (std::isdigit(static_cast<unsigned char>(line[i]))) {
                            while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
                            key += '#';
                        } else {
                            key += line[i++];
                        }
                    }
                    if (kinds.size() >= kMaxKinds && kinds.find(key) == kinds.end()) key = "(other kinds)";
                    Kind& k = kinds[key];
                    if (k.total == 0) {
                        k.example = line.substr(0, 400);
                        if (kinds.size() <= kLogNewKinds) {
                            CYP_LOGI("CYP_MESA", "%s, new kind #%zu: %s", label, kinds.size(), k.example.c_str());
                        }
                    }
                    ++k.total;
                    ++k.window;
                }
                if (buf.size() > 65536) buf.clear();  // a line without an end: drop it
            }
            const int64_t t = now_ns();
            if (t - window_start >= 10'000'000'000LL) {
                if (rp_window_passes > 0) {
                    std::vector<std::pair<int64_t, const std::string*>> top;
                    for (auto& [key, pk] : passes) {
                        if (pk.count) top.emplace_back(pk.gpu_ns, &key);
                    }
                    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    const double secs = static_cast<double>(t - window_start) / 1e9;
                    CYP_LOGI("CYP_MESA", "GPU trace %.1fs: %llu render passes, %.1f ms GPU per second in them (%.0f %% "
                             "of it in GMEM passes); pass kinds by GPU time (count, draws, ms per second):", secs,
                             static_cast<unsigned long long>(rp_window_passes),
                             static_cast<double>(rp_window_ns) / 1e6 / secs,
                             rp_window_ns ? 100.0 * static_cast<double>(rp_window_gmem_ns) /
                                                static_cast<double>(rp_window_ns)
                                          : 0.0);
                    for (size_t i = 0; i < top.size() && i < 15; ++i) {
                        const PassKind& pk = passes[*top[i].second];
                        CYP_LOGI("CYP_MESA", "  rp %zu: %llu x, %llu draws, %.2f ms/s | %s", i + 1,
                                 static_cast<unsigned long long>(pk.count), static_cast<unsigned long long>(pk.draws),
                                 static_cast<double>(pk.gpu_ns) / 1e6 / secs, top[i].second->c_str());
                    }
                    for (auto& [key, pk] : passes) pk = PassKind{};
                    rp_window_passes = 0;
                    rp_window_ns = rp_window_gmem_ns = 0;
                }
                if (window_lines > 0) {
                    std::vector<std::pair<uint64_t, const std::string*>> top;
                    for (auto& [key, k] : kinds) {
                        if (k.window) top.emplace_back(k.window, &key);
                    }
                    std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                    CYP_LOGI("CYP_MESA", "%s %.1fs: %llu lines in %zu kinds (%llu lines, %zu kinds since "
                             "start); most frequent:", label, static_cast<double>(t - window_start) / 1e9,
                             static_cast<unsigned long long>(window_lines), top.size(),
                             static_cast<unsigned long long>(total_lines), kinds.size());
                    for (size_t i = 0; i < top.size() && i < 12; ++i) {
                        CYP_LOGI("CYP_MESA", "  %llu x %s", static_cast<unsigned long long>(top[i].first),
                                 kinds[*top[i].second].example.c_str());
                    }
                    for (auto& [key, k] : kinds) k.window = 0;
                }
                window_lines = 0;
                window_start = t;
            }
        }
        CYP_LOGW("CYP_MESA", "%s capture stopped (errno %d)", label, errno);
    }).detach();
}

// The static initializers and main() of the game, run on the game's own stack through cyp_call_on_stack.
struct GameStart {
    loader::DyldRuntime* dyld;
    TrampolinePool* trampolines;
    int (*entry)(int, char**, char**, char**);
    int argc;
    char** argv;
    char** envp;
    char** apple;
    int ret;
};

void run_game_on_stack(void* p) {
    auto* g = static_cast<GameStart*>(p);
    CYP_LOGI(kTag, "Running static initializers...");
    g->dyld->run_all_initializers();
    CYP_LOGI(kTag, "Static initializers completed! Trampoline stubs: %zu", g->trampolines->stub_count());
    gfx::metal::set_startup_stage(gfx::metal::StartupStage::GameStarting);
    CYP_LOGI(kTag, "Calling LC_MAIN entry @ %p (64 MiB stack)...", reinterpret_cast<void*>(g->entry));
    g->ret = g->entry(g->argc, g->argv, g->envp, g->apple);
}

// --- Start-up steps of run_cp2077, in the order it calls them -----------------------------------------------------

// The log file, with stdout / stderr redirected into it. Returns the log folder, which is also kept in
// g_crash_dump_dir for the crash handlers; empty without a log file.
std::string start_logging(const RunnerConfig& cfg) {
    set_min_log_level(cfg.min_log_level);
    if (cfg.log_file_path.empty()) return {};
    const auto slash = cfg.log_file_path.rfind('/');
    if (slash != std::string::npos) {
        ensure_dir(cfg.log_file_path.substr(0, slash));
        const size_t n = std::min(slash, sizeof(g_crash_dump_dir) - 1);
        std::memcpy(g_crash_dump_dir, cfg.log_file_path.data(), n);
        g_crash_dump_dir[n] = '\0';
    }
    if (enable_file_logging(cfg.log_file_path.c_str(), true)) {
        if (cfg.redirect_stdio_to_log && get_log_file_fd() >= 0) {
            dup2(get_log_file_fd(), STDOUT_FILENO);
            dup2(get_log_file_fd(), STDERR_FILENO);
        }
    }
    return std::string(g_crash_dump_dir);
}

#define CYP_STR_IMPL(x) #x
#define CYP_STR(x) CYP_STR_IMPL(x)
#ifdef CYP_BUILD_VERSION_RAW
#define CYP_BUILD_VERSION CYP_STR(CYP_BUILD_VERSION_RAW)
#else
#define CYP_BUILD_VERSION "dev"
#endif

struct GamePaths {
    std::string bundle_dir;
    std::string exe_path;
};

// Logs the start banner. Sets up what the game expects of its process: HOME, TMPDIR, the working directory, the
// macOS paths mapped to Android ones, and the screen it sees.
GamePaths prepare_process(const RunnerConfig& cfg) {
    GamePaths paths;
    paths.bundle_dir = cfg.app_bundle_dir.empty() ? (cfg.game_root + "/Cyberpunk2077.app") : cfg.app_bundle_dir;
    paths.exe_path = cfg.exe_path.empty() ? (paths.bundle_dir + "/Contents/MacOS/Cyberpunk2077") : cfg.exe_path;
    const std::string home_dir = cfg.data_dir + "/home";
    const std::string tmp_dir = cfg.data_dir + "/tmp";
    ensure_dir(cfg.data_dir);
    ensure_dir(home_dir);
    ensure_dir(tmp_dir);

    CYP_LOGI(kTag, "=== CyPort-Android " CYP_BUILD_VERSION " Launching Cyberpunk 2077 ===");
    // Which phone this log comes from (testers run other phones): model, SoC, RAM, Android, cores, CPU features.
    device::log_device_banner();
    CYP_LOGI(kTag, "game_root=%s", cfg.game_root.c_str());
    CYP_LOGI(kTag, "exe_path=%s", paths.exe_path.c_str());
    CYP_LOGI(kTag, "data_dir=%s", cfg.data_dir.c_str());
    CYP_LOGI(kTag, "window=%p (%ux%u), alarm=%us, run_loop_max=%ums", static_cast<void*>(cfg.window), cfg.width,
             cfg.height, cfg.alarm_seconds, cfg.run_loop_max_ms);
    // What archive/ holds as this process lists it (case, counts, names): runs where the game opened only some
    // archives although the launcher's check found them all (log cyport_20261203_162116).
    darwin::log_game_archive_tree(cfg.game_root);

    setenv("HOME", home_dir.c_str(), 1);
    setenv("TMPDIR", tmp_dir.c_str(), 1);
    if (::chdir(cfg.game_root.c_str()) != 0) {
        CYP_LOGW(kTag, "chdir('%s') failed (errno=%d)", cfg.game_root.c_str(), errno);
    }

    darwin::set_path_mappings(cfg.game_root, cfg.data_dir);
    frameworks::set_app_paths(paths.bundle_dir, cfg.data_dir);
    frameworks::set_run_loop_max_ms(cfg.run_loop_max_ms);
    // The game has no UserSettings.json resolution of its own here and renders at the size of the screen it sees
    // (NSScreen / NSWindow / CGDisplay modes); CAMetalLayer drawables start at that size. The launcher's resolution
    // choice arrives as cfg.width x cfg.height (the Android surface is fixed to the same size).
    frameworks::DisplayConfig dc = frameworks::get_display_config();
    dc.width = cfg.width;
    dc.height = cfg.height;
    frameworks::set_display_config(dc);
    CYP_LOGI(kTag, "Render resolution (game screen): %ux%u", dc.width, dc.height);
    return paths;
}

// Markers that switch something outside the Metal layer: autorelease pools, QoS mapping, the GOG shim. Before the
// ObjC runtime and the Darwin layer are registered.
void apply_marker_switches(const MarkerSettings& m) {
    if (m.no_autorelease) objc::set_autorelease_enabled(false);
    if (m.no_qos) darwin_set_qos_mapping_enabled(false);
    if (m.raw_galaxy) darwin_set_game_services_enabled(true);
}

// A/B switches of the runtime audit (launcher debug mode, "Runtime A/B"; docs/runtime-audit.md): set before any game
// thread exists, the device or the ObjC runtime. The Metal layer's go into `mdo`. Logs the "Runtime A/B" line.
void apply_ab_switches(const RunnerConfig& cfg, gfx::metal::MetalDebugOptions& mdo) {
    const uint32_t f = cfg.ab_flags;
    auto bit = [f](uint32_t b) { return (f & b) != 0; };
    mdo.legacy_recording_lock = bit(RunnerConfig::kAbLegacyRecordingLock);
    mdo.legacy_record_paths = bit(RunnerConfig::kAbLegacyRecordPaths);
    mdo.legacy_rwlock = bit(RunnerConfig::kAbLegacyRwlock);
    mdo.legacy_private_mapped = bit(RunnerConfig::kAbLegacyPrivateMapped);  // M2
    darwin::set_legacy_sync(bit(RunnerConfig::kAbLegacyDarwinSync));
    // Thread policy matrix (docs/runtime-audit.md D4, D2, V2): logged by the darwin layer ("Thread policy" line) and by
    // ADPF ("ADPF (P1): ... measure").
    darwin::set_runtime_thread_policy(!bit(RunnerConfig::kAbLegacyRuntimeThreads));
    darwin::set_big_core_affinity(bit(RunnerConfig::kExpBigCoreAffinity));
    darwin::set_staged_yield(bit(RunnerConfig::kExpStagedYield));
    darwin::set_reported_cpu_count(static_cast<int>(RunnerConfig::exp_cpu_count(f)));
    gfx::vk::perf_hint::set_legacy_measure(bit(RunnerConfig::kAbLegacyAdpfMeasure));
    audio::set_legacy_spatial_output(bit(RunnerConfig::kAbLegacySpatialAudio));  // O2
    // R11: device-level entry points from vkGetDeviceProcAddr (old = loader trampolines); read when the device is made.
    gfx::vk::set_device_dispatch(!bit(RunnerConfig::kAbLegacyVkDispatch));
    // O4/O10: the old ObjC paths; read when the ObjC runtime is registered.
    objc::set_legacy_paths(bit(RunnerConfig::kAbLegacyObjc));
    // M1/M3 (old = own allocations + P10) is set on the VkContext in init_vulkan.

    auto old_new = [&bit](uint32_t b) { return bit(b) ? "OLD" : "new"; };
    auto on_off = [&bit](uint32_t b) { return bit(b) ? "ON" : "off"; };
    const uint32_t cpus = RunnerConfig::exp_cpu_count(f);
    char cpu_text[24];
    if (cpus != 0) {
        std::snprintf(cpu_text, sizeof(cpu_text), "%u", cpus);
    } else {
        std::snprintf(cpu_text, sizeof(cpu_text), "system");
    }
    CYP_LOGI("CYP_RUN", "Runtime A/B (launcher debug mode, flags 0x%x): recording lock %s, its shared mode %s "
             "(rwlock = OLD), Darwin semaphores and os_unfair_lock %s, recording paths %s, ObjC paths %s, "
             "ADPF measure %s, runtime thread priority %s, audio output %s, Vulkan dispatch %s, Private "
             "buffers %s, memory allocation %s, shader module identifiers %s | experiments: "
             "big-core affinity %s, staged sched_yield %s, robustImageAccess off %s, 8 GB phone simulation %s, "
             "CPU count told to the game %s",
             f, old_new(RunnerConfig::kAbLegacyRecordingLock), old_new(RunnerConfig::kAbLegacyRwlock),
             old_new(RunnerConfig::kAbLegacyDarwinSync), old_new(RunnerConfig::kAbLegacyRecordPaths),
             old_new(RunnerConfig::kAbLegacyObjc), old_new(RunnerConfig::kAbLegacyAdpfMeasure),
             old_new(RunnerConfig::kAbLegacyRuntimeThreads), old_new(RunnerConfig::kAbLegacySpatialAudio),
             old_new(RunnerConfig::kAbLegacyVkDispatch), old_new(RunnerConfig::kAbLegacyPrivateMapped),
             old_new(RunnerConfig::kAbLegacyAllocation), old_new(RunnerConfig::kAbLegacyModuleIds),
             on_off(RunnerConfig::kExpBigCoreAffinity),
             on_off(RunnerConfig::kExpStagedYield),
             on_off(RunnerConfig::kExpNoRobustImage), on_off(RunnerConfig::kExpRam8Gb), cpu_text);
}

// Options of the Metal layer: shader dump folder, launcher switches, A/B switches, markers, the RelaxedPrecision
// experiment and the shader / pipeline cache folders.
void configure_metal(const RunnerConfig& cfg, const MarkerSettings& m) {
    gfx::metal::MetalDebugOptions mdo;
    mdo.dump_dir = cfg.shader_dump_dir;
    if (mdo.dump_dir.empty() && !cfg.log_file_path.empty()) {
        std::string stem = cfg.log_file_path;
        if (stem.size() > 4 && stem.compare(stem.size() - 4, 4, ".log") == 0) stem.resize(stem.size() - 4);
        mdo.dump_dir = stem + "_shaders";
    }
    mdo.dump_all_fallback_air = cfg.shader_debug;
    mdo.swap_fullscreen_debug_vs = cfg.shader_debug;
    mdo.perf_diagnostics = cfg.perf_diagnostics;
    apply_ab_switches(cfg, mdo);

    mdo.gpu_breadcrumbs = cfg.gpu_breadcrumbs || m.breadcrumbs_next_run;
    CYP_LOGI(kTag, "GPU breadcrumbs: %s", cfg.gpu_breadcrumbs ? "forensic, every run (launcher Debug switch; slower)"
                                          : m.breadcrumbs_next_run
                                              ? "forensic, this run only (the previous run lost the GPU device; slower)"
                                              : "off (timestamps in 1 of 8 frames; launcher Debug -> \"GPU breadcrumbs\" "
                                                "for DEVICE_LOST hunting)");
    mdo.gbuffer_null_fs = m.gbuffer_null_fs;
    mdo.gbuffer_null_vs = m.gbuffer_null_vs;
    mdo.heap_placement = m.heap_placement;
    mdo.heap_aliasing = m.heap_aliasing;
    // docs/memory-8gb.md: below 10 GiB of game memory (an 8 GB phone on Auto, the 8/6/4 GB settings, the 8 GB phone
    // simulation) MTLHeap placement + aliasing is on by default: -85..-170 MiB in the world, -343 MiB in the menu
    // (log 140155). Known risk: one short black flash on a wall in that run, not explained (docs/workarounds.md).
    if (!m.heap_placement && !m.heap_placement_off && membudget::compute().low_memory_mode) {
        mdo.heap_placement = true;
        mdo.heap_aliasing = true;
        mdo.heap_small_blocks = true;
        CYP_LOGI(kTag, "Low-memory mode: MTLHeap placement + aliasing on, 16 MiB heap blocks (marker "
                 "cyport_heap_placement with \"off\" turns it off)");
    }
    mdo.texture_pool = m.texture_pool;
    mdo.shader_modules_on_disk = m.shader_modules_on_disk;
    mdo.async_render_pso = m.async_render_pso;
    mdo.pipeline_library = m.pipeline_library;
    mdo.compute_precompile = m.compute_precompile;
    mdo.sync_test_sites = m.sync_test_sites;
    mdo.sync_test_serial = m.sync_test_serial;
    mdo.args_ring_delay = m.args_ring_delay;
    mdo.split_indexed_draws = m.split_indexed_draws;  // logged by the Metal layer once the GPU is known
    mdo.split_indexed_threshold = m.split_indexed_threshold;
    mdo.mali_draw_records = m.mali_draw_records;  // ARM Mali only (ensure_bindless_infra)
    // The launcher's Debug A/B switch does the same as the marker file (default 16 presents); the file's N wins.
    if (mdo.args_ring_delay == 0 && (cfg.ab_flags & RunnerConfig::kExpArgsRingDelay) != 0) {
        mdo.args_ring_delay = 16;
        CYP_LOGW(kTag, "Args ring delay: chunks stay idle %u presents before reuse (launcher A/B switch)",
                 mdo.args_ring_delay);
    }
    mdo.depth_clamp = m.depth_clamp;
    mdo.force_shader_quirks = m.shader_quirks;
    gfx::metal::set_relaxed_precision(m.relaxed_precision, m.relaxed_shaders.c_str());
    CYP_LOGI("CYP_RUN", "MetalFX Frame Interpolation is reported as supported; the generator is a launcher / in-game "
             "setting (\"Game frame generation\" lines), every generator interpolates");

    // SPIR-V modules and the VkPipelineCache share one versioned folder
    // (<data_dir>/shader_cache/v<kShaderCacheVersion>/); see metal_shaders.hpp.
    const std::string cache_dir = gfx::metal::init_shader_disk_cache(
        cfg.data_dir + "/shader_cache", cfg.vk_driver_lib.empty() ? std::string("system") : cfg.vk_driver_lib);
    if (!cache_dir.empty()) {
        // IR3_SHADER_DEBUG changes the code ir3 generates, but nothing guarantees it is part of Turnip's pipeline
        // cache key: a cache filled without the flag would hand back the old binaries and hide its effect.
        std::string suffix;
        for (char c : cfg.ir3_shader_debug) {
            const bool alnum = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9');
            suffix.push_back(alnum ? c : '-');
        }
        mdo.pipeline_cache_path = cache_dir + (suffix.empty() ? "/vk_pipeline_cache.bin"
                                                              : "/vk_pipeline_cache_ir3-" + suffix + ".bin");
    }
    // Version independent (init_shader_disk_cache only prunes v<N> folders): survives translator bumps.
    mdo.pso_library_dir = cfg.data_dir + "/shader_cache/pso_library";
    ::unlink((cfg.data_dir + "/vk_pipeline_cache.bin").c_str());  // pre-versioning location
    gfx::metal::set_debug_options(mdo);
}

// The Vulkan driver and what it reads when it loads: GPU turbo, Mesa's log capture, TU_DEBUG (sysmem on Turnip),
// GPU traces, TU_AUTOTUNE_ALGO, IR3_SHADER_DEBUG. Before the driver library is loaded.
gfx::vk::VkDriverConfig configure_driver(const RunnerConfig& cfg, const MarkerSettings& m) {
    // KEEP AWAKE of a killed earlier run is still in force unless this run wants it again.
    if (cfg.gpu_turbo != gfx::vk::kGpuTurboKeepAwake) gfx::vk::reset_stale_gpu_power();
    if (cfg.gpu_turbo != gfx::vk::kGpuTurboOff) gfx::vk::set_gpu_turbo(cfg.gpu_turbo);
    gfx::vk::VkDriverConfig vk_driver;
    vk_driver.driver_dir = cfg.vk_driver_dir;
    vk_driver.driver_lib = cfg.vk_driver_lib;
    // Before the driver library is loaded (Mesa reads these on its first message / first traced command buffer).
    ::setenv("MESA_LOG", "file", 1);  // file only: not into logcat as well
    start_mesa_capture("Driver messages", "MESA_LOG_FILE");
    bool tu_perf = false;  // the flag "perf" itself ("perfc" / "perfcraw" are counters)
    bool tu_mode = false;  // "gmem" / "sysmem": the user picked how Turnip renders passes
    for (size_t b = 0; b <= cfg.tu_debug.size();) {
        size_t e = cfg.tu_debug.find_first_of(",: ", b);
        if (e == std::string::npos) e = cfg.tu_debug.size();
        tu_perf = tu_perf || cfg.tu_debug.compare(b, e - b, "perf") == 0;
        tu_mode = tu_mode || cfg.tu_debug.compare(b, e - b, "gmem") == 0 ||
                  cfg.tu_debug.compare(b, e - b, "sysmem") == 0;
        b = e + 1;
    }
    // Turnip draws a render pass either straight into memory (sysmem) or tile by tile in on-chip memory (GMEM), chosen
    // per pass. On Mesa_Turnip_v27.0.0-20261123-A8xx some GMEM passes (depth-only clear + store, e.g. 1024x1024 D16)
    // leave wrong content for single frames: distant buildings, the banner and palms at the Dogtown border go dark /
    // dotted as if in shadow, more often at higher frame rates; Qualcomm's driver is clean. TU_DEBUG=sysmem alone
    // removes it (user, 2026-11-27); none of our passes does anything GMEM-only (no vertex-shader side effects, no
    // layered rendering, full render area; docs/workarounds.md). sysmem costs no frame time here: render passes were
    // ~3 ms faster with it (docs/optimization-audit-2.md, 0.1.142). So a Turnip run gets "sysmem" unless TU_DEBUG already
    // names gmem / sysmem or the marker file cyport_turnip_gmem (next to the game folder) gives the choice back to
    // Turnip, e.g. to retest a newer driver. The driver is recognised by its folder / library name like the launcher
    // does (DriverStore.isMesa); TU_DEBUG is ignored by other drivers anyway.
    std::string tu_debug = cfg.tu_debug;
    {
        std::string drv = cfg.vk_driver_dir + "/" + cfg.vk_driver_lib;
        for (char& c : drv) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        const bool turnip = !cfg.vk_driver_lib.empty() &&
                            (drv.find("freedreno") != std::string::npos || drv.find("turnip") != std::string::npos);
        if (turnip && !tu_mode) {
            if (m.turnip_gmem || (cfg.ab_flags & RunnerConfig::kExpTurnipAuto) != 0) {
                CYP_LOGW(kTag, "Turnip picks GMEM or sysmem per render pass itself (%s; single-frame dark objects in "
                         "GMEM on v27 A8xx, docs/workarounds.md)",
                         m.turnip_gmem ? "marker cyport_turnip_gmem" : "launcher A/B switch");
            } else {
                tu_debug += tu_debug.empty() ? "sysmem" : ",sysmem";
                CYP_LOGI(kTag, "Turnip: render passes in sysmem (TU_DEBUG +sysmem): its GMEM path leaves single-frame "
                         "dark objects on v27 A8xx; the marker cyport_turnip_gmem turns this off");
            }
        }
    }
    if (tu_perf) {
        ::setenv("MESA_GPU_TRACES", "print", 1);
        // Only the render pass tracepoints (u_trace toggle of tu_tracepoints.py, env TU_GPU_TRACEPOINT): with all of
        // them on, log 154338 got 24 000 records a second (every draw IB, copy, clear, dispatch), which loaded the CPU
        // enough to halve the frame rate. Mesa parses the value with parse_enable_string (util/u_debug.c) on top of
        // the defaults: a plain name only ADDS a tracepoint, so 0.1.173's "render_pass" still traced everything (log
        // 184010: 48 000 lines a second). "-all" clears the defaults first.
        ::setenv("TU_GPU_TRACEPOINT", "-all,render_pass", 1);
        start_mesa_capture("GPU trace", "MESA_GPU_TRACEFILE");
    }
    if (!m.vk_validation.empty()) {
        ::setenv("CYPORT_VK_VALIDATION", m.vk_validation.c_str(), 1);  // read by VkContext::create_instance
    }
    if (!tu_debug.empty()) {
        ::setenv("TU_DEBUG", tu_debug.c_str(), 1);
        CYP_LOGI(kTag, "TU_DEBUG=%s (read only by Mesa Turnip drivers)", tu_debug.c_str());
    }
    if (!cfg.tu_autotune_algo.empty()) {
        // Read once by tu_autotune::get_env_config() when the first device is created; unknown values make
        // Turnip warn and keep its default.
        ::setenv("TU_AUTOTUNE_ALGO", cfg.tu_autotune_algo.c_str(), 1);
        CYP_LOGI(kTag, "TU_AUTOTUNE_ALGO=%s (read only by Mesa Turnip drivers)", cfg.tu_autotune_algo.c_str());
    }
    if (!cfg.ir3_shader_debug.empty()) {
        // Read once when the ir3 compiler is created (first device); unknown flag names are ignored by Mesa.
        // "nopreamble" keeps uniform loads / guards in the shader body instead of the once-per-draw preamble
        // (test of the per-draw cost of the G-buffer, docs/performance.md 0.1.90). Check "pic=" in the driver stats.
        ::setenv("IR3_SHADER_DEBUG", cfg.ir3_shader_debug.c_str(), 1);
        CYP_LOGI(kTag, "IR3_SHADER_DEBUG=%s (read only by Mesa Turnip drivers; own vk_pipeline_cache_ir3-*.bin)",
                 cfg.ir3_shader_debug.c_str());
    }
    CYP_LOGI(kTag, "Vulkan driver: %s", vk_driver.driver_lib.empty()
                                            ? "system"
                                            : (vk_driver.driver_dir + "/" + vk_driver.driver_lib).c_str());
    return vk_driver;
}

// Frame generation: values first (the present path reads them), then the library (LSFG's shader translation starts
// there). The PSO compile run presents nothing. Without the player's Lossless.dll frame generation is unavailable in
// the run (the launcher and the in-game panel say so).
void configure_frame_generation(const RunnerConfig& cfg) {
    gfx::framegen::set_live(cfg.frame_gen, cfg.fg_flow_percent, cfg.fg_performance);
    gfx::framegen::Config fgc;
    if (!cfg.pso_warmup_only) fgc.dll_path = cfg.lsfg_dll;
    fgc.display_hz = cfg.display_hz;
    gfx::framegen::configure(fgc);
}

// Creates the Vulkan device and the swapchain on the window.
bool init_vulkan(const RunnerConfig& cfg, const MarkerSettings& m, const gfx::vk::VkDriverConfig& vk_driver,
                 gfx::vk::VkContext& vk_ctx) {
    // Ray tracing: requested from every driver (0.1.199, user's decision): no self-test, no driver exclusions. The
    // device gets ray query wherever the driver exposes the extensions and features (VkContext::init logs "Ray query:
    // ... enabled="), and whether the game traces is its own graphics setting, left to the player. Known risk: Turnip
    // v27.0.0-20261123-A8xx hangs in its sort when the game builds large structures (measured 2026-11-25,
    // docs/workarounds.md item 23).
    const bool ray_query_requested = !cfg.pso_warmup_only;
    if (ray_query_requested) {
        CYP_LOGI(kTag, "Ray tracing: requested from the driver unconditionally (no self-test); the game's setting decides");
    }
    // Two or three presents per game frame, each image held until the display took it.
    if (gfx::framegen::armed()) vk_ctx.set_extra_swapchain_images(2);
    vk_ctx.set_ray_query_requested(ray_query_requested);
    vk_ctx.set_mali_ray_query(m.mali_rt);  // ARM Mali: ray query stays off without cyport_mali_rt (VkContext::init)
    vk_ctx.set_prerotate(m.prerotate);
    vk_ctx.set_present_unlocked(gfx::metal::present_unlocked_requested());  // in-game setting, sent before the start
    // docs/runtime-audit.md M1/M3: buffers and images in the GPU allocator's blocks (A/B bit: own allocations + P10).
    vk_ctx.set_suballocation((cfg.ab_flags & RunnerConfig::kAbLegacyAllocation) == 0);
    // DXVK / vkd3d-proton review item 1: pipelines named by module identifier (A/B bit: always from SPIR-V).
    vk_ctx.set_module_identifiers_requested((cfg.ab_flags & RunnerConfig::kAbLegacyModuleIds) == 0);
    vk_ctx.set_robust_image_off((cfg.ab_flags & RunnerConfig::kExpNoRobustImage) != 0);
    if (!vk_ctx.init(cfg.window, cfg.width, cfg.height, &vk_driver)) {
        CYP_LOGE(kTag, "VkContext init failed (window=%p)", static_cast<void*>(cfg.window));
        return false;
    }
    return true;
}

// Host implementations of what the game imports: Darwin libc, libc++, the ObjC runtime, frameworks, audio, Metal.
void register_host_symbols(loader::SymbolResolver& resolver, loader::DyldRuntime& dyld, const std::string& exe_path,
                           gfx::vk::VkContext& vk_ctx) {
    darwin::register_darwin_symbols(resolver, &dyld, exe_path.c_str());
    darwin::register_libcxx_symbols(resolver);
    objc::register_objc_runtime(resolver);
    frameworks::register_framework_shims(resolver);
    frameworks::register_extended_framework_shims(resolver);
    audio::register_audio_shims(resolver);
    gfx::metal::register_metal_framework(resolver, &vk_ctx);
}

// Pipelines recorded by earlier runs go into the VkPipelineCache before the game starts: the game's own
// vkCreate*Pipelines calls then hit the cache instead of stalling its render thread. Returns true when the run ends
// here (the launcher's "compile PSO" run).
bool warm_up_pso_library(const RunnerConfig& cfg) {
    if (!cfg.pso_warmup && !cfg.pso_warmup_only) {
        CYP_LOGI(kTag, "PSO warm-up off (launcher): missing pipelines compile when the game first uses them");
    }
    // The fault handlers go in before the warm-up: a driver whose shader compiler faults on a recorded pipeline
    // (Qualcomm's libllvm-qgl.so did, 0.1.106) otherwise dies without the "pipelines in flight" report and the
    // SPIR-V dump that name the pipeline. The launcher's test timer is armed later, where the game starts.
    install_crash_handlers(0);
    const gfx::metal::PipelineWarmupResult warm =
        (cfg.pso_warmup || cfg.pso_warmup_only) ? gfx::metal::warm_up_pipelines() : gfx::metal::PipelineWarmupResult{};
    if (!cfg.pso_warmup_only) return false;
    CYP_LOGI(kTag, "PSO warm-up only: %u recorded, %u built now, %u failed, %u skipped (%.1f s). Game not started.",
             warm.recorded, warm.built, warm.failed, warm.skipped, warm.seconds);
    if (warm.recorded == 0) {
        CYP_LOGW(kTag, "The PSO library is empty: it is filled while the game runs. Play once, then compile.");
    }
    return true;
}

// Every import without a host implementation is logged when it is bound (once per symbol), not only when it is
// called: data symbols (class refs, constants such as AVFoundation keys) are read, never called, so a call-only log
// missed them. They get a trampoline address, which is wrong data for them.
void log_unresolved_imports(loader::SymbolResolver& resolver, TrampolinePool& trampolines) {
    resolver.set_unresolved_handler([&trampolines](const std::string& lib, const std::string& sym) -> void* {
        static std::mutex s_mtx;
        static std::unordered_set<std::string> s_seen;
        bool first = false;
        {
            std::lock_guard lock(s_mtx);
            first = s_seen.insert(lib + "|" + sym).second;
        }
        if (first) {
            // C++ typeinfo/vtables/VTT (__ZTI/__ZTV/__ZTT/__ZTS), facet ids (...2idE), ObjC classes and Apple
            // constants (kFoo, FooKey, FooNotification, GCProductCategory...) are data, not functions.
            auto starts = [&](const char* p) { return sym.rfind(p, 0) == 0; };
            const bool data_like = starts("_OBJC_CLASS_$_") || starts("_OBJC_METACLASS_$_") || starts("__ZTI") ||
                                   starts("__ZTV") || starts("__ZTT") || starts("__ZTS") ||
                                   sym.find("2idE") != std::string::npos ||
                                   (sym.size() > 2 && sym[1] == 'k' && std::isupper(static_cast<unsigned char>(sym[2]))) ||
                                   sym.find("Key") != std::string::npos || sym.find("Notification") != std::string::npos ||
                                   starts("_GCProductCategory");
            if (data_like) {
                CYP_LOGW(kTag, "UNRESOLVED import (data/class, bound to a stub address) [%s] %s", lib.c_str(),
                         sym.c_str());
            } else {
                CYP_LOGI(kTag, "UNRESOLVED import [%s] %s", lib.c_str(), sym.c_str());
            }
        }
        return trampolines.allocate_stub(lib, sym);
    });
}

// Launcher A/B experiment "Simulate an 8 GB phone" (kExpRam8Gb), for memory tests on a phone with more RAM:
//  - the RAM above an 8 GB phone's (MemTotal ~7.4 GiB) is taken as Vulkan device memory, every page written, and kept
//    for the life of the process. GPU memory on this SoC is ordinary RAM that cannot be swapped, so the system then
//    has about the memory an 8 GB phone has, and the low-memory killer weighs this process with it;
//  - when "Memory for the game" is Auto, the game is told 7.4 GiB: the budgets an 8 GB phone gets on Auto.
constexpr uint64_t kSim8GbPhoneBytes = 7580ULL << 20;  // MemTotal of an 8 GB phone, roughly
int64_t mono_now_ns_runner() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
void simulate_8gb_phone(gfx::vk::VkContext& vk_ctx) {
    struct sysinfo si{};
    const uint64_t total = sysinfo(&si) == 0 ? static_cast<uint64_t>(si.totalram) * si.mem_unit : 0;
    if (total <= kSim8GbPhoneBytes + (256ULL << 20)) {
        CYP_LOGI(kTag, "8 GB phone simulation: this device has %llu MiB, no balloon needed",
                 static_cast<unsigned long long>(total >> 20));
        return;
    }
    // Not simply total - 7.4 GiB: a 12 GB phone keeps far more in memory besides the game (log 182222: ~4.2 GiB of
    // system, other apps and kernel against ~2.5-3 GiB on an 8 GB phone), so that balloon left the game ~1 GiB less than
    // an 8 GB phone gives it. The balloon now leaves what an 8 GB phone typically has available when a game starts
    // (MemAvailable ~3.3 GiB), and never more than the RAM difference.
    constexpr uint64_t kSim8GbAvailableBytes = 3300ULL << 20;
    uint64_t avail = 0;
    if (FILE* mf = std::fopen("/proc/meminfo", "re")) {
        char line[128];
        while (std::fgets(line, sizeof(line), mf)) {
            unsigned long long kb = 0;
            if (std::sscanf(line, "MemAvailable: %llu kB", &kb) == 1) {
                avail = kb << 10;
                break;
            }
        }
        std::fclose(mf);
    }
    uint64_t want = total - kSim8GbPhoneBytes;
    if (avail > kSim8GbAvailableBytes) want = std::min(want, avail - kSim8GbAvailableBytes);
    else want = 0;
    CYP_LOGI(kTag, "8 GB phone simulation: MemAvailable now %llu MiB, balloon %llu MiB (leaves ~%llu MiB, an 8 GB "
             "phone's usual), at most the RAM difference %llu MiB",
             static_cast<unsigned long long>(avail >> 20), static_cast<unsigned long long>(want >> 20),
             static_cast<unsigned long long>(kSim8GbAvailableBytes >> 20),
             static_cast<unsigned long long>((total - kSim8GbPhoneBytes) >> 20));
    constexpr VkDeviceSize kChunk = 256ULL << 20;
    VkDevice dev = vk_ctx.device();
    const uint32_t type = vk_ctx.find_memory_type(
        ~0u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    const int64_t t0 = mono_now_ns_runner();
    uint64_t got = 0;
    const long page = sysconf(_SC_PAGESIZE) > 0 ? sysconf(_SC_PAGESIZE) : 4096;
    while (type != UINT32_MAX && got < want) {
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize = std::min<VkDeviceSize>(kChunk, want - got);
        ai.memoryTypeIndex = type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        if (vkAllocateMemory(dev, &ai, nullptr, &mem) != VK_SUCCESS) break;
        void* p = nullptr;
        if (vkMapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, &p) == VK_SUCCESS && p) {
            // Written, not left to the driver: memory it might commit on first touch is committed now. Kept mapped.
            auto* bytes = static_cast<volatile uint8_t*>(p);
            for (VkDeviceSize o = 0; o < ai.allocationSize; o += static_cast<VkDeviceSize>(page)) bytes[o] = 0xA5;
        }
        got += ai.allocationSize;  // never freed: the process keeps it to its end
    }
    CYP_LOGI(kTag, "8 GB phone simulation: device %llu MiB, %llu of %llu MiB taken as GPU memory in %.0f ms%s; the "
             "game is told %llu MiB",
             static_cast<unsigned long long>(total >> 20), static_cast<unsigned long long>(got >> 20),
             static_cast<unsigned long long>(want >> 20), static_cast<double>(mono_now_ns_runner() - t0) / 1e6,
             type == UINT32_MAX ? " (no host-visible device-local memory type)" : "",
             static_cast<unsigned long long>(darwin_reported_memory_override() >> 20));
}

// Loads the game executable and applies everything that works on its image (verified patches, the audio mode, ObjC
// metadata, config variables, the frame generation state log). Null when it cannot be loaded.
loader::LoadedImage* load_game_image(const std::string& exe_path, loader::DyldRuntime& dyld,
                                     const gfx::vk::VkContext& vk_ctx, const MarkerSettings& m) {
    CYP_LOGI(kTag, "Loading Mach-O images...");
    gfx::metal::set_startup_stage(gfx::metal::StartupStage::LoadingGame);
    std::string err;
    auto* main_img = dyld.load_image(exe_path.c_str(), err, false);
    if (!main_img) {
        CYP_LOGE(kTag, "FAIL load_image: %s", err.c_str());
        return nullptr;
    }
    apply_cp2077_patches(main_img, vk_ctx.supports_ray_query());
    // The launcher's "Memory for the game" as budgets (cp2077_memory_budget.hpp): the texture floor is a code patch,
    // before the entry point; the rest is a config variable, applied once the game registers it.
    const membudget::Budget mem_budget = membudget::compute();
    const bool mip_floor_ok = apply_texture_mip_floor(main_img, mem_budget.texture_mip_floor);
    // docs/runtime-audit.md O2: Wwise renders stereo instead of 36-channel ambisonics (verified one-word patch of its
    // spatial gate; A/B bit "old spatial audio" leaves the binary as it is). Before the entry point.
    audio::apply_output_mode(*main_img);
    objc::register_macho_objc_metadata(*main_img);
    // In-game graphics presets: the game's config variables are found in this image (build checked there).
    cvars::attach(static_cast<uintptr_t>(main_img->base), main_img->span_size, m.cvar_commands.c_str());
    membudget::apply(mem_budget, mip_floor_ok);
    start_frame_generation_state_log(main_img);
    return main_img;
}

// Runs the game's static initializers (17 632) and main() on a 64 MiB stack of their own: the Java thread that calls
// in has about 1 MiB, the main thread on macOS 8 MiB. False when the stack cannot be mapped; else `ret` = main()'s.
// argv: the executable, then the lines of <log dir>/cyport_game_args.txt (MarkerSettings::game_args). The game's
// red::CommandLine (built in main from argv[1..]) takes "-key", "-key=value", "-key:value" or "-key" followed by a
// value argument; e.g. -meshQualityLevel=Console_XboxSeriesS (Config::MeshQualityLevel: Default / Console /
// Console_XboxSeriesS), -texQualityLevel=..., -renderPreset=...
bool run_game(loader::LoadedImage* main_img, const std::string& exe_path, const MarkerSettings& m,
              loader::DyldRuntime& dyld, TrampolinePool& trampolines, int& ret) {
    auto* entry = reinterpret_cast<int (*)(int, char**, char**, char**)>(main_img->entry_point());
    const size_t stack_sz = 64ULL * 1024 * 1024;
    void* stack_mem = mmap(nullptr, stack_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stack_mem == MAP_FAILED) {
        CYP_LOGE(kTag, "Failed to mmap 64 MiB stack");
        return false;
    }
    const size_t stack_pg = static_cast<size_t>(getpagesize());
    mprotect(stack_mem, stack_pg, PROT_NONE);
    const uintptr_t stack_top = (reinterpret_cast<uintptr_t>(stack_mem) + stack_sz) & ~0xFULL;

    std::string exe_copy = exe_path;
    std::vector<std::string> args = m.game_args;
    std::vector<char*> game_argv;
    game_argv.push_back(exe_copy.data());
    for (std::string& a : args) game_argv.push_back(a.data());
    game_argv.push_back(nullptr);
    const int game_argc = static_cast<int>(game_argv.size()) - 1;
    char* envp[] = {nullptr};
    char* apple[] = {exe_copy.data(), nullptr};

    GameStart start{&dyld, &trampolines, entry, game_argc, game_argv.data(), envp, apple, -1};
    cyp_call_on_stack(&start, &run_game_on_stack, reinterpret_cast<void*>(stack_top));
    ret = start.ret;
    return true;
}

}  // namespace

int run_cp2077(const RunnerConfig& cfg) {
    const std::string log_dir = start_logging(cfg);
    const GamePaths paths = prepare_process(cfg);
    prepare_fsr3_upscaler_option(cfg);
    const MarkerSettings markers = read_marker_settings(cfg.game_root, log_dir);
    apply_marker_switches(markers);
    // 8 GB phone simulation: the game is told an 8 GB phone's RAM (when the setting is Auto) before anything sizes
    // itself from it (configure_metal's low-memory defaults, the memory budget); the balloon comes after Vulkan.
    if ((cfg.ab_flags & RunnerConfig::kExpRam8Gb) && darwin_reported_memory_override() == 0) {
        darwin_set_reported_memory(kSim8GbPhoneBytes);
    }
    configure_metal(cfg, markers);
    const gfx::vk::VkDriverConfig vk_driver = configure_driver(cfg, markers);
    configure_frame_generation(cfg);

    // The game's world: the Vulkan context the Metal runtime draws with, the loaded images, their stubs and the
    // symbol tables. Until the game's main() runs it is torn down with this function (start-up failures, the PSO
    // warm-up). Once main() ran it is kept for the rest of the process, like a Darwin process keeps its executable and
    // frameworks until it ends: code of the game still runs after main() returns (thread-local destructors of the
    // game when this thread exits, threads of the game parked in its code) and must find it mapped (friend's log
    // 2026-12-02: SIGSEGV at a game-code PC from the TLV destructors once the image had been unmapped).
    struct GameWorld {
        gfx::vk::VkContext vk_ctx;
        TrampolinePool trampolines;
        loader::SymbolResolver resolver;
        loader::DyldRuntime dyld{resolver};
    };
    auto world = std::make_unique<GameWorld>();
    gfx::vk::VkContext& vk_ctx = world->vk_ctx;
    if (!init_vulkan(cfg, markers, vk_driver, vk_ctx)) return 1;

    TrampolinePool& trampolines = world->trampolines;
    loader::SymbolResolver& resolver = world->resolver;
    loader::DyldRuntime& dyld = world->dyld;
    g_dyld_for_crash = &dyld;
    // When the world ends with this function, a late crash report must not read it.
    struct ClearDyld {
        const std::unique_ptr<GameWorld>& world;
        ~ClearDyld() {
            if (world) g_dyld_for_crash = nullptr;
        }
    } clear_dyld{world};
    // Stubs bound into an image become executable before its initializers run (TrampolinePool::seal).
    dyld.set_before_initializers_hook([&trampolines] { trampolines.seal(); });
    register_host_symbols(resolver, dyld, paths.exe_path, vk_ctx);
    if (warm_up_pso_library(cfg)) return 0;
    if (!markers.no_shader_pretranslate) {
        // After the warm-up (which needs the cores) and in parallel with the game's start: every shader of the game's
        // two shader caches goes into the SPIR-V cache, once per cache variant.
        gfx::metal::start_shader_pretranslation({cfg.game_root + "/engine/staticshadermetal_final.cache",
                                                 cfg.game_root + "/engine/shadermetal_final.cache"});
    }

    if (cfg.ab_flags & RunnerConfig::kExpRam8Gb) simulate_8gb_phone(vk_ctx);
    log_unresolved_imports(resolver, trampolines);
    resolver.set_export_interceptor(&bink_trace_intercept);
    install_crash_handlers(cfg.alarm_seconds);
    start_stall_sampler();

    loader::LoadedImage* main_img = load_game_image(paths.exe_path, dyld, vk_ctx, markers);
    if (!main_img) return 1;
    int ret = -1;
    if (!run_game(main_img, paths.exe_path, markers, dyld, trampolines, ret)) return 1;

    CYP_LOGI(kTag, "Game main() returned %d (trampoline stubs: %zu); the game's images, stubs and the Vulkan context "
             "stay until the process ends", ret, trampolines.stub_count());
    // Deliberately never freed: see GameWorld above. The launcher ends the process right after this returns.
    (void)world.release();
    gfx::metal::shutdown_flush();  // pipeline cache + log
    gfx::vk::restore_gpu_power();
    std::fflush(stdout);
    std::fflush(stderr);
    return ret;
}

}  // namespace cyport::game
