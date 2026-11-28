#include "cp2077_runner.hpp"
#include "bink_trace.hpp"
#include "cp2077_cvars.hpp"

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
#include <mutex>
#include <poll.h>
#include <string>
#include <unordered_map>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <ucontext.h>
#include <unistd.h>
#include <unordered_set>
#include <vector>

#include "../audio/audio_shim.hpp"
#include "../core/logger.hpp"
#include "../core/trampoline_pool.hpp"
#include "../darwin/darwin_abi.hpp"
#include "../darwin/darwin_crt.hpp"
#include "../darwin/libcxx_bridge.hpp"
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

extern "C" void darwin_set_qos_mapping_enabled(bool enabled);  // darwin_threads.cpp
extern "C" void darwin_set_game_services_enabled(bool enabled);  // darwin_sysctl_env.cpp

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

void describe_addr(uintptr_t addr, const char* prefix) {
    char buf[512];
    if (g_dyld_for_crash) {
        for (uint32_t i = 0; i < g_dyld_for_crash->image_count(); ++i) {
            uintptr_t base = reinterpret_cast<uintptr_t>(g_dyld_for_crash->image_header(i));
            size_t span = g_dyld_for_crash->image_span(i);
            if (span > 0 && addr >= base && addr < base + span) {
                const char* img_name = g_dyld_for_crash->image_name(i);
                uintptr_t img_off = addr - base;
                std::snprintf(buf, sizeof(buf), "  %s0x%llx (%s + 0x%llx)\n",
                              prefix, static_cast<unsigned long long>(addr),
                              img_name ? img_name : "<macho>",
                              static_cast<unsigned long long>(img_off));
                emit_crash_line(buf);
                return;
            }
        }
    }
    Dl_info dli{};
    if (dladdr(reinterpret_cast<const void*>(addr), &dli) && (dli.dli_fname || dli.dli_sname)) {
        uintptr_t base = reinterpret_cast<uintptr_t>(dli.dli_fbase);
        std::snprintf(buf, sizeof(buf), "  %s0x%llx (%s + 0x%llx : %s)\n",
                      prefix, static_cast<unsigned long long>(addr),
                      dli.dli_fname ? dli.dli_fname : "<host>",
                      static_cast<unsigned long long>(addr - base),
                      dli.dli_sname ? dli.dli_sname : "?");
        emit_crash_line(buf);
        return;
    }
    std::snprintf(buf, sizeof(buf), "  %s0x%llx (<unknown>)\n",
                  prefix, static_cast<unsigned long long>(addr));
    emit_crash_line(buf);
}

void crash_handler(int sig, siginfo_t* info, void* uctx_raw) {
    auto* uc = static_cast<ucontext_t*>(uctx_raw);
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
    char hdr[256];
    // SIGALRM is the launcher's test timer ("alarm" setting), not a fault: say so in the header.
    std::snprintf(hdr, sizeof(hdr),
                  sig == SIGALRM ? "\n[TEST TIMER EXPIRED: launcher alarm, signal %d - not a crash] addr=%p SP=0x%llx "
                                   "x0=0x%llx x1=0x%llx\n"
                                 : "\n[CRASH SIGNAL %d] addr=%p SP=0x%llx x0=0x%llx x1=0x%llx\n",
                  sig, info ? info->si_addr : nullptr,
                  static_cast<unsigned long long>(sp),
                  static_cast<unsigned long long>(x0),
                  static_cast<unsigned long long>(x1));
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
        const auto* frame = reinterpret_cast<const uintptr_t*>(fp);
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
    gfx::metal::report_pipelines_in_flight(static_cast<int>(gettid()), g_crash_dump_dir, emit_crash_line);
    std::fflush(stderr);
    int fd = get_log_file_fd();
    if (fd >= 0) ::fsync(fd);
    _exit(128 + sig);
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
    if (g_dyld_for_crash) {
        for (uint32_t i = 0; i < g_dyld_for_crash->image_count(); ++i) {
            const auto base = reinterpret_cast<uintptr_t>(g_dyld_for_crash->image_header(i));
            const size_t span = g_dyld_for_crash->image_span(i);
            if (span > 0 && addr >= base && addr < base + span) {
                const char* name = g_dyld_for_crash->image_name(i);
                const char* slash = name ? std::strrchr(name, '/') : nullptr;
                std::snprintf(buf, sizeof(buf), "%s+0x%llx", slash ? slash + 1 : (name ? name : "macho"),
                              static_cast<unsigned long long>(addr - base));
                if (is_guest) *is_guest = true;
                return buf;
            }
        }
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

void install_crash_handlers(uint32_t alarm_seconds) {
    init_va_mask();
    struct sigaction sa{};
    sa.sa_sigaction = &crash_handler;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGILL, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
    sigaction(SIGALRM, &sa, nullptr);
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

// ray_tracing: the Vulkan device has ray queries (docs/raytracing.md). MetalFX Frame Interpolation is always reported
// as supported (docs/metalfx_frame_interpolation.md; the off marker of 0.1.182-0.1.197 is gone).
void apply_cp2077_patches(loader::LoadedImage* main_img, bool ray_tracing) {
    struct VerifiedInsnPatch {
        const char* name;
        uint64_t vm_off;
        uint32_t expected;
        uint32_t replacement;
    };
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
            // FSR 3 frame generation leaves the game's Frame Generation list (0.1.182): it cannot run in this build
            // (docs/metalfx_frame_interpolation.md, section 1: the mode at start never equals the requested type, and
            // without the FSR 3 upscaler, which the Mac menu does not offer, its passes are 0x0). Disassembled:
            //  * GetAvailableFrameGenerationTechniques (0x1047bc3ac) appends "Off" and "FSR3" unconditionally, then
            //    "FSR4" and "MetalFX" when the device supports them. The FSR3 block (0x1047bc52c..0x1047bc658: a
            //    String built on the stack, appended with its CName, destroyed) is jumped over.
            //  * The list position becomes a FrameGenerationType in three copies of one formula (0 -> 0, 1 -> 2,
            //    2 -> 5; 0x1047b9710, 0x1047bcd98, 0x1047c0004): with FSR 3 gone, position 1 is MetalFX, so every
            //    position other than 0 becomes 5 (mov w8, #5 ; csel wD, wzr, w8, eq).
            //  * Back from a type to a position in two copies (0x1047bcdfc, 0x1047c31b8 in SetFrameGeneration):
            //    5 -> 1, anything else -> 0 (cmp wT, #5 ; cset wD, eq).
            // The list of ALL techniques (GetAllFrameGenerationTechniques, by name, used at start) is unchanged. The
            // formula never counts FSR 4 (position 2 is MetalFX there too), so a device with FSR 4 is no new case.
            // All words are compared first; one mismatch leaves the whole group out.
            constexpr uint32_t kNop = 0xd503201fu;
            const std::vector<VerifiedInsnPatch> hide_fsr3 = {
                {"fg_list_skip_fsr3", 0x047bc52cULL, 0xf00172c1u, 0x1400004cu},
                {"fg_pos_to_type_1a", 0x047b9714ULL, 0x1a9407e8u, 0x528000a8u},
                {"fg_pos_to_type_1b", 0x047b9718ULL, 0x7100091fu, 0x1a8803f3u},
                {"fg_pos_to_type_1c", 0x047b971cULL, 0x1a889508u, kNop},
                {"fg_pos_to_type_1d", 0x047b9720ULL, 0x71000d1fu, kNop},
                {"fg_pos_to_type_1e", 0x047b9724ULL, 0x1a889513u, kNop},
                {"fg_pos_to_type_2a", 0x047bcd9cULL, 0x1a8007e8u, 0x528000a8u},
                {"fg_pos_to_type_2b", 0x047bcda0ULL, 0x7100091fu, 0x1a8803f3u},
                {"fg_pos_to_type_2c", 0x047bcda4ULL, 0x1a889508u, kNop},
                {"fg_pos_to_type_2d", 0x047bcda8ULL, 0x71000d1fu, kNop},
                {"fg_pos_to_type_2e", 0x047bcdacULL, 0x1a889513u, kNop},
                {"fg_pos_to_type_3a", 0x047c0008ULL, 0x1a8807e8u, 0x528000a8u},
                {"fg_pos_to_type_3b", 0x047c000cULL, 0x7100091fu, 0x1a8803f9u},
                {"fg_pos_to_type_3c", 0x047c0010ULL, 0x1a889508u, kNop},
                {"fg_pos_to_type_3d", 0x047c0014ULL, 0x71000d1fu, kNop},
                {"fg_pos_to_type_3e", 0x047c0018ULL, 0x1a889519u, kNop},
                {"fg_type_to_pos_1a", 0x047bcdfcULL, 0x71000408u, 0x7100141fu},
                {"fg_type_to_pos_1b", 0x047bce00ULL, 0x1a8833e8u, 0x1a9f17f3u},
                {"fg_type_to_pos_1c", 0x047bce04ULL, 0x7100091fu, kNop},
                {"fg_type_to_pos_1d", 0x047bce08ULL, 0x1a9f97e9u, kNop},
                {"fg_type_to_pos_1e", 0x047bce0cULL, 0x4b090108u, kNop},
                {"fg_type_to_pos_1f", 0x047bce10ULL, 0x71000d1fu, kNop},
                {"fg_type_to_pos_1g", 0x047bce14ULL, 0x1a9f97e9u, kNop},
                {"fg_type_to_pos_1h", 0x047bce18ULL, 0x4b090113u, kNop},
                {"fg_type_to_pos_2a", 0x047c31b8ULL, 0x7100068au, 0x7100169fu},
                {"fg_type_to_pos_2b", 0x047c31bcULL, 0x1a8a33eau, 0x1a9f17eau},
                {"fg_type_to_pos_2c", 0x047c31c0ULL, 0x7100095fu, kNop},
                {"fg_type_to_pos_2d", 0x047c31c4ULL, 0x1a9f97ebu, kNop},
                {"fg_type_to_pos_2e", 0x047c31c8ULL, 0x4b0b014au, kNop},
                {"fg_type_to_pos_2f", 0x047c31ccULL, 0x71000d5fu, kNop},
                {"fg_type_to_pos_2g", 0x047c31d0ULL, 0x1a9f97ebu, kNop},
                {"fg_type_to_pos_2h", 0x047c31d4ULL, 0x4b0b014au, kNop},
            };
            const VerifiedInsnPatch* bad = nullptr;
            for (const auto& p : hide_fsr3) {
                if (*reinterpret_cast<const uint32_t*>(base + p.vm_off) != p.expected) {
                    bad = &p;
                    break;
                }
            }
            if (bad) {
                CYP_LOGW(kTag, "Hiding FSR 3 frame generation: %s at 0x%llx is 0x%08x, not 0x%08x; none of the %zu "
                         "words patched (FSR 3 stays in the list)", bad->name,
                         static_cast<unsigned long long>(base + bad->vm_off),
                         *reinterpret_cast<const uint32_t*>(base + bad->vm_off), bad->expected, hide_fsr3.size());
            } else {
                patches.insert(patches.end(), hide_fsr3.begin(), hide_fsr3.end());
                CYP_LOGI(kTag, "Frame Generation list: FSR 3 hidden (%zu verified words), MetalFX is position 1",
                         hide_fsr3.size());
            }
        } else {
            CYP_LOGW(kTag, "MetalFX frame generation: the capability code at 0x103a71dac is not the expected one "
                     "(0x%08x, 0x%08x); not patched", w[0], w[3]);
        }
    }
    const uintptr_t page_sz = static_cast<uintptr_t>(getpagesize());
    for (const auto& p : patches) {
        auto* insn_ptr = reinterpret_cast<uint32_t*>(base + p.vm_off);
        if (*insn_ptr == p.expected) {
            uintptr_t pg = reinterpret_cast<uintptr_t>(insn_ptr) & ~(page_sz - 1);
            if (mprotect(reinterpret_cast<void*>(pg), page_sz, PROT_READ | PROT_WRITE) == 0) {
                *insn_ptr = p.replacement;
                __builtin___clear_cache(reinterpret_cast<char*>(insn_ptr),
                                        reinterpret_cast<char*>(insn_ptr + 1));
                mprotect(reinterpret_cast<void*>(pg), page_sz, PROT_READ | PROT_EXEC);
                CYP_LOGI(kTag, "Applied verified patch: %s @ 0x%llx",
                         p.name, static_cast<unsigned long long>(base + p.vm_off));
            }
        } else {
            CYP_LOGW(kTag, "Skipped patch %s (found 0x%08x != expected 0x%08x)",
                     p.name, *insn_ptr, p.expected);
        }
    }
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
// (+0x2e0..+0x2ec) are written only by the FSR 3 upscaler pass (Upscale, 0x104395adc) and this macOS build offers
// no FSR 3 upscaler. So this function only reads. See "Исправлено (для истории)" in docs/workarounds.md.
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
    }
    std::thread([base, upper_known] {
        uint32_t last = ~0u;
        uint32_t last_sizes[7] = {};
        int32_t last_hudless = 0;
        uint32_t last_small = 0;
        for (uint32_t tick = 0;; ++tick) {
            // Fast at first: the game applies its settings in the first seconds.
            std::this_thread::sleep_for(std::chrono::milliseconds(tick < 600 ? 50 : 2000));
            uint32_t mode_on_start = 0xFF, mgr_state = 0;
            if (upper_known) {
                uint8_t* renderer = *reinterpret_cast<uint8_t* const*>(base + 0x09d239a8ULL);
                if (renderer) {
                    mode_on_start = renderer[0x7d74];
                    const uint8_t* mgr = *reinterpret_cast<const uint8_t* const*>(renderer + 0x7678);
                    if (mgr) {
                        const uint8_t* f = mgr + 0x190000;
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
                                     f[0x2b1] & 1u, static_cast<unsigned>(mgr[0x40]));
                        }
                    }
                }
            }
            const uint8_t* dev = *reinterpret_cast<const uint8_t* const*>(base + kDevicePtrOff);
            if (!dev) continue;
            const uint8_t* fg = dev + kObjectOff;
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
            CYP_LOGI(kTag, "Game frame generation state: mode at start %u (2 = FSR 3 is what the game requires) | FSR 3 "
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

}  // namespace

int run_cp2077(const RunnerConfig& cfg) {
    set_min_log_level(cfg.min_log_level);

    if (!cfg.log_file_path.empty()) {
        auto slash = cfg.log_file_path.rfind('/');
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
    }

    const std::string bundle_dir = cfg.app_bundle_dir.empty()
                                       ? (cfg.game_root + "/Cyberpunk2077.app")
                                       : cfg.app_bundle_dir;
    const std::string exe_path = cfg.exe_path.empty()
                                     ? (bundle_dir + "/Contents/MacOS/Cyberpunk2077")
                                     : cfg.exe_path;
    const std::string home_dir = cfg.data_dir + "/home";
    const std::string tmp_dir = cfg.data_dir + "/tmp";
    ensure_dir(cfg.data_dir);
    ensure_dir(home_dir);
    ensure_dir(tmp_dir);

#define CYP_STR_IMPL(x) #x
#define CYP_STR(x) CYP_STR_IMPL(x)
#ifdef CYP_BUILD_VERSION_RAW
#define CYP_BUILD_VERSION CYP_STR(CYP_BUILD_VERSION_RAW)
#else
#define CYP_BUILD_VERSION "dev"
#endif
    CYP_LOGI(kTag, "=== CyPort-Android " CYP_BUILD_VERSION " Launching Cyberpunk 2077 ===");
    CYP_LOGI(kTag, "game_root=%s", cfg.game_root.c_str());
    CYP_LOGI(kTag, "exe_path=%s", exe_path.c_str());
    CYP_LOGI(kTag, "data_dir=%s", cfg.data_dir.c_str());
    CYP_LOGI(kTag, "window=%p (%ux%u), alarm=%us, run_loop_max=%ums",
             static_cast<void*>(cfg.window), cfg.width, cfg.height,
             cfg.alarm_seconds, cfg.run_loop_max_ms);

    setenv("HOME", home_dir.c_str(), 1);
    setenv("TMPDIR", tmp_dir.c_str(), 1);
    if (::chdir(cfg.game_root.c_str()) != 0) {
        CYP_LOGW(kTag, "chdir('%s') failed (errno=%d)", cfg.game_root.c_str(), errno);
    }

    darwin::set_path_mappings(cfg.game_root, cfg.data_dir);
    frameworks::set_app_paths(bundle_dir, cfg.data_dir);
    frameworks::set_run_loop_max_ms(cfg.run_loop_max_ms);
    {
        // The game has no UserSettings.json resolution of its own here and renders at the size of the screen it
        // sees (NSScreen / NSWindow / CGDisplay modes); CAMetalLayer drawables start at that size. The launcher's
        // resolution choice arrives as cfg.width x cfg.height (the Android surface is fixed to the same size).
        frameworks::DisplayConfig dc = frameworks::get_display_config();
        dc.width = cfg.width;
        dc.height = cfg.height;
        frameworks::set_display_config(dc);
        CYP_LOGI(kTag, "Render resolution (game screen): %ux%u", dc.width, dc.height);
    }

    bool prerotate = true;  // swapchain pre-rotation (VkContext::set_prerotate); marker below turns it off
    {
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
        mdo.output_upscaler = cfg.output_upscaler;
        // Diagnostic switches: empty marker files next to the game folder.
        {
            std::string root = cfg.game_root;
            while (!root.empty() && root.back() == '/') root.pop_back();
            const size_t slash = root.rfind('/');
            const std::string parent_dir = (slash == std::string::npos) ? std::string(".") : root.substr(0, slash);
            // Forensic GPU breadcrumbs (DEVICE_LOST hunting).
            const std::string bc_marker = parent_dir + "/cyport_gpu_breadcrumbs";
            mdo.gpu_breadcrumbs = ::access(bc_marker.c_str(), F_OK) == 0;
            // One-shot: the previous run lost the GPU device without breadcrumbs (the runtime left this file next
            // to the logs), so this run records them and the next loss names the faulting unit without anyone
            // having to create a marker by hand. Typical for a first run on another Vulkan driver.
            if (g_crash_dump_dir[0] != '\0') {
                const std::string once = std::string(g_crash_dump_dir) + "/cyport_breadcrumbs_next_run";
                if (::access(once.c_str(), F_OK) == 0) {
                    ::unlink(once.c_str());
                    mdo.gpu_breadcrumbs = true;
                    CYP_LOGW("CYP_RUN", "The previous run ended with a lost GPU device: forensic GPU breadcrumbs are "
                             "on for this run only (slower)");
                }
            }
            CYP_LOGI("CYP_RUN", "GPU breadcrumbs: %s", mdo.gpu_breadcrumbs
                                                          ? "forensic (every unit, every frame; slower)"
                                                          : "off (timestamps in 1 of 8 frames; create "
                                                            "cyport_gpu_breadcrumbs next to the game folder for DEVICE_LOST hunting)");
            // Diagnostic switch: an empty file "cyport_no_autorelease" makes -autorelease a no-op again (the
            // behaviour before 0.1.96), to tell a lifetime bug of the pools from anything else.
            const std::string ar_marker = parent_dir + "/cyport_no_autorelease";
            if (::access(ar_marker.c_str(), F_OK) == 0) {
                objc::set_autorelease_enabled(false);
                CYP_LOGW("CYP_RUN", "%s exists: autorelease pools are OFF (objects returned at +0 are never released)",
                         ar_marker.c_str());
            }
            // Diagnostic switch: "cyport_no_qos" keeps every game thread at nice 0 (the Darwin QoS classes the game
            // sets are then only logged).
            const std::string qos_marker = parent_dir + "/cyport_no_qos";
            if (::access(qos_marker.c_str(), F_OK) == 0) {
                darwin_set_qos_mapping_enabled(false);
                CYP_LOGW("CYP_RUN", "%s exists: QoS classes are not mapped to thread priorities", qos_marker.c_str());
            }
            // Measurement switch: "cyport_gbuffer_null_fs" replaces the fragment shader of the G-buffer pipelines
            // by a constant one (same varyings), to measure the fragment-shader share of the G-buffer pass time.
            const std::string nullfs_marker = parent_dir + "/cyport_gbuffer_null_fs";
            mdo.gbuffer_null_fs = ::access(nullfs_marker.c_str(), F_OK) == 0;
            if (mdo.gbuffer_null_fs) {
                CYP_LOGW("CYP_RUN", "%s exists: G-buffer fragment shaders are replaced (measurement, wrong picture)",
                         nullfs_marker.c_str());
            }
            // "cyport_gbuffer_null_vs": the same G-buffer pipelines also get a vertex shader that puts every vertex
            // outside the clip volume (nothing is rasterized): what remains is the fixed cost of a draw.
            const std::string nullvs_marker = parent_dir + "/cyport_gbuffer_null_vs";
            mdo.gbuffer_null_vs = ::access(nullvs_marker.c_str(), F_OK) == 0;
            if (mdo.gbuffer_null_vs) {
                CYP_LOGW("CYP_RUN", "%s exists: G-buffer vertex and fragment shaders are replaced (measurement, the "
                         "world is not drawn)", nullvs_marker.c_str());
            }
            // "cyport_heap_placement" (experimental): resources the game makes from an MTLHeap are placed in the
            // heap's memory blocks; the word "alias" in the file also makes makeAliasable give their memory back to
            // the heap (MetalDebugOptions::heap_placement / heap_aliasing). Without the file each heap resource gets
            // its own allocation, as up to 0.1.176.
            const std::string heap_marker = parent_dir + "/cyport_heap_placement";
            if (::access(heap_marker.c_str(), F_OK) == 0) {
                mdo.heap_placement = true;
                char words[256] = {};
                if (FILE* f = std::fopen(heap_marker.c_str(), "re")) {
                    const size_t n = std::fread(words, 1, sizeof(words) - 1, f);
                    words[n] = '\0';
                    std::fclose(f);
                }
                mdo.heap_aliasing = std::strstr(words, "alias") != nullptr;
                CYP_LOGW("CYP_RUN", "%s exists: MTLHeap placement on, makeAliasable %s (experimental)",
                         heap_marker.c_str(),
                         mdo.heap_aliasing ? "gives memory back to the heap" : "does nothing (no word \"alias\")");
            }
            // "cyport_no_texture_pool": every texture gets its own memory allocation again (MetalDebugOptions::
            // texture_pool, docs/optimization-audit-5.md P10).
            const std::string notexpool_marker = parent_dir + "/cyport_no_texture_pool";
            if (::access(notexpool_marker.c_str(), F_OK) == 0) {
                mdo.texture_pool = false;
                CYP_LOGW("CYP_RUN", "%s exists: texture memory pool off (one allocation per texture)",
                         notexpool_marker.c_str());
            }
            // "cyport_relaxed_precision" (experiment, 0.1.195): RelaxedPrecision on float math of fragment / compute
            // shaders (fp16 on Turnip); words choose the shaders: "fs", "cs" or tag prefixes such as "fs:7249" (empty
            // file = all). docs/optimization-audit-4.md P3.
            const std::string relax_marker = parent_dir + "/cyport_relaxed_precision";
            if (::access(relax_marker.c_str(), F_OK) == 0) {
                char words[1024] = {};
                if (FILE* f = std::fopen(relax_marker.c_str(), "re")) {
                    const size_t n = std::fread(words, 1, sizeof(words) - 1, f);
                    words[n] = '\0';
                    std::fclose(f);
                }
                gfx::metal::set_relaxed_precision(true, words);
                CYP_LOGW("CYP_RUN", "%s exists: RelaxedPrecision experiment on (%s)", relax_marker.c_str(),
                         words[0] ? "listed shaders" : "every fragment and compute shader");
            }
            // "cyport_sync_test" (diagnostic for the idle black silhouettes): word "barriers" = full barriers
            // around every render pass / before every dispatch and blit copy, word "serial" = recording into command
            // buffers serialized by one lock (MetalDebugOptions::sync_test_*). The runtime logs what is on.
            const std::string sync_marker = parent_dir + "/cyport_sync_test";
            if (::access(sync_marker.c_str(), F_OK) == 0) {
                char words[256] = {};
                if (FILE* f = std::fopen(sync_marker.c_str(), "re")) {
                    const size_t n = std::fread(words, 1, sizeof(words) - 1, f);
                    words[n] = '\0';
                    std::fclose(f);
                }
                // Sites (0.1.194): "barriers" = all four, or "rpbegin" / "rpend" / "dispatch" / "blit" one by one;
                // "depgap" = only what the render pass start dependency lacks (MetalDebugOptions::sync_test_sites).
                uint32_t sites = 0;
                if (std::strstr(words, "barriers")) sites |= 15u;
                if (std::strstr(words, "rpbegin")) sites |= 1u;
                if (std::strstr(words, "rpend")) sites |= 2u;
                if (std::strstr(words, "dispatch")) sites |= 4u;
                if (std::strstr(words, "blit")) sites |= 8u;
                if (std::strstr(words, "depgap")) sites |= 16u;
                mdo.sync_test_sites = sites;
                mdo.sync_test_serial = std::strstr(words, "serial") != nullptr;
                if (sites == 0 && !mdo.sync_test_serial) {
                    CYP_LOGW("CYP_RUN", "%s exists without a known word (barriers, rpbegin, rpend, dispatch, blit, "
                             "depgap, serial): no effect", sync_marker.c_str());
                }
            }
            // "cyport_no_depth_clamp" (diagnostic, 0.1.195): setDepthClipMode:Clamp ignored as on Qualcomm's
            // driver (MetalDebugOptions::depth_clamp).
            const std::string clamp_marker = parent_dir + "/cyport_no_depth_clamp";
            if (::access(clamp_marker.c_str(), F_OK) == 0) {
                mdo.depth_clamp = false;
                CYP_LOGW("CYP_RUN", "%s exists: depth clamp off (diagnostic)", clamp_marker.c_str());
            }
            // "cyport_shader_quirks" (diagnostic): shaders are translated as for Qualcomm's driver. Empty file =
            // all three variants; words pick them: "noclustered" (1), "u64convert" (2), "safebroadcast" (8).
            const std::string quirk_marker = parent_dir + "/cyport_shader_quirks";
            if (::access(quirk_marker.c_str(), F_OK) == 0) {
                char words[256] = {};
                if (FILE* f = std::fopen(quirk_marker.c_str(), "re")) {
                    const size_t n = std::fread(words, 1, sizeof(words) - 1, f);
                    words[n] = '\0';
                    std::fclose(f);
                }
                const uint32_t q = (std::strstr(words, "noclustered") ? 1u : 0u) |
                                   (std::strstr(words, "u64convert") ? 2u : 0u) |
                                   (std::strstr(words, "safebroadcast") ? 8u : 0u);
                mdo.force_shader_quirks = q != 0 ? q : 1u | 2u | 8u;
            }
            // "cyport_no_prerotate": the swapchain is landscape with preTransform IDENTITY and the compositor turns
            // every frame, as before 0.1.172.
            const std::string norot_marker = parent_dir + "/cyport_no_prerotate";
            prerotate = ::access(norot_marker.c_str(), F_OK) != 0;
            if (!prerotate) {
                CYP_LOGW("CYP_RUN", "%s exists: swapchain pre-rotation off (the compositor rotates every frame)",
                         norot_marker.c_str());
            }
            // Markers removed in 0.1.198 are only named in the log, so an old file explains nothing silently:
            //  * ray tracing is requested from every driver (since 0.1.199 without the driver self-test; the game's own
            //    setting stays the player's) - cyport_no_ray_tracing / cyport_ray_tracing ("force", "retest");
            //  * the game's Frame Generation setting always offers MetalFX, with extrapolation and real frames at the
            //    game's clock - cyport_no_metalfx_framegen / cyport_metalfx_framegen ("interpolate", "untimed",
            //    "eco");
            //  * ADPF and low latency are settings of the launcher and the in-game panel (nativeSetAdpf /
            //    nativeSetLowLatency, live) - cyport_adpf / cyport_no_low_latency.
            static const char* const kRemovedMarkers[] = {
                "cyport_no_ray_tracing",   "cyport_ray_tracing", "cyport_no_metalfx_framegen",
                "cyport_metalfx_framegen", "cyport_adpf",        "cyport_no_low_latency",
            };
            for (const char* name : kRemovedMarkers) {
                const std::string path = parent_dir + "/" + name;
                if (::access(path.c_str(), F_OK) == 0) {
                    CYP_LOGW("CYP_RUN", "%s ignored: this marker is gone since 0.1.198 (ray tracing and MetalFX frame "
                             "generation are always offered, ADPF and low latency are launcher settings); it can be "
                             "deleted", path.c_str());
                }
            }
            // Up to 0.1.206 the project was called Mac2Droid and every marker / command file started with
            // "mac2droid_". Such files are no longer read: name each one so a leftover does not fail silently.
            for (const std::string& dir : {parent_dir, std::string(g_crash_dump_dir)}) {
                if (dir.empty()) continue;
                if (DIR* d = ::opendir(dir.c_str())) {
                    while (const dirent* e = ::readdir(d)) {
                        static constexpr char kOldPrefix[] = "mac2droid_";
                        if (std::strncmp(e->d_name, kOldPrefix, sizeof(kOldPrefix) - 1) != 0) continue;
                        // mac2droid_<date>_<time>.log and its _shaders folder: old logs, not markers.
                        if (std::isdigit(static_cast<unsigned char>(e->d_name[sizeof(kOldPrefix) - 1]))) continue;
                        CYP_LOGW("CYP_RUN", "%s/%s ignored: markers and command files are named cyport_* since the "
                                 "rename to CyPort-Android (rename it to cyport_%s to use it)", dir.c_str(), e->d_name,
                                 e->d_name + sizeof(kOldPrefix) - 1);
                    }
                    ::closedir(d);
                }
            }
            CYP_LOGI("CYP_RUN", "MetalFX Frame Interpolation is reported as supported; generator and extrapolation "
                     "are launcher / in-game settings (\"Game frame generation\" lines), real frames of extrapolated "
                     "pairs shown at the game's clock");
            // Diagnostic switch: by default libGameServicesGOG.dylib dlsym calls are served by CyPort-Android's native
            // offline GOG DLC shim (registers store="GOG" and mounts installed DLCs such as Phantom Liberty without
            // starting libGalaxy.dylib). "cyport_raw_galaxy" bypasses the shim to run the guest libGalaxy.dylib.
            const std::string raw_galaxy_marker = parent_dir + "/cyport_raw_galaxy";
            if (::access(raw_galaxy_marker.c_str(), F_OK) == 0) {
                darwin_set_game_services_enabled(true);
                CYP_LOGW("CYP_RUN", "%s exists: bypassing offline GOG DLC shim and starting guest libGalaxy.dylib",
                         raw_galaxy_marker.c_str());
            } else {
                const std::string old_gog_marker = parent_dir + "/cyport_gog_services";
                if (::access(old_gog_marker.c_str(), F_OK) == 0) {
                    CYP_LOGI("CYP_RUN", "%s ignored: offline GOG DLC shim is now enabled by default",
                             old_gog_marker.c_str());
                }
            }
        }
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

    if (cfg.gpu_turbo) gfx::vk::set_gpu_turbo(true);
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
            std::string root = cfg.game_root;
            while (!root.empty() && root.back() == '/') root.pop_back();
            const size_t slash = root.rfind('/');
            const std::string gmem_marker =
                ((slash == std::string::npos) ? std::string(".") : root.substr(0, slash)) + "/cyport_turnip_gmem";
            if (::access(gmem_marker.c_str(), F_OK) == 0) {
                CYP_LOGW(kTag, "%s exists: Turnip picks GMEM or sysmem per render pass itself (single-frame dark objects "
                         "in GMEM on v27 A8xx, docs/workarounds.md)", gmem_marker.c_str());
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

    // Ray tracing: requested from every driver (0.1.199, user's decision): no self-test, no driver exclusions. The
    // device gets ray query wherever the driver exposes the extensions and features (VkContext::init logs "Ray query:
    // ... enabled="), and whether the game traces is its own graphics setting, left to the player. Known risk: Turnip
    // v27.0.0-20261123-A8xx hangs in its sort when the game builds large structures (measured 2026-11-25,
    // docs/workarounds.md item 23); 0.1.179-0.1.198 kept such drivers out with the self-test (vk_rt_selftest.cpp).
    const bool ray_query_requested = !cfg.pso_warmup_only;
    if (ray_query_requested) {
        CYP_LOGI(kTag, "Ray tracing: requested from the driver unconditionally (no self-test); the game's setting decides");
    }

    // Frame generation: values first (the present path reads them), then the libraries (LSFG's shader translation
    // starts there). The PSO compile run presents nothing. WFG and Win-FG need no file from the player: every other run
    // loads them, so the in-game panel can turn frame generation on with any engine.
    gfx::framegen::set_live(cfg.frame_gen, cfg.fg_flow_percent, cfg.fg_performance, cfg.fg_engine);
    {
        gfx::framegen::Config fgc;
        if (!cfg.pso_warmup_only) fgc.dll_path = cfg.lsfg_dll;
        fgc.flow_engines = !cfg.pso_warmup_only;
        fgc.display_hz = cfg.display_hz;
        gfx::framegen::configure(fgc);
    }

    gfx::vk::VkContext vk_ctx;
    // Two or three presents per game frame, each image held until the display took it.
    if (gfx::framegen::armed()) vk_ctx.set_extra_swapchain_images(2);
    // Turnip included like every other driver.
    vk_ctx.set_ray_query_requested(ray_query_requested, /*on_turnip=*/true);
    vk_ctx.set_prerotate(prerotate);
    if (!vk_ctx.init(cfg.window, cfg.width, cfg.height, &vk_driver)) {
        CYP_LOGE(kTag, "VkContext init failed (window=%p)", static_cast<void*>(cfg.window));
        return 1;
    }

    TrampolinePool trampolines;
    loader::SymbolResolver resolver;
    loader::DyldRuntime dyld(resolver);
    g_dyld_for_crash = &dyld;

    darwin::register_darwin_symbols(resolver, &dyld, exe_path.c_str());
    darwin::register_libcxx_symbols(resolver);
    objc::register_objc_runtime(resolver);
    frameworks::register_framework_shims(resolver);
    frameworks::register_extended_framework_shims(resolver);
    audio::register_audio_shims(resolver);
    gfx::metal::register_metal_framework(resolver, &vk_ctx);

    // Pipelines recorded by earlier runs go into the VkPipelineCache before the game starts: the game's own
    // vkCreate*Pipelines calls then hit the cache instead of stalling its render thread.
    if (!cfg.pso_warmup && !cfg.pso_warmup_only) {
        CYP_LOGI(kTag, "PSO warm-up off (launcher): missing pipelines compile when the game first uses them");
    }
    // The fault handlers go in before the warm-up: a driver whose shader compiler faults on a recorded pipeline
    // (Qualcomm's libllvm-qgl.so did, 0.1.106) otherwise dies without the "pipelines in flight" report and the
    // SPIR-V dump that name the pipeline. The launcher's test timer is armed later, where the game starts.
    install_crash_handlers(0);
    const gfx::metal::PipelineWarmupResult warm =
        (cfg.pso_warmup || cfg.pso_warmup_only) ? gfx::metal::warm_up_pipelines() : gfx::metal::PipelineWarmupResult{};
    if (cfg.pso_warmup_only) {
        CYP_LOGI(kTag, "PSO warm-up only: %u recorded, %u built now, %u failed, %u skipped (%.1f s). Game not started.",
                 warm.recorded, warm.built, warm.failed, warm.skipped, warm.seconds);
        if (warm.recorded == 0) {
            CYP_LOGW(kTag, "The PSO library is empty: it is filled while the game runs. Play once, then compile.");
        }
        return 0;
    }

    // Every import without a host implementation is logged when it is bound (once per symbol), not only when it
    // is called: data symbols (class refs, constants such as AVFoundation keys) are read, never called, so a
    // call-only log missed them. They get a trampoline address, which is wrong data for them.
    resolver.set_unresolved_handler([&](const std::string& lib, const std::string& sym) -> void* {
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

    resolver.set_export_interceptor(&bink_trace_intercept);

    install_crash_handlers(cfg.alarm_seconds);
    start_stall_sampler();

    CYP_LOGI(kTag, "Loading Mach-O images...");
    gfx::metal::set_startup_stage(gfx::metal::StartupStage::LoadingGame);
    std::string err;
    auto* main_img = dyld.load_image(exe_path.c_str(), err, false);
    if (!main_img) {
        CYP_LOGE(kTag, "FAIL load_image: %s", err.c_str());
        return 1;
    }

    apply_cp2077_patches(main_img, vk_ctx.supports_ray_query());
    objc::register_macho_objc_metadata(*main_img);
    // In-game graphics presets: the game's config variables are found in this image (build checked there).
    const std::string cvar_commands =
        g_crash_dump_dir[0] != '\0' ? std::string(g_crash_dump_dir) + "/cyport_cvars.txt" : std::string();
    cvars::attach(static_cast<uintptr_t>(main_img->base), main_img->span_size, cvar_commands.c_str());
    start_frame_generation_state_log(main_img);

    CYP_LOGI(kTag, "Running static initializers...");
    dyld.run_all_initializers();
    CYP_LOGI(kTag, "Static initializers completed! Trampoline stubs: %zu", trampolines.stub_count());
    gfx::metal::set_startup_stage(gfx::metal::StartupStage::GameStarting);

    auto* entry = reinterpret_cast<int (*)(int, char**, char**, char**)>(main_img->entry_point());
    CYP_LOGI(kTag, "Calling LC_MAIN entry @ %p (64 MiB stack)...", reinterpret_cast<void*>(entry));

    const size_t stack_sz = 64ULL * 1024 * 1024;
    void* stack_mem = mmap(nullptr, stack_sz, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (stack_mem == MAP_FAILED) {
        CYP_LOGE(kTag, "Failed to mmap 64 MiB stack");
        return 1;
    }
    const size_t stack_pg = static_cast<size_t>(getpagesize());
    mprotect(stack_mem, stack_pg, PROT_NONE);
    uintptr_t stack_top = (reinterpret_cast<uintptr_t>(stack_mem) + stack_sz) & ~0xFULL;

    std::string exe_copy = exe_path;
    // Extra command-line arguments for the game: <log dir>/cyport_game_args.txt, one argument per line ('#' starts
    // a comment line). The game's red::CommandLine (built in main from argv[1..]) takes "-key", "-key=value",
    // "-key:value" or "-key" followed by a value argument; e.g. -meshQualityLevel=Console_XboxSeriesS
    // (Config::MeshQualityLevel: Default / Console / Console_XboxSeriesS), -texQualityLevel=..., -renderPreset=...
    // Read only at start; the file stays in force until it is deleted.
    std::vector<std::string> extra_args;
    if (g_crash_dump_dir[0] != '\0') {
        const std::string args_path = std::string(g_crash_dump_dir) + "/cyport_game_args.txt";
        if (FILE* f = std::fopen(args_path.c_str(), "r")) {
            char line[512];
            while (std::fgets(line, sizeof(line), f)) {
                std::string a(line);
                while (!a.empty() && (a.back() == '\n' || a.back() == '\r' || a.back() == ' ' || a.back() == '\t')) {
                    a.pop_back();
                }
                size_t b = 0;
                while (b < a.size() && (a[b] == ' ' || a[b] == '\t')) ++b;
                a.erase(0, b);
                if (a.empty() || a[0] == '#') continue;
                CYP_LOGW(kTag, "Game argument from %s: %s", args_path.c_str(), a.c_str());
                extra_args.push_back(std::move(a));
            }
            std::fclose(f);
        }
    }
    std::vector<char*> game_argv;
    game_argv.push_back(exe_copy.data());
    for (std::string& a : extra_args) game_argv.push_back(a.data());
    game_argv.push_back(nullptr);
    const int game_argc = static_cast<int>(game_argv.size()) - 1;
    char* envp[] = {nullptr};
    char* apple[] = {exe_copy.data(), nullptr};

    int ret = -1;
    {
        register int x0_arg asm("x0") = game_argc;
        register char** x1_arg asm("x1") = game_argv.data();
        register char** x2_arg asm("x2") = envp;
        register char** x3_arg asm("x3") = apple;
        register auto x4_fn asm("x4") = entry;
        register uintptr_t x5_sp asm("x5") = stack_top;
        asm volatile(
            "mov x19, sp\n"
            "mov sp, %[sp_top]\n"
            "blr %[fn]\n"
            "mov sp, x19\n"
            "mov %w[out], w0\n"
            : [out] "=r"(ret), "+r"(x0_arg), "+r"(x1_arg), "+r"(x2_arg), "+r"(x3_arg)
            : [fn] "r"(x4_fn), [sp_top] "r"(x5_sp)
            : "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15",
              "x16", "x17", "x19", "x30", "memory", "cc");
    }

    CYP_LOGI(kTag, "Game main() returned %d (trampoline stubs: %zu)", ret, trampolines.stub_count());
    gfx::metal::shutdown_flush();  // pipeline cache + log, while the Vulkan context still exists
    std::fflush(stdout);
    std::fflush(stderr);
    return ret;
}

}  // namespace cyport::game
