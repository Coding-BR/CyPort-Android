#include "gpu_turbo.hpp"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include "../../core/logger.hpp"
#include "../../core/thread_annotations.hpp"

namespace cyport::gfx::vk {
namespace {

constexpr const char* kTag = "CYP_TURBO";

// Linux msm_kgsl.h UAPI (struct kgsl_device_getproperty is shared by GET/SETPROPERTY).
struct KgslDeviceGetProperty {
    unsigned int type;
    void* value;
    size_t sizebytes;
};
constexpr unsigned int kKgslPropPwrctrl = 0xE;
constexpr unsigned long kIoctlKgslSetProperty = _IOW(0x09, 0x32, KgslDeviceGetProperty);

// The launcher's start-up choice (game thread) and the in-game panel's switch (UI thread) both call in.
std::mutex g_turbo_mtx;
int g_kgsl_fd CYP_GUARDED_BY(g_turbo_mtx) = -1;
// Lock-free copies for the signal-safe restore: the descriptor (never closed once open) and whether the last
// successful switch turned turbo on.
std::atomic<int> g_restore_fd{-1};
std::atomic<bool> g_turbo_on{false};

// Raw IOCTL_KGSL_SETPROPERTY(PWRCTRL); 0 or errno. Async-signal-safe.
int set_pwrctrl(int fd, unsigned int pwrctrl) {
    KgslDeviceGetProperty prop{kKgslPropPwrctrl, &pwrctrl, sizeof(pwrctrl)};
    return ioctl(fd, kIoctlKgslSetProperty, &prop) == 0 ? 0 : errno;
}

}  // namespace

bool set_gpu_turbo(bool enable) {
    std::lock_guard lock(g_turbo_mtx);
    if (g_kgsl_fd < 0) {
        g_kgsl_fd = open("/dev/kgsl-3d0", O_RDWR | O_CLOEXEC);
        if (g_kgsl_fd < 0) {
            CYP_LOGE(kTag, "open(/dev/kgsl-3d0) failed: %s (errno %d)", strerror(errno), errno);
            return false;
        }
        g_restore_fd.store(g_kgsl_fd, std::memory_order_release);
        // Covers a guest exit() that never returns to the runner.
        std::atexit(restore_gpu_power_signal_safe);
    }
    // PWRCTRL value: 1 = normal power management, 0 = force the GPU on (turbo).
    unsigned int pwrctrl = enable ? 0u : 1u;
    if (const int err = set_pwrctrl(g_kgsl_fd, pwrctrl); err != 0) {
        CYP_LOGE(kTag, "IOCTL_KGSL_SETPROPERTY(PWRCTRL=%u) failed: %s (errno %d)", pwrctrl, strerror(err), err);
        return false;
    }
    g_turbo_on.store(enable, std::memory_order_release);
    CYP_LOGI(kTag, "GPU turbo %s (KGSL_PROP_PWRCTRL=%u)", enable ? "enabled" : "disabled", pwrctrl);
    return true;
}

void restore_gpu_power() {
    std::lock_guard lock(g_turbo_mtx);
    if (g_kgsl_fd < 0 || !g_turbo_on.load(std::memory_order_acquire)) return;
    if (const int err = set_pwrctrl(g_kgsl_fd, 1u); err != 0) {
        CYP_LOGE(kTag, "Restoring GPU power management (PWRCTRL=1) failed: %s (errno %d)", strerror(err), err);
        return;
    }
    g_turbo_on.store(false, std::memory_order_release);
    CYP_LOGI(kTag, "GPU turbo off at exit: normal power management restored (KGSL_PROP_PWRCTRL=1)");
}

void restore_gpu_power_signal_safe() {
    const int fd = g_restore_fd.load(std::memory_order_acquire);
    if (fd < 0 || !g_turbo_on.exchange(false, std::memory_order_acq_rel)) return;
    const int saved_errno = errno;
    set_pwrctrl(fd, 1u);
    errno = saved_errno;
}

}  // namespace cyport::gfx::vk
