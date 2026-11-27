#include "gpu_turbo.hpp"

#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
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

}  // namespace

bool set_gpu_turbo(bool enable) {
    std::lock_guard lock(g_turbo_mtx);
    if (g_kgsl_fd < 0) {
        g_kgsl_fd = open("/dev/kgsl-3d0", O_RDWR | O_CLOEXEC);
        if (g_kgsl_fd < 0) {
            CYP_LOGE(kTag, "open(/dev/kgsl-3d0) failed: %s (errno %d)", strerror(errno), errno);
            return false;
        }
    }
    // PWRCTRL value: 1 = normal power management, 0 = force the GPU on (turbo).
    unsigned int pwrctrl = enable ? 0u : 1u;
    KgslDeviceGetProperty prop{kKgslPropPwrctrl, &pwrctrl, sizeof(pwrctrl)};
    if (ioctl(g_kgsl_fd, kIoctlKgslSetProperty, &prop) != 0) {
        CYP_LOGE(kTag, "IOCTL_KGSL_SETPROPERTY(PWRCTRL=%u) failed: %s (errno %d)", pwrctrl, strerror(errno), errno);
        return false;
    }
    CYP_LOGI(kTag, "GPU turbo %s (KGSL_PROP_PWRCTRL=%u)", enable ? "enabled" : "disabled", pwrctrl);
    return true;
}

}  // namespace cyport::gfx::vk
