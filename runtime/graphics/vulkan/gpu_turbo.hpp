#pragma once

namespace cyport::gfx::vk {

// Adreno "GPU turbo": asks the KGSL driver to keep the GPU powered at its top clock
// (KGSL_PROP_PWRCTRL = 0 through IOCTL_KGSL_SETPROPERTY on /dev/kgsl-3d0). The file descriptor stays
// open for the life of the process. Returns true when the ioctl succeeded; the result and errno are
// logged either way. May be switched while the game runs (in-game settings panel); any thread.
bool set_gpu_turbo(bool enable);

// KGSL_PROP_PWRCTRL is a property of the GPU device, not of the descriptor: the kernel does not undo it when the
// process ends, so turbo left on keeps the GPU at its top clock after the game is gone. These put the GPU back
// under normal power management (PWRCTRL = 1) when turbo is on and do nothing otherwise.
// restore_gpu_power: normal exit of the runner (locks, logs). Also registered with atexit by set_gpu_turbo.
void restore_gpu_power();
// Async-signal-safe (one ioctl on the descriptor opened earlier, no lock, no log): crash and SIGTERM handlers.
void restore_gpu_power_signal_safe();

}  // namespace cyport::gfx::vk
