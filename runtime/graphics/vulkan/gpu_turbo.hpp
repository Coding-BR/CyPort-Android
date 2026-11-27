#pragma once

namespace cyport::gfx::vk {

// Adreno "GPU turbo": asks the KGSL driver to keep the GPU powered at its top clock
// (KGSL_PROP_PWRCTRL = 0 through IOCTL_KGSL_SETPROPERTY on /dev/kgsl-3d0). The file descriptor stays
// open for the life of the process. Returns true when the ioctl succeeded; the result and errno are
// logged either way. May be switched while the game runs (in-game settings panel); any thread.
bool set_gpu_turbo(bool enable);

}  // namespace cyport::gfx::vk
