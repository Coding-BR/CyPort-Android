#pragma once

#include <cstdint>

namespace cyport::gfx::vk::perf_hint {

// Android ADPF (APerformanceHintManager, API 33+, looked up in libandroid at run time) for the game's frame threads:
// docs/optimization-audit-4.md P1: 0.1.193-0.1.197 opt-in by the marker file cyport_adpf, since 0.1.198 a setting of
// the launcher and the in-game panel (off by default, switchable while the game runs). The world is GPU-bound, so
// the goal is energy and heat, not fps: the session's target is the GPU time of a frame (a little less), the reported
// actual time is the CPU part of the frame (the frame period minus the runtime's own pacing waits), so the CPU
// governor may lower the clocks while the CPU still finishes ahead of the GPU.

// The setting (CyPortJni.nativeSetAdpf); `power_efficient` = also APerformanceHint_setPreferPowerEfficiency (API
// 35). Any thread, before or while the game runs: the next present opens, closes or adjusts the session.
void configure(bool on, bool power_efficient);

// A wait or sleep of the runtime's frame pacing on the committing thread (in-flight wait, low-latency delay, fps
// limit, drawable acquire), in nanoseconds.
void note_wait(int64_t ns);

// Every present, on the committing thread, serialised by the caller. `now_ns`: steady clock (CLOCK_MONOTONIC);
// `gpu_busy_total_ns`: the runtime's running total of GPU busy time.
void on_present(int64_t now_ns, uint64_t gpu_busy_total_ns);

// AThermal_getThermalHeadroom(10 s forecast), NaN when unavailable. At most once a second (the API's own limit).
float thermal_headroom();

}  // namespace cyport::gfx::vk::perf_hint
