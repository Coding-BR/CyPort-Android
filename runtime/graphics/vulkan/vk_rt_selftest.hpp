#pragma once

#include <functional>
#include <string>

namespace cyport::gfx::vk {

struct VkDriverConfig;

// Ray tracing self-test of a Vulkan driver (docs/raytracing.md): may the game be told that this device traces rays?
// Ray tracing is on by default since 0.1.179, but drivers that advertise VK_KHR_ray_query differ in what they can
// build: Mesa Turnip v27.0.0-20261123-A8xx stalls ~10 s in every structure build above 8192 leaves and returns an
// empty structure, DD-Turnip v0.9.1 and Qualcomm's driver build them (tools/qgl_probe/turnip_rt_checks.py). The test
// builds a bottom-level structure of 9248 triangles and a top-level one of 9000 instances, traces 18000 rays with
// one query object and checks every hit. It runs in a separate process with a deadline per step, so a driver that
// hangs or crashes costs that process, not the game. The verdict is kept per driver (file identity) in
// `cache_file`; an inconclusive run (the test process ended before the device existed) is not kept.
//
// The test process is a fresh Android process (RtSelftestService, ":rtselftest"), not a fork() of the game: in a
// forked child of an app process libbinder aborts on first use ("libbinder ProcessState can not be used after
// fork"), and the system libvulkan reports GPU statistics over binder in vkCreateInstance / vkCreateDevice, so every
// forked test died with SIGABRT during device creation (0.1.179-0.1.183, logs 213044..220507, all drivers).
struct RtSelftestResult {
    bool usable = false;      // the game may use ray tracing on this driver
    bool from_cache = false;  // verdict of an earlier run
    bool conclusive = false;  // false: ray tracing stays off for this run only, the next run tests again
    std::string detail;       // one line for the log
};

// Starts the test process, which calls run_rt_selftest_child(driver, progress_file); false = it could not be started.
using RtSelftestSpawnFn =
    std::function<bool(const std::string& driver_dir, const std::string& driver_lib, const std::string& progress_file)>;

RtSelftestResult run_rt_selftest(const VkDriverConfig& driver, const std::string& cache_file,
                                 const RtSelftestSpawnFn& spawn);

// Body of the test process: appends "<pid>\n", one letter per step and the verdict line to progress_file (the game
// follows the file), then ends the process with _exit(0).
[[noreturn]] void run_rt_selftest_child(const VkDriverConfig& driver, const std::string& progress_file);

}  // namespace cyport::gfx::vk
