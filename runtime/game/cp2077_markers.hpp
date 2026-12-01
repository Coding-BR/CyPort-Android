#pragma once

// Developer switches from marker files, read once when the game starts (docs/marker_files.md; docs/runtime-audit.md
// V10). The launcher's settings arrive in RunnerConfig; these are the files a developer creates by hand: empty files
// (or files with a few words) next to the game folder, and command files in the log folder. Every file the runner
// reads at start is read here, in one place; command files watched while the game runs (cyport_probe, the live part
// of cyport_cvars.txt) stay with their modules.

#include <cstdint>
#include <string>
#include <vector>

namespace cyport::game {

struct MarkerSettings {
    std::string marker_dir;  // the folder that holds the game folder: where the cyport_* markers are looked for

    // --- Markers next to the game folder ---
    // cyport_gpu_breadcrumbs: forensic GPU breadcrumbs (DEVICE_LOST hunting); also on for one run after a lost
    // device (<log dir>/cyport_breadcrumbs_next_run, left by the runtime and deleted here).
    bool gpu_breadcrumbs = false;
    bool no_autorelease = false;   // cyport_no_autorelease: -autorelease is a no-op again (before 0.1.96)
    bool no_qos = false;           // cyport_no_qos: Darwin QoS classes are not mapped to thread priorities
    bool gbuffer_null_fs = false;  // cyport_gbuffer_null_fs: G-buffer fragment shaders replaced (measurement)
    bool gbuffer_null_vs = false;  // cyport_gbuffer_null_vs: G-buffer vertex shaders replaced too (measurement)
    bool heap_placement = false;   // cyport_heap_placement: MTLHeap resources placed in the heap's blocks
    bool heap_aliasing = false;    //   ... with the word "alias": makeAliasable gives memory back to the heap
    bool texture_pool = true;      // cyport_no_texture_pool = false: one allocation per texture (P10)
    // cyport_relaxed_precision: RelaxedPrecision experiment. Without the file the default list below; with it, the
    // file's words (empty = every fragment and compute shader); "off" / "none" turns it off.
    bool relaxed_precision = true;
    std::string relaxed_shaders = "fs:8b3c fs:9f78 fs:7249";
    uint32_t sync_test_sites = 0;   // cyport_sync_test words (MetalDebugOptions::sync_test_sites)
    bool sync_test_serial = false;  //   ... the word "serial"
    bool depth_clamp = true;        // cyport_no_depth_clamp = false: setDepthClipMode:Clamp ignored
    uint32_t shader_quirks = 0;     // cyport_shader_quirks: Qualcomm shader variants (MetalDebugOptions bits)
    bool prerotate = true;          // cyport_no_prerotate = false: the compositor rotates every frame
    bool raw_galaxy = false;        // cyport_raw_galaxy: guest libGalaxy.dylib instead of the offline GOG shim
    bool turnip_gmem = false;       // cyport_turnip_gmem: Turnip chooses GMEM / sysmem itself (no TU_DEBUG sysmem)

    // --- Files in the log folder ---
    std::vector<std::string> game_args;  // cyport_game_args.txt: extra command-line arguments, one per line
    std::string cvar_commands;           // path of cyport_cvars.txt (cp2077_cvars reads it); empty without a log
};

// Reads every marker and start-up command file once and logs each one that is present. `game_root`: the game folder
// (the markers sit next to it); `log_dir`: the folder of the log file, empty when there is none.
MarkerSettings read_marker_settings(const std::string& game_root, const std::string& log_dir);

}  // namespace cyport::game
