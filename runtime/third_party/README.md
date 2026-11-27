# runtime/third_party: code from other projects

The project rule is to write the runtime from scratch and not to pull in heavy dependencies (`AGENTS.md`, item 2.1).
This folder holds the one exception, made at the project owner's explicit request: frame generation (LSFG, and the
WFG and Win-FG engines). To keep the exception contained, the LSFG code:

- is built into a **separate** library, `libcyp_lsfg.so` (target `cyp_lsfg` in `android-app/CMakeLists.txt`,
  `build_lsfg` in `tools/build_apk.py`);
- is **not linked** with `libcyport.so`. The runtime opens it with `dlopen` only when the launcher has passed the path
  of a `Lossless.dll` (`runtime/graphics/framegen/lsfg_host.cpp`), and talks to it only through the C functions
  `lsfgb_*` (`lsfg/lsfg_bridge.h`);
- contains no Lossless Scaling shaders. They are read from the user's own `Lossless.dll` (Steam, app 993090), which
  is in neither the repository nor the APK.

WFG and Win-FG are kept apart the same way, in a second library, `libcyp_flowfg.so` (target `cyp_flowfg`,
`build_flowfg` in `tools/build_apk.py`). The runtime opens it with `dlopen` when the player picks one of these
engines and talks to it only through the C functions `ffgb_*` (`flowfg/flowfg_bridge.h`). Both engines bring their
own compute shaders (as SPIR-V in headers) and need no files from the player. Both are MIT, so this library has no
GPL code.

| Folder | What it is | Where it comes from | Licence |
|---|---|---|---|
| `lsfg/` | The frame-generation engine: the LSFG 3.1 shader chain (alpha / beta / gamma / delta / generate), the pacer, the `Lossless.dll` parser, the shader cache | A port of Bannerlator (`The412Banner/bannerlator`, `app/src/main/cpp/winlator/lsfg`), taken from the project owner's nx2android port (`dm/third_party/lsfg`). It goes back to lsfg-vk / WinNative / Eden | **GPL-3.0** (`lsfg/LICENSE.bannerlator`) |
| `dxbc/` | DXVK's DXBC → SPIR-V translator (v2.6.2, split out into a standalone library) | The same port (`dm/third_party/dxbc`) | zlib (`dxbc/LICENSE.md`) |
| `wfg/` | WFG: a DIS optical-flow interpolator (inverse search, densify, variational refinement, splat / fill, interpolate) with its own pacer; an optional Farnebäck flow path (`vkr_dis.c`, `wfg_engine.*`, shaders in `shaders/`, SPIR-V headers in `gen/`) | Bannerlator (`The412Banner/Bannerlator`, `app/src/main/cpp/winlator/wfg`, commit `4e42eda9`); written for WinNative by qwertypower | **MIT** (`wfg/LICENSE.wfg`) |
| `winfg/` | Win-FG: a block-matching optical-flow interpolator after AMD FidelityFX FSR 3 Optical Flow (model 4: two-way flow with an occlusion gate), luma pyramids, global motion, synthesis (`framegen.*`, `record_impl.inc`, `winfg_engine.*`, shaders as SPIR-V in `embedded_shaders.hpp`) | Bannerlator (same commit, `app/src/main/cpp/winlator/winfg`), by The412Banner | **MIT** (`winfg/LICENSE.win-fg`); the adapted FidelityFX passes: MIT, AMD (`winfg/NOTICE_FIDELITYFX_OPTICALFLOW.md`) |
| `flowfg/` | The bridge between the runtime and these two engines: the `ffgb_*` C API, the Vulkan function table, the log redirect | Written for CyPort-Android | MIT (the project's own `LICENSE`) |

## Changes from the original sources

- `lsfg/lsfg_bridge.h`, `lsfg/lsfg_bridge.cpp`: rewritten for CyPort-Android.
  - `lsfgb_start(dll, cache)` is given its paths explicitly. The original looked for `Lossless.dll` in the data
    folder.
  - `lsfgb_generate` takes a target index, so several generated frames fit in one command buffer.
  - `lsfgb_set_log` sets a receiver for log lines.
  - Translator exceptions are caught.
  - The "Vulkan 1.1 through extensions" path is off: the host only enables the needed features on 1.2+.
- `lsfg/lsfg_log_redirect.h`: new. It is force-included into every file in `lsfg/` and sends `__android_log_print`
  to the runtime's log (tags `CYP_FG/<engine tag>`).
- `lsfg/lsfg_bridge.cpp` also has `#undef __android_log_print` after its includes, so its own logcat fallback is the
  real function and not the redirect (which would call itself).
- The other files in `lsfg/`, and all of `dxbc/`, are unchanged. Only a `.gitignore` was removed from `dxbc/`.

Every change in `wfg/` and `winfg/` is marked `[CyPort-Android]` in the source. The reason for most of them: the
CyPort-Android host records the generated frames into the game's own command buffers, keeps several frames in flight
and waits for no fence. State that an engine rewrites on every call can then still be in use by a command buffer the
GPU has not run yet.

- `winfg/record_impl.inc`:
  - each `record()` takes the next of `kRecSlots` (16) slots for what it writes per call: the two luma descriptor
    sets, the synthesis set and its UBO. Upstream rewrote one set of these on every call, under command buffers the
    GPU had not run yet;
  - `synthOnly`: the second generated frame of 3x only runs the synthesis at the new alpha, reusing the pair's flow
    from the record just before;
  - `ensureScratch` frees the previous scratch (UBOs, descriptor sets) before it rebuilds after a resize. Upstream
    leaked them;
  - the luma pyramids are sampled through the NEAREST sampler when `g_r32fLinear` is false.
- `winfg/framegen.hpp`, `winfg/framegen.cpp`:
  - `g_r32fLinear` and a NEAREST sampler for the R32_SFLOAT luma pyramids. Linear filtering of R32_SFLOAT is an
    optional format feature, and Mesa Turnip on the Adreno 825 lacks it. Sampling it linearly lost the device in the
    Hogwarts Legacy port, whose fix this is. The bridge sets the flag from the format's properties;
  - `kGmSlots` 8 (upstream 3): one global-motion readback slot per game frame, more than the frames in flight;
  - the descriptor pool holds 512 sets (upstream 256), with matching type counts;
  - `record()` gained the `synthOnly` parameter.
- `winfg/winfg_engine.cpp`: the generated frames after the first pass `synthOnly`.
- `winfg/vk_dispatch.hpp`: `<vulkan/vk_layer.h>` only when built as a layer (`WINFG_IS_LAYER`); the NDK has no such
  header.
- `winfg/winfg_vkd.cpp`, `wfg/wfg_engine.cpp`: they include `flowfg/flowfg_host_table.h`, the function table the
  bridge fills, in place of Bannerlator's layer dispatch.
- `wfg/wfg_engine.h`, `wfg/wfg_engine.cpp`: `reset()` (forget the history after the frames' size or the swapchain
  changed).
- The shaders and their SPIR-V headers, `vkr_dis.c`, `config.hpp` and the other files are unchanged. WFG still reads
  its `WFG_*` environment variables and the property `debug.winnative.wfg.engine`; the host sets none of them.

## What this means for the licence

The engine is under GPL-3.0. The APK built by `tools/build_apk.py` contains `libcyp_lsfg.so`, so anyone who
distributes that APK must meet the GPL-3.0 terms for this library:

- **licence text:** it travels inside the APK, in `assets/licenses/GPL-3.0.txt`;
- **corresponding source:** the library's complete source, and the script that builds it, are in this repository.

The rest of the project is MIT-licensed. MIT is compatible with GPL-3.0, so if the APK as a whole is treated as one
combined work, it can be distributed under GPL-3.0 terms, and the MIT parts stay usable under MIT on their own.

To distribute an APK without GPL code, leave the library out: remove the `build_lsfg` call from
`tools/build_apk.py`. The runtime then writes `dlopen(libcyp_lsfg.so) failed` to the log and keeps working, without
LSFG frame generation. WFG and Win-FG (`libcyp_flowfg.so`) are MIT and stay available.

`libcyp_flowfg.so` is MIT throughout: WFG (qwertypower / DEVAR Entertainment), Win-FG (The412Banner) and the adapted
FidelityFX passes (AMD). Their texts travel in the APK as `assets/licenses/WFG-MIT.txt`, `Win-FG-MIT.txt` and
`FidelityFX-OpticalFlow-NOTICE.md`. Bannerlator as a whole is GPL-3.0, but these two folders carry their own MIT
licences, and only these folders were taken.

`THIRD_PARTY_NOTICES.md` in the repository root lists every third-party component.
