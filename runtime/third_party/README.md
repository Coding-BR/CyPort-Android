# runtime/third_party: code from other projects

The project rule is to write the runtime from scratch and not to pull in heavy dependencies.
This folder holds the one exception, made at the project owner's explicit request: LSFG frame generation. To keep
the exception contained, the LSFG code:

- is built into a **separate** library, `libcyp_lsfg.so` (target `cyp_lsfg` in `android-app/CMakeLists.txt`,
  `build_lsfg` in `tools/build_apk.py`);
- is **not linked** with `libcyport.so`. The runtime opens it with `dlopen` only when the launcher has passed the path
  of a `Lossless.dll` (`runtime/graphics/framegen/lsfg_host.cpp`), and talks to it only through the C functions
  `lsfgb_*` (`lsfg/lsfg_bridge.h`);
- contains no Lossless Scaling shaders. They are read from the user's own `Lossless.dll` (Steam, app 993090), which
  is in neither the repository nor the APK.

The WFG and Win-FG engines (`wfg/`, `winfg/` and the bridge `flowfg/`, built into `libcyp_flowfg.so`) were here from
0.1.209 to 0.1.234. They were removed in 0.1.235 at the project owner's request, together with the `fg_engine`
setting; LSFG is again the only engine in this folder.

| Folder | What it is | Where it comes from | Licence |
|---|---|---|---|
| `lsfg/` | The frame-generation engine: the LSFG 3.1 shader chain (alpha / beta / gamma / delta / generate), the pacer, the `Lossless.dll` parser, the shader cache | A port of Bannerlator (`The412Banner/bannerlator`, `app/src/main/cpp/winlator/lsfg`), taken from the project owner's nx2android port (`dm/third_party/lsfg`). It goes back to lsfg-vk / WinNative / Eden | **GPL-3.0** (`lsfg/LICENSE.bannerlator`) |
| `dxbc/` | DXVK's DXBC → SPIR-V translator (v2.6.2, split out into a standalone library) | The same port (`dm/third_party/dxbc`) | zlib (`dxbc/LICENSE.md`) |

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

## What this means for the licence

The engine is under GPL-3.0. The APK built by `tools/build_apk.py` contains `libcyp_lsfg.so`, so anyone who
distributes that APK must meet the GPL-3.0 terms for this library:

- **licence text:** it travels inside the APK, in `assets/licenses/GPL-3.0.txt`;
- **corresponding source:** the library's complete source, and the script that builds it, are in this repository.

The rest of the project is MIT-licensed. MIT is compatible with GPL-3.0, so if the APK as a whole is treated as one
combined work, it can be distributed under GPL-3.0 terms, and the MIT parts stay usable under MIT on their own.

To distribute an APK without GPL code, leave the library out: remove the `build_lsfg` call from
`tools/build_apk.py`. The runtime then writes `dlopen(libcyp_lsfg.so) failed` to the log and keeps working, without
LSFG frame generation (the game's MetalFX frame generation keeps its own generators, all but the LSFG one).

`THIRD_PARTY_NOTICES.md` in the repository root lists every third-party component.
