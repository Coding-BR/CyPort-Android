# Third-party notices

CyPort-Android's own code is under the MIT licence (`LICENSE`). This file lists third-party code that is part of the
repository or the APK, its licence, and where it is used. It also lists projects that were only studied as
references and contributed no code.

The APK carries these texts under `assets/licenses/`:

| File in the APK | Source in the repository / build |
|---|---|
| `LICENSE.txt` | `LICENSE` |
| `THIRD_PARTY_NOTICES.md` | this file |
| `GPL-3.0.txt` | `runtime/third_party/lsfg/LICENSE.bannerlator` |
| `DXVK-zlib.txt` | `runtime/third_party/dxbc/LICENSE.md` |
| `Kotlin-Apache-2.0.txt`, `Kotlin-NOTICE.txt` | `license/LICENSE.txt` and `license/NOTICE.txt` of the Kotlin compiler used for the build |

Not part of this project, and never in the repository or the APK: the game files of Cyberpunk 2077, the
`Lossless.dll` of Lossless Scaling, and any GPU driver the user installs. The user supplies these.

## Summary

| Component | Licence | Where | In the APK |
|---|---|---|---|
| LSFG frame-generation engine (from Bannerlator) | GPL-3.0 | `runtime/third_party/lsfg/` | yes, as the separate `libcyp_lsfg.so` |
| DXVK DXBC → SPIR-V translator 2.6.2 | zlib | `runtime/third_party/dxbc/` | yes, inside `libcyp_lsfg.so` |
| Khronos SPIR-V headers (`spirv.hpp`, `GLSL.std.450.h`) | Khronos (MIT-style) | `runtime/third_party/dxbc/include/spirv/thirdparty/` | compiled in |
| AMD FidelityFX Super Resolution 1 (EASU, RCAS) | MIT | `runtime/graphics/metal/shaders/fsr1_easu.frag`, `fsr1_rcas.frag`, `mtlfx_rcas.comp` | yes, as SPIR-V inside `libcyport.so` |
| Qualcomm Snapdragon Game Super Resolution 1 | BSD-3-Clause | `runtime/graphics/metal/shaders/sgsr1.frag` | yes, as SPIR-V inside `libcyport.so` |
| Qualcomm Snapdragon Game Super Resolution 2 | BSD-3-Clause | `runtime/graphics/metal/shaders/sgsr2_convert.comp`, `sgsr2_upscale.comp` | yes, as SPIR-V inside `libcyport.so` |
| Kotlin standard library | Apache-2.0 | dexed from the Kotlin compiler distribution | yes, in `classes.dex` |
| LLVM libc++ / libc++abi (Android NDK) | Apache-2.0 WITH LLVM-exception | statically linked | yes, in every `.so` |
| CyPort (Thijs2004/CyPort) | MIT | reference and specification; see below | no code |
| libadrenotools, liblinkernsbypass | BSD-2-Clause | technique reference only | no code |
| Mesa (Turnip, ir3) | MIT | reference only | no code |

---

## LSFG frame-generation engine: GPL-3.0

- Where: `runtime/third_party/lsfg/`. It is built into its own library, `libcyp_lsfg.so`. The runtime (`libcyport.so`)
  does not link against it. It loads the library with `dlopen` only when the user has chosen a `Lossless.dll`, and
  talks to it only through the C functions in `lsfg_bridge.h`.
- Origin: ported from Bannerlator (<https://github.com/The412Banner/bannerlator>, GPL-3.0,
  `app/src/main/cpp/winlator/lsfg`). Bannerlator credits, among others, Winlator, lsfg-vk, WinNative and the Eden
  emulator. `runtime/third_party/README.md` lists the changes made here.
- Licence: GNU General Public License, version 3. The full text is in `runtime/third_party/lsfg/LICENSE.bannerlator`,
  and in the APK as `assets/licenses/GPL-3.0.txt`.
- Source: the complete source of `libcyp_lsfg.so`, and the build script that produces it (`tools/build_apk.py`,
  `build_lsfg`), are in this repository.
- The Lossless Scaling shaders are not included. They are read at run time from the user's own copy of `Lossless.dll`
  (Lossless Scaling on Steam, app 993090).

## DXVK DXBC → SPIR-V translator: zlib

- Where: `runtime/third_party/dxbc/`. This is DXVK's shader translator (v2.6.2), split out into a standalone library
  (the repository it was taken from says: "This GitHub repo hosts the files for running DXVK's shader translation
  independently of DXVK"). The LSFG engine uses it to translate the shaders in `Lossless.dll`.
- Original project: DXVK, <https://github.com/doitsujin/dxvk>.
- Changes: none to the sources (only a `.gitignore` was removed).

```
                  Copyright (c) 2017 Philip Rebohle
                  Copyright (c) 2019 Joshua Ashton
                  Copyright (c) 2019 Robin Kertels
                  Copyright (c) 2023 Jeffrey Ellison

                          zlib/libpng license

This software is provided 'as-is', without any express or implied
warranty. In no event will the authors be held liable for any damages
arising from the use of this software.

Permission is granted to anyone to use this software for any purpose,
including commercial applications, and to alter it and redistribute it
freely, subject to the following restrictions:

– The origin of this software must not be misrepresented; you must not
  claim that you wrote the original software. If you use this software
  in a product, an acknowledgment in the product documentation would be
  appreciated but is not required.

– Altered source versions must be plainly marked as such, and must not
  be misrepresented as being the original software.

– This notice may not be removed or altered from any source distribution.
```

## Khronos SPIR-V headers

- Where: `runtime/third_party/dxbc/include/spirv/thirdparty/spirv.hpp` and `GLSL.std.450.h`, shipped with the DXVK
  translator above.

```
Copyright (c) 2014-2024 The Khronos Group Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and/or associated documentation files (the "Materials"),
to deal in the Materials without restriction, including without limitation
the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Materials, and to permit persons to whom the
Materials are furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Materials.

MODIFICATIONS TO THIS FILE MAY MEAN IT NO LONGER ACCURATELY REFLECTS KHRONOS
STANDARDS. THE UNMODIFIED, NORMATIVE VERSIONS OF KHRONOS SPECIFICATIONS AND
HEADER INFORMATION ARE LOCATED AT https://www.khronos.org/registry/

THE MATERIALS ARE PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
FROM,OUT OF OR IN CONNECTION WITH THE MATERIALS OR THE USE OR OTHER DEALINGS
IN THE MATERIALS.
```

## AMD FidelityFX Super Resolution 1: MIT

- Where: `runtime/graphics/metal/shaders/fsr1_easu.frag` (EASU upscaling) and `fsr1_rcas.frag` (RCAS sharpening) are
  GLSL ports of the algorithm in AMD's `ffx_fsr1.h`. `mtlfx_rcas.comp` adapts RCAS to linear HDR input. They are
  compiled to SPIR-V and embedded in `libcyport.so`. They power the "AMD FSR 1" output upscaler and the sharpening of
  the game's MetalFX upscaler path.
- Original: AMD FidelityFX FSR 1.0, <https://github.com/GPUOpen-Effects/FidelityFX-FSR>.

```
Copyright (c) 2021 Advanced Micro Devices, Inc. All rights reserved.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
```

## Qualcomm Snapdragon Game Super Resolution 1: BSD-3-Clause

- Where: `runtime/graphics/metal/shaders/sgsr1.frag` is a GLSL port of the algorithm of Qualcomm's
  `sgsr_shader_mobile`. It is compiled to SPIR-V and embedded in `libcyport.so`, and powers the "Snapdragon GSR 1"
  output upscaler.
- Original: Snapdragon Game Super Resolution, <https://github.com/SnapdragonStudios/snapdragon-gsr>.

```
Copyright (c) 2023, Qualcomm Innovation Center, Inc. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Qualcomm Snapdragon Game Super Resolution 2: BSD-3-Clause

- Where: `runtime/graphics/metal/shaders/sgsr2_convert.comp` and `sgsr2_upscale.comp` are adapted from the two-pass
  compute variant of SGSR 2 (`sgsr/v2/include/glsl_2_pass_cs/`, commit d926f07). The changes are listed in the header
  of each file: the game's MetalFX inputs (reversed-Z depth, full-screen motion vectors), dynamic resolution, NaN
  cleaning, push constants instead of the uniform buffer, the five-sample path only. They are compiled to SPIR-V and
  embedded in `libcyport.so`, and power the "SGSR 2" choice of the game's MetalFX upscaler.
- Original: Snapdragon Game Super Resolution, <https://github.com/SnapdragonStudios/snapdragon-gsr>.

```
Copyright (c) 2024, Qualcomm Innovation Center, Inc. All rights reserved.
SPDX-License-Identifier: BSD-3-Clause

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Kotlin standard library: Apache-2.0

- Where: the launcher and the in-game overlay are written in Kotlin. The build dexes `kotlin-stdlib.jar`, from the
  Kotlin compiler it builds with, into the APK.
- Copyright JetBrains s.r.o. and Kotlin Programming Language contributors. <https://github.com/JetBrains/kotlin>
- Licence: Apache License, Version 2.0, <https://www.apache.org/licenses/LICENSE-2.0>. The build copies the licence
  and the NOTICE file of the compiler distribution it uses into the APK (`Kotlin-Apache-2.0.txt`,
  `Kotlin-NOTICE.txt`).

## LLVM libc++ and libc++abi: Apache-2.0 WITH LLVM-exception

- Where: every native library is linked with `-static-libstdc++` against the Android NDK's libc++.
- Licence: Apache License v2.0 with LLVM Exceptions, <https://llvm.org/LICENSE.txt>. The LLVM exception allows
  portions of the runtime that are embedded in object code to be redistributed without the attribution requirements
  of the Apache licence. They are listed here for completeness.

---

## Projects used as references (no code copied)

### CyPort: MIT

CyPort (<https://github.com/Thijs2004/CyPort>) runs the macOS build of Cyberpunk 2077 on iOS. CyPort-Android is a
separate project for Android. It reuses none of CyPort's iOS code (Swift launcher, UIKit, direct Metal). It does use
CyPort as a technical specification: its approach to retargeting load commands, the list of AppKit / IOKit /
CoreAudio classes and stubs the game needs, and its ideas for memory patches, worker threads and input. In particular:

- `tools/android_retarget.py` follows the method of CyPort's `tools/ios_retarget.py`: parse the load commands, and
  check the expected bytes before every patch;
- the GOG Galaxy SignIn timeout shim in `runtime/loader/symbol_resolver.cpp` follows CyPort's idea of not waiting for a
  desktop client that is not there.

CyPort's licence notice is reproduced below for those adapted parts:

```
MIT License

Copyright (c) 2026 Thijs Mussig

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### libadrenotools and liblinkernsbypass: BSD-2-Clause

<https://github.com/bylaws/libadrenotools> and <https://github.com/bylaws/liblinkernsbypass>. The custom Vulkan driver
loader (`runtime/graphics/vulkan/vk_driver_loader.cpp`, `vk_driver_hook.cpp`, `vk_unique_dlopen.hpp`) uses the same
technique: load a driver package from the app's storage past the linker namespace, and hook its dependencies. It is an
independent implementation. The driver package format it accepts (a `.zip` with `meta.json`) is the adrenotools
format.

### Mesa: MIT

<https://gitlab.freedesktop.org/mesa/mesa>. The source of the Turnip Vulkan driver and the ir3 shader compiler was read
to explain driver behaviour and to name the `TU_DEBUG`, `TU_AUTOTUNE_ALGO` and `IR3_SHADER_DEBUG` options the
launcher offers. No Mesa code is in this repository. Turnip drivers are installed by the user.

### Others

- Bannerlator's environment-variable editor (`EnvVarsEditor.kt`) is the source of the "Bannerlator preset" and of the
  two old-Turnip `TU_DEBUG` flags listed in the launcher (`noconform`, `deck_emu`). These are flag names only.
- The Metal, MetalFX, Objective-C runtime and Darwin interfaces that the runtime provides are written from scratch,
  following what the game binary actually imports (`tools/macho_inspect.py`). No Apple code is in this repository.
