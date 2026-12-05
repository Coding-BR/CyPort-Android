#!/usr/bin/env python3
"""Builds the signed CyPort-Android APK (Kotlin launcher + JNI + C++20 runtime).

The toolchain (JDK, Android SDK / NDK, Kotlin compiler) is found or downloaded by tools/toolchain.py; nothing else
is needed besides Python 3.9+. Every build gets a new versionCode and versionName (0.1.<versionCode>-bringup),
written back into AndroidManifest.xml and build.gradle.kts; never reuse or lower one.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import toolchain  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "android-app"
WORK = ROOT / "work" / "apk_build"
OUT_APK = ROOT / "work" / "CyPort-Android.apk"
# The same build under a benchmark app's package name (--ludashi), installable next to the main one.
OUT_APK_LUDASHI = ROOT / "work" / "CyPort-Android-ludashi.apk"
# Object files and dependency lists survive between builds (WORK is wiped every time): only translation units whose
# source, headers or flags changed are compiled again.
OBJ_CACHE = ROOT / "work" / "obj_cache"
# Unstripped libraries of every build, for turning crash-log addresses into file:line:
#   llvm-addr2line -Cfie work/symbols/<version>/libcyport.so 0x<offset from "libcyport.so+0x...">
SYMBOLS_DIR = ROOT / "work" / "symbols"

TARGET = "--target=aarch64-linux-android34"
# CPU baseline of every native library (docs/runtime-audit.md, 3.8; android-app/CMakeLists.txt has the same flag). The
# NDK default is plain ARMv8.0, where each std::atomic read-modify-write / compare-exchange is a call into an outline
# helper (__aarch64_ldadd8_acq_rel, __aarch64_cas8_acq ...) that checks for LSE at run time. The game binary itself needs
# ARMv8.5, so every phone that can run it has LSE (v8.1) and RCpc (LDAPR): with them the compiler puts ldadd / cas /
# swp / ldapr inline. Covers C, C++ and the inline / top-level asm (same integrated assembler; it only accepts more).
ARCH_FLAGS = ["-march=armv8.2-a+lse+rcpc"]
CMAKE_LISTS = APP_DIR / "CMakeLists.txt"
RES_DIR = APP_DIR / "src" / "main" / "res"
# Licence texts shipped inside the APK (assets/licenses/): the APK carries GPL-3.0 code (libcyp_lsfg.so) and
# MIT / BSD / zlib / Apache-2.0 code whose notices must travel with the binary. (source in the repo, name in the APK)
LICENSE_FILES = [
    (ROOT / "LICENSE", "LICENSE.txt"),
    (ROOT / "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md"),
    (ROOT / "runtime" / "third_party" / "lsfg" / "LICENSE.bannerlator", "GPL-3.0.txt"),
    (ROOT / "runtime" / "third_party" / "dxbc" / "LICENSE.md", "DXVK-zlib.txt"),
]

# Set by configure_toolchain() from tools/toolchain.py (found on this machine or downloaded into .deps/).
TC: toolchain.Toolchain
CLANGXX = LLVM_STRIP = KOTLINC = KOTLIN_STDLIB = AAPT2 = D8 = ZIPALIGN = APKSIGNER = ADB = KEYTOOL = PLATFORM_JAR = \
    Path()


def configure_toolchain(tc: toolchain.Toolchain) -> None:
    global TC, CLANGXX, LLVM_STRIP, KOTLINC, KOTLIN_STDLIB, AAPT2, D8, ZIPALIGN, APKSIGNER, ADB, KEYTOOL, PLATFORM_JAR
    TC = tc
    # The compiler binary itself with --target (not the aarch64-...-clang++.cmd wrapper): arguments reach it unchanged.
    CLANGXX = tc.ndk_tool("clang++")
    LLVM_STRIP = tc.ndk_tool("llvm-strip")
    KOTLINC = tc.kotlinc
    KOTLIN_STDLIB = tc.kotlin_stdlib
    AAPT2 = tc.aapt2
    D8 = tc.d8
    ZIPALIGN = tc.zipalign
    APKSIGNER = tc.apksigner
    ADB = tc.adb
    KEYTOOL = tc.keytool
    PLATFORM_JAR = tc.platform_jar


MANIFEST = APP_DIR / "src" / "main" / "AndroidManifest.xml"
GRADLE_KTS = APP_DIR / "build.gradle.kts"
VERSION_NAME_PREFIX = "0.1."
VERSION_NAME_SUFFIX = "-bringup"


def run(cmd: list[str | Path], env: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    if env is None and globals().get("TC") is not None:
        env = TC.env()  # JAVA_HOME for the .bat / shell wrappers of d8, apksigner and kotlinc
    str_cmd = [str(c) for c in cmd]
    print(">>", " ".join(str_cmd))
    return subprocess.run(str_cmd, check=True, env=env)


def next_version() -> tuple[int, str]:
    """Каждый собранный APK получает новый versionCode (источник истины — AndroidManifest.xml)."""
    text = MANIFEST.read_text(encoding="utf-8")
    m = re.search(r'android:versionCode="(\d+)"', text)
    if not m:
        raise SystemExit(f"versionCode not found in {MANIFEST}")
    code = int(m.group(1)) + 1
    return code, f"{VERSION_NAME_PREFIX}{code}{VERSION_NAME_SUFFIX}"


def store_version(code: int, name: str) -> None:
    """Записывает версию в манифест и build.gradle.kts только после успешной сборки."""
    replacements = [
        (MANIFEST, r'android:versionCode="\d+"', f'android:versionCode="{code}"'),
        (MANIFEST, r'android:versionName="[^"]*"', f'android:versionName="{name}"'),
        (GRADLE_KTS, r"versionCode = \d+", f"versionCode = {code}"),
        (GRADLE_KTS, r'versionName = "[^"]*"', f'versionName = "{name}"'),
    ]
    for path, pattern, repl in replacements:
        text = path.read_text(encoding="utf-8")
        new_text, n = re.subn(pattern, repl, text, count=1)
        if n != 1:
            raise SystemExit(f"pattern {pattern!r} not found in {path}")
        path.write_text(new_text, encoding="utf-8")


def cmake_sources(target: str) -> list[Path]:
    """Sources of add_library(<target> SHARED ...) in android-app/CMakeLists.txt: the one list of what is built."""
    text = CMAKE_LISTS.read_text(encoding="utf-8")
    m = re.search(r"add_library\(\s*" + re.escape(target) + r"\s+SHARED\b(.*?)\)", text, re.S)
    if not m:
        raise SystemExit(f"add_library({target} SHARED ...) not found in {CMAKE_LISTS}")
    out: list[Path] = []
    for tok in re.findall(r'"([^"]+)"|(\S+)', m.group(1)):
        entry = tok[0] or tok[1]
        if entry.startswith("#"):
            continue
        if entry.startswith("${RUNTIME_DIR}/"):
            path = ROOT / "runtime" / entry[len("${RUNTIME_DIR}/"):]
        else:
            path = APP_DIR / entry
        if not path.is_file():
            raise SystemExit(f"{CMAKE_LISTS}: source of {target} not found: {path}")
        out.append(path)
    if not out:
        raise SystemExit(f"{CMAKE_LISTS}: add_library({target}) lists no sources")
    return out


def dep_files(dep_path: Path) -> list[Path] | None:
    """Prerequisites from a compiler -MMD file (None when it cannot be read: the unit is then rebuilt)."""
    try:
        text = dep_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    text = text.replace("\\\r\n", " ").replace("\\\n", " ")
    sep = text.find(": ")
    if sep < 0:
        return None
    deps = [d.replace("\\ ", " ") for d in re.split(r"(?<!\\)\s+", text[sep + 2:].strip()) if d]
    return [Path(d) for d in deps]


def compile_units(sources: list[Path], flags: list[str], per_file: dict[str, list[str]], tag: str) -> list[Path]:
    """Compiles what changed (source, any header it includes, or its command line), in parallel. Returns the objects."""
    obj_dir = OBJ_CACHE / tag
    obj_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    objs: list[Path] = []
    for src in sources:
        stem = f"{src.stem}_{hashlib.sha1(str(src).encode()).hexdigest()[:8]}"
        obj, dep, cmd_file = obj_dir / f"{stem}.o", obj_dir / f"{stem}.d", obj_dir / f"{stem}.cmd"
        cmd = [str(CLANGXX), TARGET, *flags, *per_file.get(src.name, []), "-c", str(src), "-o", str(obj),
               "-MMD", "-MF", str(dep)]
        objs.append(obj)
        fresh = obj.is_file() and cmd_file.is_file() and cmd_file.read_text(encoding="utf-8") == "\n".join(cmd)
        if fresh:
            deps = dep_files(dep)
            obj_time = obj.stat().st_mtime
            fresh = deps is not None and all(d.is_file() and d.stat().st_mtime <= obj_time for d in deps)
        if not fresh:
            jobs.append((src, cmd, cmd_file, obj))
    print(f">> {tag}: {len(sources) - len(jobs)} of {len(sources)} objects up to date, compiling {len(jobs)}")

    def compile_one(job):
        src, cmd, cmd_file, obj = job
        t0 = time.monotonic()
        if obj.exists():
            obj.unlink()
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if res.returncode == 0:
            cmd_file.write_text("\n".join(cmd), encoding="utf-8")
        return src, res, time.monotonic() - t0

    failed = False
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, (os.cpu_count() or 4) - 1)) as pool:
        for src, res, secs in pool.map(compile_one, jobs):
            print(f">> compiled {src.relative_to(ROOT)} ({secs:.0f} s)")
            output = (res.stdout + res.stderr).strip()
            if output:
                print(output)
            failed = failed or res.returncode != 0
    if failed:
        raise SystemExit("compilation failed")
    return objs


def link_and_strip(objs: list[Path], link_flags: list[str], name: str, version_name: str, out: Path) -> None:
    """Links work/symbols/<version>/<name> (with debug line tables) and writes the stripped copy to `out`."""
    sym_dir = SYMBOLS_DIR / version_name
    sym_dir.mkdir(parents=True, exist_ok=True)
    unstripped = sym_dir / name
    run([CLANGXX, TARGET, "-shared", *[str(o) for o in objs], *link_flags, "-o", unstripped])
    run([LLVM_STRIP, "--strip-unneeded", "-o", out, unstripped])
    print(f">> {name}: {out.stat().st_size} bytes in the APK, symbols in {unstripped}")


def build_lsfg(out: Path, version_name: str) -> None:
    """Compiles and links libcyp_lsfg.so from the add_library(cyp_lsfg ...) list of android-app/CMakeLists.txt."""
    third = ROOT / "runtime" / "third_party"
    dxbc_inc = [f"-I{third / 'dxbc' / 'include' / d}" for d in ("dxbc", "spirv", "util", "dxvk")]
    base = ["-std=c++17", "-O2", *ARCH_FLAGS, "-fPIC", "-fexceptions", "-frtti", "-fvisibility=hidden", "-w",
            "-DNDEBUG", "-gline-tables-only", "-fno-omit-frame-pointer"]
    sources = cmake_sources("cyp_lsfg")
    dxbc_src = [s for s in sources if (third / "dxbc") in s.parents]
    lsfg_src = [s for s in sources if s not in dxbc_src]
    objs = compile_units(dxbc_src, base + dxbc_inc, {}, "cyp_lsfg_dxbc")
    objs += compile_units(
        lsfg_src,
        base + dxbc_inc + [
            f"-I{third / 'lsfg'}",
            "-DVK_NO_PROTOTYPES=1",
            "-DVK_USE_PLATFORM_ANDROID_KHR",
            # The engine's __android_log_print lines go to the runtime's log (lsfg_log_redirect.h).
            "-include", str(third / "lsfg" / "lsfg_log_redirect.h"),
        ],
        {},
        "cyp_lsfg",
    )
    link_and_strip(objs, ["-static-libstdc++", "-llog", "-Wl,--no-undefined"], "libcyp_lsfg.so", version_name, out)


def manifest_package() -> str:
    m = re.search(r'<manifest[^>]*\spackage="([^"]+)"', MANIFEST.read_text(encoding="utf-8"), re.S)
    if not m:
        raise SystemExit(f"package not found in {MANIFEST}")
    return m.group(1)


def package_apk(tag: str, package: str, label: str | None, out_apk: Path, base_package: str, version_code: int,
                version_name: str, native_libs: list[Path], keystore: Path) -> None:
    """aapt2 link + dex + native libraries + zipalign + sign for one variant of the APK.

    A variant under another package name (the "ludashi" build) is the same code: aapt2 --rename-manifest-package
    changes the application id and keeps the class names (com.cyport.android.*, which the JNI symbols are named
    after). Two installed apps cannot declare the same provider authority, so the manifest copy of such a variant
    gets "<package>.logs" (LogFileProvider builds the same string from Context.packageName).
    """
    manifest = MANIFEST
    extra: list[str] = []
    if package != base_package:
        text = MANIFEST.read_text(encoding="utf-8")
        text, n = re.subn(r'android:authorities="[^"]*"', f'android:authorities="{package}.logs"', text)
        if n != 1:
            raise SystemExit(f"expected exactly one android:authorities in {MANIFEST}, found {n}")
        if label:
            text, n = re.subn(r'(<application\b[^>]*?android:label=")[^"]*(")', rf"\g<1>{label}\g<2>", text, count=1,
                              flags=re.S)
            if n != 1:
                raise SystemExit(f"android:label of <application> not found in {MANIFEST}")
        text, n_icon = re.subn(r'android:icon="@mipmap/ic_launcher"', 'android:icon="@mipmap/ic_launcher_ld"', text)
        text, n_round = re.subn(r'android:roundIcon="@mipmap/ic_launcher_round"',
                                'android:roundIcon="@mipmap/ic_launcher_ld_round"', text)
        if n_icon != 1 or n_round != 1:
            raise SystemExit(f"expected android:icon and android:roundIcon in {MANIFEST}")
        manifest = WORK / f"AndroidManifest.{tag}.xml"
        manifest.write_text(text, encoding="utf-8")
        extra = ["--rename-manifest-package", package]
    unaligned_apk = WORK / f"unaligned.{tag}.apk"
    aligned_apk = WORK / f"aligned.{tag}.apk"
    run([
        AAPT2,
        "link",
        "-I",
        str(PLATFORM_JAR),
        "--manifest",
        str(manifest),
        "--min-sdk-version",
        "31",
        "--target-sdk-version",
        "35",
        "--version-code",
        str(version_code),
        "--version-name",
        version_name,
        "--replace-version",
        # Launcher icon (res/) and the licence texts (assets/licenses/).
        "-R",
        str(WORK / "res.zip"),
        "--auto-add-overlay",
        "-A",
        str(WORK / "assets"),
        *extra,
        "-o",
        str(unaligned_apk),
    ])
    with zipfile.ZipFile(unaligned_apk, "a", compression=zipfile.ZIP_DEFLATED) as zf:
        for dex_file in sorted((WORK / "dex").glob("*.dex")):
            zf.write(dex_file, dex_file.name)
        for lib in native_libs:
            zf.write(lib, f"lib/arm64-v8a/{lib.name}")
    run([ZIPALIGN, "-f", "4", str(unaligned_apk), str(aligned_apk)])
    run([
        APKSIGNER,
        "sign",
        "--ks",
        str(keystore),
        "--ks-pass",
        "pass:android",
        "--key-pass",
        "pass:android",
        "--out",
        str(out_apk),
        str(aligned_apk),
    ])


def adb_device_state() -> tuple[str | None, str]:
    """(serial, state) of the first device adb lists; (None, reason) when there is none."""
    if not ADB.exists():
        return None, f"adb not found at {ADB}"
    try:
        out = subprocess.run([str(ADB), "devices"], capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired) as e:
        return None, f"adb devices failed: {e}"
    rows = [ln.split("\t") for ln in out.splitlines()[1:] if "\t" in ln]
    for serial, state in rows:
        if state.strip() == "device":
            return serial, "device"
    if rows:
        return None, f"{rows[0][0]} is '{rows[0][1].strip()}' (allow USB debugging on the phone)"
    return None, "no device connected"


def install_variants(variants: list[tuple[str, str, str | None, Path]], base_package: str, launch: str) -> None:
    """Installs every built APK on the connected phone; a missing phone is a note, not an error."""
    serial, state = adb_device_state()
    if serial is None:
        print(f"\nInstall skipped: {state}.")
        return
    for tag, package, _label, out_apk in variants:
        print(f"\n== Installing [{tag}] {package} on {serial} ==")
        run([ADB, "-s", serial, "install", "-r", str(out_apk)])
    tags = {tag: package for tag, package, _l, _o in variants}
    # "auto": the benchmark-named build when it was built (it is the one the test run is for), else the main one.
    target = ("ludashi" if "ludashi" in tags else "main") if launch == "auto" else launch
    if target in tags:
        # The activity class keeps its original package under a renamed application id.
        run([ADB, "-s", serial, "shell", "am", "start", "-n", f"{tags[target]}/{base_package}.MainActivity"])


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the tools' own output
    parser = argparse.ArgumentParser(description="Build the CyPort-Android APK")
    parser.add_argument("--deps-only", action="store_true",
                        help="Only check the toolchain and download what is missing; build nothing")
    parser.add_argument("--no-download", action="store_true",
                        help="Never download: fail with a hint when a tool is missing")
    parser.add_argument("--accept-licenses", action="store_true",
                        help="Answer 'y' to sdkmanager's Android SDK licence questions (only if you accept them)")
    parser.add_argument("--install", action="store_true",
                        help="Install the built APK(s) via adb when a phone is connected, then start the launcher")
    parser.add_argument("--launch", choices=["auto", "main", "ludashi", "none"], default="auto",
                        help="Which variant --install starts afterwards (auto: ludashi when built, else main)")
    parser.add_argument("--ludashi", action="store_true",
                        help="Also build the same APK under a benchmark app's package name (see --ludashi-package): "
                             "some vendor firmwares give full performance to known benchmark packages")
    parser.add_argument("--ludashi-package", default="com.ludashi.benchmark",
                        help="Package name of the second variant (default: com.ludashi.benchmark)")
    parser.add_argument("--clean", action="store_true", help="Drop the object cache: recompile every source")
    parser.add_argument("--validation-layer", type=Path, metavar="SO",
                        help="DEBUG builds only: put this arm64 libVkLayer_khronos_validation.so (Khronos "
                             "Vulkan-ValidationLayers Android release, Apache-2.0) into the APK; the marker file "
                             "cyport_vk_validation turns it on. Never for a release.")
    args = parser.parse_args()

    if args.deps_only:
        toolchain.ensure(download_missing=not args.no_download, accept_licenses=args.accept_licenses)
        print("Toolchain complete.")
        return 0

    version_code, version_name = next_version()
    # The version is the first line of every build log, and the runtime prints it first in every game log.
    print(f"== Building CyPort-Android {version_name} (versionCode {version_code}) ==")
    configure_toolchain(toolchain.ensure(download_missing=not args.no_download, accept_licenses=args.accept_licenses))

    if WORK.exists():
        shutil.rmtree(WORK)
    if args.clean and OBJ_CACHE.exists():
        shutil.rmtree(OBJ_CACHE)
    (WORK / "dex").mkdir(parents=True)
    (WORK / "lib" / "arm64-v8a").mkdir(parents=True)
    (WORK / "assets" / "licenses").mkdir(parents=True)

    # 1. Build libcyport.so (arm64-v8a). The source list is android-app/CMakeLists.txt (add_library(cyport ...)):
    # a file added there is built here too, so the two build descriptions cannot drift apart.
    common_flags = [
        "-std=c++20",
        "-O2",
        *ARCH_FLAGS,  # LSE atomics inline (see ARCH_FLAGS); libcyp_vkhook.so shares these flags
        "-Wall",
        "-Wextra",
        "-fPIC",
        # Line tables only: enough for llvm-addr2line on a crash address, cheap to produce, stripped from the APK.
        "-gline-tables-only",
        # The crash handler and the frame-stall sampler walk frame-pointer chains.
        "-fno-omit-frame-pointer",
        # Lock discipline checked at build time (runtime/core/thread_annotations.hpp): accesses to variables marked
        # CYP_GUARDED_BY without their mutex are warnings. The define teaches the analysis libc++'s mutex types.
        "-Wthread-safety",
        "-D_LIBCPP_ENABLE_THREAD_SAFETY_ANNOTATIONS",
        # Release build, like libcyp_lsfg.so and CMake's Release type. The runtime itself has no assert(); this covers
        # headers that use one (checked 2026-11-28, docs/optimization-audit-7.md, 4.2).
        "-DNDEBUG",
        f"-I{ROOT / 'runtime'}",
    ]
    so_out = WORK / "lib" / "arm64-v8a" / "libcyport.so"
    objs = compile_units(
        cmake_sources("cyport"),
        common_flags + [
            # Nothing interposes the runtime's exported symbols (the guest binds through SymbolResolver), so calls
            # between them may be direct and inlined. No (Thin)LTO: the objc_msgSend asm references symbols by name.
            "-fno-semantic-interposition",
        ],
        # The version string changes with every build: only the file that prints it sees it, the rest stays cached.
        {"cp2077_runner.cpp": [f"-DCYP_BUILD_VERSION_RAW={version_name}"]},
        "cyport",
    )
    link_and_strip(
        objs,
        [
            "-static-libstdc++",
            "-landroid",
            # No -lvulkan: Vulkan entry points come from a run-time chosen loader (vk_dispatch.hpp).
            "-ldl",
            "-laaudio",
            "-llog",
            # A source missing from the list must fail the link, not dlopen on the phone (0.1.26).
            "-Wl,--no-undefined",
        ],
        "libcyport.so",
        version_name,
        so_out,
    )

    # 1b. libcyp_vkhook.so: custom Vulkan driver hook (vk_driver_hook.cpp). Linked -z global so that
    # the private libvulkan copy binds android_load_sphal_library / android_dlopen_ext to it; no libc++.
    hook_out = WORK / "lib" / "arm64-v8a" / "libcyp_vkhook.so"
    hook_objs = compile_units(
        cmake_sources("cyp_vkhook"),
        common_flags + [
            "-fno-exceptions",
            "-fno-rtti",
            # Only the explicitly visibility("default") hooks are exported into the -z global scope.
            "-fvisibility=hidden",
            "-fvisibility-inlines-hidden",
        ],
        {},
        "cyp_vkhook",
    )
    link_and_strip(
        hook_objs,
        ["-nostdlib++", "-ldl", "-llog", "-Wl,-z,global", "-Wl,--no-undefined"],
        "libcyp_vkhook.so",
        version_name,
        hook_out,
    )

    # 1c. libcyp_lsfg.so: LSFG frame generation (third-party engine + DXBC translator, see android-app/CMakeLists.txt).
    # A library of its own with its own C++ runtime; libcyport.so opens it with dlopen when the player supplied a
    # Lossless.dll, so a build problem or a missing file here can never keep the game from starting.
    build_lsfg(WORK / "lib" / "arm64-v8a" / "libcyp_lsfg.so", version_name)

    # 2. Compile Kotlin sources into one jar (a jar, not loose .class files: their paths would overflow the Windows
    # command line of the d8 wrapper).
    kt_sources = sorted((APP_DIR / "src" / "main" / "kotlin").rglob("*.kt"))
    classes_jar = WORK / "classes.jar"
    run([
        KOTLINC,
        "-jvm-target",
        "17",
        "-classpath",
        str(PLATFORM_JAR),
        "-d",
        str(classes_jar),
        *[str(k) for k in kt_sources],
    ])

    # 3. Dex classes + kotlin-stdlib
    run([
        D8,
        "--lib",
        str(PLATFORM_JAR),
        "--min-api",
        "31",
        "--output",
        str(WORK / "dex"),
        str(classes_jar),
        str(KOTLIN_STDLIB),
    ])

    # 4. Resources (launcher icon) and the licence texts that travel inside the APK.
    run([AAPT2, "compile", "--dir", str(RES_DIR), "-o", str(WORK / "res.zip")])
    # The Kotlin standard library is dexed into the APK (Apache-2.0, sections 4(a) and 4(d)): its licence and NOTICE
    # come from the compiler distribution this build uses (kotlinc/license/), so they always match the stdlib.
    kotlin_licenses = [
        (TC.kotlin_home / "license" / "LICENSE.txt", "Kotlin-Apache-2.0.txt"),
        (TC.kotlin_home / "license" / "NOTICE.txt", "Kotlin-NOTICE.txt"),
    ]
    for src, name in LICENSE_FILES + kotlin_licenses:
        if not src.is_file():
            hint = (" (the Kotlin compiler in use has no license/ folder: point KOTLIN_HOME at an unpacked "
                    "kotlin-compiler zip from JetBrains)") if src.parent.name == "license" else ""
            raise SystemExit(f"licence file missing: {src}{hint}")
        shutil.copyfile(src, WORK / "assets" / "licenses" / name)
    # The launcher's own assets (android-app/src/main/assets/): game_files.tsv, the list of game files the launcher
    # checks before a start (tools/game_manifest.py writes it; names and sizes only, no game data).
    app_assets = APP_DIR / "src" / "main" / "assets"
    if not (app_assets / "game_files.tsv").is_file():
        raise SystemExit(f"missing {app_assets / 'game_files.tsv'}: run tools/game_manifest.py on a complete game folder")
    shutil.copytree(app_assets, WORK / "assets", dirs_exist_ok=True)

    # 5. Link APK resources/manifest via aapt2, bundle dex & .so, zipalign & sign. One compiled set of classes and
    # libraries goes into every variant: the variants differ only in the manifest (package name, label, authority).
    if args.validation_layer:
        if args.validation_layer.name != "libVkLayer_khronos_validation.so" or not args.validation_layer.is_file():
            raise SystemExit(f"--validation-layer: not a libVkLayer_khronos_validation.so: {args.validation_layer}")
        shutil.copy2(args.validation_layer, WORK / "lib" / "arm64-v8a" / args.validation_layer.name)
        print(f"DEBUG APK: Vulkan validation layer inside ({args.validation_layer.stat().st_size >> 20} MiB)")
    native_libs = sorted((WORK / "lib" / "arm64-v8a").glob("*.so"))
    keystore = ROOT / "work" / "debug.keystore"
    if not keystore.exists():
        run([
            KEYTOOL,
            "-genkeypair",
            "-v",
            "-keystore",
            str(keystore),
            "-alias",
            "androiddebugkey",
            "-keyalg",
            "RSA",
            "-keysize",
            "2048",
            "-validity",
            "10000",
            "-storepass",
            "android",
            "-keypass",
            "android",
            "-dname",
            "CN=CyPort-Android Debug,O=CyPort-Android,C=US",
        ])

    OUT_APK.parent.mkdir(parents=True, exist_ok=True)
    base_package = manifest_package()
    # (tag, package, launcher label, output file)
    variants = [("main", base_package, None, OUT_APK)]
    if args.ludashi:
        variants.append(("ludashi", args.ludashi_package, "CyPort LD", OUT_APK_LUDASHI))
    for tag, package, label, out_apk in variants:
        package_apk(tag, package, label, out_apk, base_package, version_code, version_name, native_libs, keystore)
    store_version(version_code, version_name)
    print()
    for tag, package, _label, out_apk in variants:
        print(f"Built signed APK [{tag}]: {out_apk} ({out_apk.stat().st_size} bytes), package {package}, "
              f"version {version_name} (versionCode {version_code})")

    if args.install:
        install_variants(variants, base_package, args.launch)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
