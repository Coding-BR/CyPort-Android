#!/usr/bin/env python3
"""Builds the Stage 3 Mach-O loader tests and runs them on the Android device connected over adb.

The Android SDK / NDK is found by tools/toolchain.py (ANDROID_HOME, .deps/, Android Studio's default folder)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = Path(__file__).resolve().parent
WORK = ROOT / "work" / "loader_test"

sys.path.insert(0, str(ROOT / "tools"))
import toolchain  # noqa: E402

TC = toolchain.find()
CLANG = TC.ndk_tool("clang")
CLANGXX = TC.ndk_wrapper("aarch64-linux-android34-clang++")
LLD = TC.lld
ADB = TC.adb


def run(cmd: list[str | Path]) -> None:
    str_cmd = [str(c) for c in cmd]
    print(">>", " ".join(str_cmd))
    subprocess.run(str_cmd, check=True)


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    (WORK / "MacOS").mkdir(parents=True)
    (WORK / "Frameworks").mkdir(parents=True)

    # 1. Build libguest_dep.dylib (with constructor & host shim import)
    dep_o = WORK / "guest_dep.o"
    dep_dylib = WORK / "Frameworks" / "libguest_dep.dylib"
    run([CLANG, "--target=arm64-apple-macos15", "-O2", "-fPIC", "-c", TEST_DIR / "guest_dep.c", "-o", dep_o])
    run([
        LLD, "-flavor", "darwin", "-arch", "arm64",
        "-macosx_version_min", "15.0", "-sdk_version", "15.0",
        "-dylib", "-install_name", "@rpath/libguest_dep.dylib",
        "-undefined", "dynamic_lookup",
        "-o", dep_dylib, dep_o,
    ])

    # 2. Build guest_main (MH_EXECUTE with LC_MAIN, @rpath dependency, TLS, constructor)
    main_o = WORK / "guest_main.o"
    main_bin = WORK / "MacOS" / "guest_main"
    run([CLANG, "--target=arm64-apple-macos15", "-O2", "-fPIC", "-c", TEST_DIR / "guest_main.c", "-o", main_o])
    run([
        LLD, "-flavor", "darwin", "-arch", "arm64",
        "-macosx_version_min", "15.0", "-sdk_version", "15.0",
        "-e", "_main",
        "-rpath", "@executable_path/../Frameworks",
        "-undefined", "dynamic_lookup",
        "-o", main_bin, main_o, dep_dylib,
    ])

    # Verify with macho_inspect & android_retarget
    run(["python", ROOT / "tools" / "macho_inspect.py", main_bin, "--docs", WORK / "inspect_docs", "--json-out", WORK / "main_inspect.json"])

    # Note: build-tools lld.exe leaves TLVLDPOF unrelaxed (ldr x0, [x0] = 0xf9400000) when pointing directly
    # to __DATA.__thread_vars instead of relaxing to Apple ld64's `add x0, x0, #0` (0x91000000).
    # Patch those two instructions using verified byte checking before running on device.
    raw_main = bytearray(main_bin.read_bytes())
    patched_tlv = 0
    for off in range(0, len(raw_main) - 8, 4):
        insn1, insn2 = int.from_bytes(raw_main[off:off+4], "little"), int.from_bytes(raw_main[off+4:off+8], "little")
        if insn1 == 0xF9400000 and insn2 in (0xF9400009, 0xF9400008):
            raw_main[off:off+4] = (0x91000000).to_bytes(4, "little")
            patched_tlv += 1
    assert patched_tlv == 2, f"Expected 2 unrelaxed TLV ld64 instructions, got {patched_tlv}"
    main_bin.write_bytes(raw_main)

    run(["python", ROOT / "tools" / "android_retarget.py", main_bin, "--dry-run"])

    # 3. Compile loader_device_test (C++20 runtime/loader + runtime/core) for Android ARM64
    test_exe = WORK / "loader_device_test"
    sources = [
        TEST_DIR / "loader_device_test.cpp",
        ROOT / "runtime" / "core" / "logger.cpp",
        ROOT / "runtime" / "loader" / "macho_parser.cpp",
        ROOT / "runtime" / "loader" / "symbol_resolver.cpp",
        ROOT / "runtime" / "loader" / "tls_manager.cpp",
        ROOT / "runtime" / "loader" / "macho_mapper.cpp",
        ROOT / "runtime" / "loader" / "macho_unwind.cpp",
        ROOT / "runtime" / "loader" / "dyld_compat.cpp",
    ]
    run([
        CLANGXX,
        "-std=c++20",
        "-O2",
        "-Wall",
        "-Wextra",
        "-static-libstdc++",
        *[str(s) for s in sources],
        "-llog",
        "-o",
        test_exe,
    ])

    # 4. Push to device and execute
    remote = "/data/local/tmp/cyp_loader_test"
    run([ADB, "shell", f"rm -rf {remote} && mkdir -p {remote}/MacOS {remote}/Frameworks"])
    run([ADB, "push", test_exe, f"{remote}/loader_device_test"])
    run([ADB, "push", main_bin, f"{remote}/MacOS/guest_main"])
    run([ADB, "push", dep_dylib, f"{remote}/Frameworks/libguest_dep.dylib"])
    run([ADB, "shell", f"chmod 755 {remote}/loader_device_test && {remote}/loader_device_test {remote}/MacOS/guest_main"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
