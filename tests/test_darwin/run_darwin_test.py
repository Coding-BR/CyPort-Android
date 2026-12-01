#!/usr/bin/env python3
"""Builds the Stage 4 Darwin ABI tests and runs them on the Android device connected over adb.

The Android SDK / NDK is found by tools/toolchain.py (ANDROID_HOME, .deps/, Android Studio's default folder)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = Path(__file__).resolve().parent
WORK = ROOT / "work" / "darwin_test"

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
    WORK.mkdir(parents=True)

    guest_o = WORK / "darwin_guest.o"
    guest_bin = WORK / "darwin_guest"
    run([CLANG, "--target=arm64-apple-macos15", "-O2", "-fPIC", "-fblocks", "-c", TEST_DIR / "darwin_guest.c", "-o", guest_o])
    run([
        LLD, "-flavor", "darwin", "-arch", "arm64",
        "-macosx_version_min", "15.0", "-sdk_version", "15.0",
        "-e", "_main", "-undefined", "dynamic_lookup",
        "-o", guest_bin, guest_o,
    ])

    test_exe = WORK / "darwin_device_test"
    sources = [
        TEST_DIR / "darwin_device_test.cpp",
        ROOT / "runtime" / "core" / "logger.cpp",
        ROOT / "runtime" / "loader" / "macho_parser.cpp",
        ROOT / "runtime" / "loader" / "symbol_resolver.cpp",
        ROOT / "runtime" / "loader" / "tls_manager.cpp",
        ROOT / "runtime" / "loader" / "macho_mapper.cpp",
        ROOT / "runtime" / "loader" / "macho_unwind.cpp",
        ROOT / "runtime" / "loader" / "dyld_compat.cpp",
        ROOT / "runtime" / "darwin" / "darwin_errno_fs.cpp",
        ROOT / "runtime" / "darwin" / "darwin_memory.cpp",
        ROOT / "runtime" / "darwin" / "darwin_threads.cpp",
        ROOT / "runtime" / "darwin" / "darwin_dispatch.cpp",
        ROOT / "runtime" / "darwin" / "darwin_sysctl_env.cpp",
        ROOT / "runtime" / "darwin" / "darwin_crt.cpp",
        # The Darwin layer links against the rest of the runtime it calls (signals, futex sync, ObjC objects of
        # dispatch, libc++ bridge, frameworks, audio).
        ROOT / "runtime" / "darwin" / "darwin_signals.cpp",
        ROOT / "runtime" / "darwin" / "darwin_sync.cpp",
        ROOT / "runtime" / "darwin" / "libcxx_bridge.cpp",
        ROOT / "runtime" / "objc" / "objc_runtime.cpp",
        ROOT / "runtime" / "frameworks" / "frameworks_core.cpp",
        ROOT / "runtime" / "audio" / "audio_shim.cpp",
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
        "-laaudio",
        "-o",
        test_exe,
    ])

    remote = "/data/local/tmp/cyp_darwin_test"
    run([ADB, "shell", f"rm -rf {remote} && mkdir -p {remote}"])
    run([ADB, "push", test_exe, f"{remote}/darwin_device_test"])
    run([ADB, "push", guest_bin, f"{remote}/darwin_guest"])
    run([ADB, "shell", f"chmod 755 {remote}/darwin_device_test && {remote}/darwin_device_test {remote}/darwin_guest"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
