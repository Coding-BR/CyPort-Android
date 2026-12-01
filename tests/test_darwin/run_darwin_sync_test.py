#!/usr/bin/env python3
"""Builds the GoogleTest tests of the futex synchronisation module (runtime/darwin/darwin_sync.*, audit D1 / D3 / D8)
and runs them on the Android device connected over adb, in /data/local/tmp.

The tests take the CPU for about a minute, so nothing runs while the game is up (a process ending in ":game");
--build-only just builds. GoogleTest comes from the NDK (sources/third_party/googletest); the SDK / NDK is found by
tools/toolchain.py.

    python tests/test_darwin/run_darwin_sync_test.py [--build-only] [-- <gtest args, e.g. --gtest_filter=Mach*>]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEST_DIR = Path(__file__).resolve().parent
WORK = ROOT / "work" / "darwin_sync_test"
REMOTE = "/data/local/tmp/cyp_darwin_sync_test"

sys.path.insert(0, str(ROOT / "tools"))
import toolchain  # noqa: E402

TC = toolchain.find()
CLANGXX = TC.ndk_tool("clang++")  # the compiler itself with --target, as tools/build_apk.py
TARGET = "--target=aarch64-linux-android34"
GTEST = TC.ndk / "sources" / "third_party" / "googletest"
ADB = TC.adb

CXXFLAGS = ["-std=c++20", "-O2", "-Wall", "-Wextra", "-Wthread-safety", "-D_LIBCPP_ENABLE_THREAD_SAFETY_ANNOTATIONS",
            "-DNDEBUG", "-fPIE"]


def run(cmd: list[str | Path], check: bool = True) -> subprocess.CompletedProcess:
    str_cmd = [str(c) for c in cmd]
    print(">>", " ".join(str_cmd), flush=True)
    return subprocess.run(str_cmd, check=check)


def game_running() -> bool:
    out = subprocess.run([str(ADB), "shell", "ps -A -o NAME | grep -E 'cyport|ludashi'"], capture_output=True,
                         text=True).stdout
    return any(line.strip().endswith(":game") for line in out.splitlines())


def build() -> Path:
    WORK.mkdir(parents=True, exist_ok=True)
    gtest_obj = WORK / "gtest-all.o"
    if not gtest_obj.exists():
        run([CLANGXX, TARGET, "-std=c++20", "-O2", "-fPIE", "-I", GTEST / "include", "-I", GTEST,
             "-c", GTEST / "src" / "gtest-all.cc", "-o", gtest_obj])
    exe = WORK / "darwin_sync_test"
    sources = [
        TEST_DIR / "darwin_sync_test.cpp",
        ROOT / "runtime" / "darwin" / "darwin_sync.cpp",
        ROOT / "runtime" / "darwin" / "darwin_threads.cpp",
        ROOT / "runtime" / "core" / "logger.cpp",
    ]
    run([CLANGXX, TARGET, *CXXFLAGS, "-I", ROOT / "runtime", "-I", GTEST / "include", *sources, gtest_obj,
         "-static-libstdc++", "-pie", "-llog", "-o", exe])
    return exe


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build-only", action="store_true")
    ap.add_argument("gtest_args", nargs="*")
    args = ap.parse_args()
    exe = build()
    if args.build_only:
        print(f"Built {exe}")
        return 0
    if game_running():
        print("The game is running on the phone (a ':game' process): not running the tests now. Later:\n"
              f"    python {Path(__file__).relative_to(ROOT)}")
        return 2
    run([ADB, "shell", f"rm -rf {REMOTE} && mkdir -p {REMOTE}"])
    run([ADB, "push", exe, f"{REMOTE}/darwin_sync_test"])
    gtest_args = " ".join(args.gtest_args)
    r = run([ADB, "shell", f"chmod 755 {REMOTE}/darwin_sync_test && {REMOTE}/darwin_sync_test --gtest_color=no "
             f"{gtest_args}"], check=False)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
