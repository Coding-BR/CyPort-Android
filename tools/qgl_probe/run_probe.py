#!/usr/bin/env python3
"""Builds qgl_probe for the phone, pushes it with the given SPIR-V files and runs it through adb.

    py -3 tools/qgl_probe/run_probe.py info
    py -3 tools/qgl_probe/run_probe.py gfx vs.spv fs.spv colors=37,37 depth=130
    py -3 tools/qgl_probe/run_probe.py comp cs.spv

Prints the probe's output and its exit status: 0 = pipeline created, 2 = Vulkan error, 139 = the driver crashed
(SIGSEGV). The script's own exit code is the probe's, so it can serve as the test of a reduction loop.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import toolchain  # noqa: E402

SRC = Path(__file__).with_name("qgl_probe.cpp")
OUT = ROOT / "work" / "qgl_probe" / "qgl_probe"
TC = toolchain.find()  # the Android SDK / NDK the APK build uses
ADB = TC.adb
REMOTE = "/data/local/tmp/cyp_probe"


def ndk_clang() -> Path:
    return TC.ndk_tool("clang++")


def build() -> None:
    if OUT.exists() and OUT.stat().st_mtime >= SRC.stat().st_mtime:
        return
    OUT.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([str(ndk_clang()), "--target=aarch64-linux-android33", "-std=c++17", "-O1", "-Wall",
                    str(SRC), "-o", str(OUT), "-lvulkan", "-static-libstdc++"], check=True)
    subprocess.run([str(ADB), "shell", f"mkdir -p {REMOTE}"], check=True)
    subprocess.run([str(ADB), "push", str(OUT), f"{REMOTE}/qgl_probe"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([str(ADB), "shell", f"chmod 755 {REMOTE}/qgl_probe"], check=True)


def main() -> int:
    build()
    args = []
    for a in sys.argv[1:]:
        p = Path(a)
        if p.suffix == ".spv" and p.exists():
            subprocess.run([str(ADB), "push", str(p), f"{REMOTE}/{p.name}"], check=True, stdout=subprocess.DEVNULL)
            args.append(f"{REMOTE}/{p.name}")
        else:
            args.append(a)
    cmd = f"cd {REMOTE} && ./qgl_probe {' '.join(args)}; echo EXIT=$?"
    out = subprocess.run([str(ADB), "shell", cmd], capture_output=True, text=True).stdout
    sys.stdout.write(out)
    code = 1
    for line in out.splitlines():
        if line.startswith("EXIT="):
            code = int(line[5:])
    return code


if __name__ == "__main__":
    sys.exit(main())
