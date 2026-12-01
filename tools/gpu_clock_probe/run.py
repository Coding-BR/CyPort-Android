#!/usr/bin/env python3
"""Builds gpu_clock_probe and alu.comp for the phone, pushes them and runs the probe through adb.

    py -3 tools/gpu_clock_probe/run.py                      the default phase list
    py -3 tools/gpu_clock_probe/run.py gaps:none gaps:max   chosen phases (gaps|full : none|pwrctrl|max)

Runs as the adb shell user, which may open /dev/kgsl-3d0 like an app. The phone's GPU clock follows heat and the
battery: compare phases of one run, not numbers across runs.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import toolchain  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT = ROOT / "work" / "gpu_clock_probe"
TC = toolchain.find()
REMOTE = "/data/local/tmp/cyp_clock"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    spv = OUT / "alu.spv"
    exe = OUT / "gpu_clock_probe"
    subprocess.run([str(TC.shader_tool("glslc")), "-O", "--target-env=vulkan1.1", str(HERE / "alu.comp"), "-o",
                    str(spv)], check=True)
    subprocess.run([str(TC.ndk_tool("clang++")), "--target=aarch64-linux-android33", "-std=c++17", "-O2", "-Wall",
                    str(HERE / "gpu_clock_probe.cpp"), "-o", str(exe), "-lvulkan", "-static-libstdc++"], check=True)
    adb = str(TC.adb)
    subprocess.run([adb, "shell", f"mkdir -p {REMOTE}"], check=True)
    for f in (spv, exe):
        subprocess.run([adb, "push", str(f), f"{REMOTE}/{f.name}"], check=True, stdout=subprocess.DEVNULL)
    phases = " ".join(sys.argv[1:])
    cmd = f"cd {REMOTE} && chmod 755 gpu_clock_probe && ./gpu_clock_probe alu.spv {phases}; echo EXIT=$?"
    return subprocess.run([adb, "shell", cmd]).returncode


if __name__ == "__main__":
    sys.exit(main())
