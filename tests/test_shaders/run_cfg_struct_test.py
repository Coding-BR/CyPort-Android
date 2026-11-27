#!/usr/bin/env python3
"""Build (zig c++) and run the structured-CFG semantic test (cfg_struct_test.cpp).

Usage: python tests/test_shaders/run_cfg_struct_test.py [iterations]
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "cfg_struct_test"
SOURCES = [
    ROOT / "tests" / "test_shaders" / "cfg_struct_test.cpp",
    ROOT / "runtime" / "graphics" / "metal" / "air_cfg_struct.cpp",
]


def main():
    WORK.mkdir(parents=True, exist_ok=True)
    exe = WORK / "cfg_struct_test.exe"
    cmd = ["zig", "c++", "-target", "x86_64-windows-gnu", "-std=c++20", "-O2", "-g0",
           "-I", str(ROOT / "runtime")] + [str(s) for s in SOURCES] + ["-o", str(exe)]
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return subprocess.run([str(exe)] + sys.argv[1:]).returncode


if __name__ == "__main__":
    sys.exit(main())
