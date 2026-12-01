#!/usr/bin/env python3
"""Build tests/test_shaders/gep_layout_diff.cpp (zig c++) and run it over a metallib cache file.

Usage: python tests/test_shaders/run_gep_layout_diff.py <metallib cache file> [--check]

Prints how many GEPs get a different byte offset / stride under the old (cache <= v43) aggregate layout and the
LLVM DataLayout rules; --check also compares the rules with the translator's own layout helpers.
Outputs go to work/air_corpus/.
"""
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_air_corpus import HEADERS, METAL, ROOT, TRANSLATOR, WORK  # noqa: E402  (the translator's file list)

SOURCES = [ROOT / "tests" / "test_shaders" / "gep_layout_diff.cpp"] + TRANSLATOR + [
    METAL / "metal_shaders.cpp",
    METAL / "spirv_relaxed.cpp",
]


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    WORK.mkdir(parents=True, exist_ok=True)
    exe = WORK / "gep_layout_diff.exe"
    deps = SOURCES + HEADERS
    if not exe.exists() or exe.stat().st_mtime < max(p.stat().st_mtime for p in deps):
        cmd = ["zig", "c++", "-target", "x86_64-windows-gnu", "-std=c++20", "-O1", "-g0", "-w",
               "-I", str(ROOT / "runtime")] + [str(s) for s in SOURCES] + ["-o", str(exe)]
        print(">>", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    return subprocess.run([str(exe)] + sys.argv[1:]).returncode


if __name__ == "__main__":
    sys.exit(main())
