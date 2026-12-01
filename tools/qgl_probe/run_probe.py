#!/usr/bin/env python3
"""Builds qgl_probe for the phone, pushes it with the given SPIR-V files and runs it through adb.

    py -3 tools/qgl_probe/run_probe.py info
    py -3 tools/qgl_probe/run_probe.py gfx vs.spv fs.spv colors=37,37 depth=130
    py -3 tools/qgl_probe/run_probe.py comp cs.spv [cs2.spv ...]
    py -3 tools/qgl_probe/run_probe.py fs fs.spv [fs2.spv ...]
    py -3 tools/qgl_probe/run_probe.py --driver work/turnip_pkg/.../libvulkan_freedreno.so --ir work/ir comp cs.spv

--driver: a driver package's .so (Turnip) is pushed and opened instead of the system driver.
--ir:     the driver's internal representations (Turnip: NIR, ir3 disassembly) are written on the phone and pulled
          into this local directory.

Prints the probe's output and its exit status: 0 = pipeline created, 2 = Vulkan error, 139 = the driver crashed
(SIGSEGV). The script's own exit code is the probe's, so it can serve as the test of a reduction loop.
"""
from __future__ import annotations

import hashlib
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


def adb(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run([str(ADB), *args], check=check, stdout=subprocess.DEVNULL)


def build() -> None:
    fresh = OUT.exists() and OUT.stat().st_mtime >= SRC.stat().st_mtime
    if not fresh:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        # Not linked against libvulkan: the probe opens libvulkan.so or a driver file itself (driver=).
        subprocess.run([str(ndk_clang()), "--target=aarch64-linux-android33", "-std=c++17", "-O1", "-Wall",
                        str(SRC), "-o", str(OUT), "-static-libstdc++"], check=True)
    # The phone's copy can be gone (/data/local/tmp emptied) or older than the local build: compare checksums.
    local_md5 = hashlib.md5(OUT.read_bytes()).hexdigest()
    remote = subprocess.run([str(ADB), "shell", f"md5sum {REMOTE}/qgl_probe 2>/dev/null"], capture_output=True,
                            text=True, errors="replace").stdout.split()
    if remote and remote[0] == local_md5:
        return
    adb("shell", f"mkdir -p {REMOTE}")
    adb("push", str(OUT), f"{REMOTE}/qgl_probe")
    adb("shell", f"chmod 755 {REMOTE}/qgl_probe")


def push_driver(local: str) -> str:
    """Pushes a driver .so (once per content) and returns the probe argument for it."""
    p = Path(local)
    # Named by content: packages share folder names (".../android/libvulkan_freedreno.so").
    remote = f"{REMOTE}/drv_{hashlib.md5(p.read_bytes()).hexdigest()[:12]}_{p.name}"
    if adb("shell", f"test -f {remote}", check=False).returncode != 0:
        adb("push", str(p), remote)
    return f"driver={remote}"


def run(args: list[str]) -> tuple[int, str]:
    """Runs the probe with already-remote arguments; returns (exit code, output)."""
    cmd = f"cd {REMOTE} && ./qgl_probe {' '.join(args)}; echo EXIT=$?"
    out = subprocess.run([str(ADB), "shell", cmd], capture_output=True, text=True, errors="replace").stdout
    code = 1
    for line in out.splitlines():
        if line.startswith("EXIT="):
            code = int(line[5:])
    return code, out


def main() -> int:
    build()
    argv = sys.argv[1:]
    args: list[str] = []
    ir_local = None
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--driver":
            args.append(push_driver(argv[i + 1]))
            i += 2
            continue
        if a == "--ir":
            ir_local = Path(argv[i + 1])
            adb("shell", f"rm -rf {REMOTE}/ir && mkdir -p {REMOTE}/ir")
            args.append(f"ir={REMOTE}/ir")
            i += 2
            continue
        p = Path(a)
        if p.suffix == ".spv" and p.exists():
            adb("push", str(p), f"{REMOTE}/{p.name}")
            args.append(f"{REMOTE}/{p.name}")
        else:
            args.append(a)
        i += 1
    code, out = run(args)
    sys.stdout.write(out)
    if ir_local is not None:
        ir_local.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(ADB), "pull", f"{REMOTE}/ir/.", str(ir_local)], stdout=subprocess.DEVNULL)
    return code


if __name__ == "__main__":
    sys.exit(main())
