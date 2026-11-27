#!/usr/bin/env python3
"""Builds rt_probe (ray-query cost on the phone's driver), pushes it and runs it through adb.

    py -3 tools/qgl_probe/run_rt_probe.py [key=value ...]                       the system driver
    py -3 tools/qgl_probe/run_rt_probe.py --turnip <libvulkan_freedreno.so> [key=value ...]
    py -3 tools/qgl_probe/run_rt_probe.py --build-only                          only work/qgl_probe/rt_probe
    py -3 tools/qgl_probe/run_rt_probe.py --as-mode 1 [...]                     shader variant, see rt_probe.comp
    py -3 tools/qgl_probe/run_rt_probe.py --q-mode 1 [...]                      shader variant, see rt_probe.comp
    py -3 tools/qgl_probe/run_rt_probe.py --env NAME=VALUE [...]                environment of the probe (repeatable)
    py -3 tools/qgl_probe/run_rt_probe.py --wg-shared 2053 wgtest=9 [...]       work-group test, see wg_probe.comp
    py -3 tools/qgl_probe/run_rt_probe.py --wg-live wgtest=9 [...]              the same with 256 more live values

The arguments (w= h= tris= blas= inst= opaque= runs= ...) are described at the top of rt_probe.cpp. The binary carries
its shader, so on another phone it is enough to push that one file (plus the driver .so for driver=<path>).
The script's exit code is the probe's: 0 = measured, 2 = Vulkan error, 4 = no ray query, 139 = the driver crashed.
turnip_rt_checks.py runs the set of cases that take Turnip's ray-query failures apart.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import toolchain  # noqa: E402

HERE = Path(__file__).parent
OUT_DIR = ROOT / "work" / "qgl_probe"
OUT = OUT_DIR / "rt_probe"
TC = toolchain.find()  # the Android SDK / NDK the APK build uses
ADB = TC.adb
REMOTE = "/data/local/tmp/cyp_probe"


def build(as_mode: str = "0", q_mode: str = "0", wg_shared: str = "1024", wg_live: bool = False) -> None:
    sources = [HERE / "rt_probe.cpp", HERE / "rt_probe.comp", HERE / "wg_probe.comp"]
    stamp = OUT_DIR / "rt_probe.as_mode"
    variant = f"{as_mode}/{q_mode}/{wg_shared}/{int(wg_live)}"
    live = ["-DWG_LIVE_MANY"] if wg_live else []
    wg_text = sources[2].read_text(encoding="utf-8")
    if wg_live:  # see the note in wg_probe.comp
        wg_text = wg_text.replace("//@WG_LIVE_DECL@", " ".join(
            f"const uint v_{n} = hash(gid * 4099u + {n}u);" for n in range(256)))
        wg_text = wg_text.replace("//@WG_LIVE_FOLD@", " ".join(f"acc = acc * 31u + v_{n};" for n in range(256)))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    wg_gen = OUT_DIR / "wg_probe.gen.comp"
    wg_gen.write_text(wg_text, encoding="utf-8")
    built = stamp.read_text() if stamp.exists() else ""
    if OUT.exists() and built == variant and OUT.stat().st_mtime >= max(s.stat().st_mtime for s in sources):
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    glslc = [str(TC.shader_tool("glslc")), "--target-env=vulkan1.2", "-O", "-mfmt=num"]
    subprocess.run([*glslc, f"-DAS_MODE={as_mode}", f"-DQ_MODE={q_mode}", str(sources[1]), "-o",
                    str(OUT_DIR / "rt_probe.spv.inc")], check=True)
    subprocess.run([*glslc, f"-DWG_SHARED_WORDS={wg_shared}", str(wg_gen), "-o",
                    str(OUT_DIR / "wg_probe.spv.inc")], check=True)
    clang = TC.ndk_tool("clang++")
    subprocess.run([str(clang), "--target=aarch64-linux-android33", "-std=c++17", "-O1", "-Wall", f"-I{OUT_DIR}",
                    f"-DWG_SHARED_WORDS={wg_shared}", *live,
                    str(sources[0]), "-o", str(OUT), "-static-libstdc++"], check=True)
    stamp.write_text(variant)


def adb(*args: str) -> None:
    subprocess.run([str(ADB), *args], check=True, stdout=subprocess.DEVNULL)


def push_probe() -> None:
    adb("shell", f"mkdir -p {REMOTE}")
    adb("push", str(OUT), f"{REMOTE}/rt_probe")
    adb("shell", f"chmod 755 {REMOTE}/rt_probe")


def take(args: list[str], flag: str) -> list[str]:
    """Removes every '<flag> value' pair from args and returns the values."""
    values = []
    while flag in args:
        i = args.index(flag)
        values.append(args[i + 1])
        del args[i:i + 2]
    return values


def main() -> int:
    args = sys.argv[1:]
    as_mode = (take(args, "--as-mode") or ["0"])[-1]
    q_mode = (take(args, "--q-mode") or ["0"])[-1]
    wg_shared = (take(args, "--wg-shared") or ["1024"])[-1]
    wg_live = "--wg-live" in args
    if wg_live:
        args.remove("--wg-live")
    env = take(args, "--env")
    build(as_mode, q_mode, wg_shared, wg_live)
    if "--build-only" in args:
        print(f"built {OUT}")
        return 0
    push_probe()
    if "--turnip" in args:
        i = args.index("--turnip")
        adb("push", args[i + 1], f"{REMOTE}/rt_driver.so")
        args[i:i + 2] = [f"driver={REMOTE}/rt_driver.so"]
    out = subprocess.run([str(ADB), "shell",
                          f"cd {REMOTE} && {' '.join(env)} ./rt_probe {' '.join(args)}; echo EXIT=$?"],
                         capture_output=True, text=True).stdout
    sys.stdout.write(out)
    for line in out.splitlines():
        if line.startswith("EXIT="):
            return int(line[5:])
    return 1


if __name__ == "__main__":
    sys.exit(main())
