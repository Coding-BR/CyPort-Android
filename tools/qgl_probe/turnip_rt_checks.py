#!/usr/bin/env python3
"""Takes Turnip's two ray-query failures on Adreno 8xx apart with rt_probe (docs/raytracing.md, section 4).

    py -3 tools/qgl_probe/turnip_rt_checks.py <libvulkan_freedreno.so> [--only build|query] [--env NAME=VALUE ...]

Every case is one rt_probe process on the phone (a GPU hang or a lost device ends only that case), run on the given
Turnip and, for the expected hit percentages, on the system driver. --env adds to the environment of every Turnip
case (a driconf option under its own name, TU_DEBUG, ...), to try a driver setting against the whole set.

What the cases separate:
  build   the structure build hangs from 8193 leaves on: 8160 / 8400 triangles are 8 / 9 work groups of Mesa's morton
          sort (1024 keys each, src/vulkan/runtime/bvh/morton_sort.comp); the same count as top-level instances; the
          same with the subgroup size restricted to 64.
  query   a second ray query hangs the GPU or loses the device: the same ray again where the first one hit / for
          every pixel (no idle lanes) / a shadow ray for every pixel; one query object reused for both rays (what
          the runtime's translator emits); a first ray that starts among the boxes.

The game must not be running: a hung GPU job stalls every other context for seconds. The script refuses otherwise.
"""
from __future__ import annotations

import re
import subprocess
import sys
import time

import run_rt_probe as rp

SCENE = "tris=1200 blas=1 inst=1 runs=3"
RESTRICT = "tu_restrict_subgroup_size_64=true"
# (group, label, shader q-mode, extra environment, probe arguments)
CASES = [
    ("build", "8160 triangles (8 sort groups)", "0", "", "tris=8160 blas=1 inst=1 runs=3 modes=1"),
    ("build", "8400 triangles (9 sort groups)", "0", "", "tris=8400 blas=1 inst=1 runs=3 modes=1"),
    ("build", "8400 triangles, subgroup 64", "0", RESTRICT, "tris=8400 blas=1 inst=1 runs=3 modes=1"),
    ("build", "8400 triangles, fast build", "0", "", "tris=8400 blas=1 inst=1 runs=3 modes=1 bflags=8"),
    ("build", "8000 instances of 12 triangles", "0", "", "tris=12 blas=1 inst=8000 runs=3 modes=1"),
    ("build", "9000 instances of 12 triangles", "0", "", "tris=12 blas=1 inst=9000 runs=3 modes=1"),
    ("query", "camera ray only", "0", "", f"{SCENE} modes=1"),
    ("query", "camera ray only, eye among the boxes", "0", "", f"{SCENE} modes=1 eyeh=20"),
    ("query", "+ shadow ray where hit", "0", "", f"{SCENE} modes=2"),
    ("query", "+ diffuse ray where hit", "0", "", f"{SCENE} modes=4"),
    ("query", "+ camera ray again where hit", "0", "", f"{SCENE} modes=8"),
    ("query", "+ camera ray again, every pixel", "0", "", f"{SCENE} modes=16"),
    ("query", "+ shadow ray, every pixel", "0", "", f"{SCENE} modes=32"),
    ("query", "+ shadow ray where hit, subgroup 64", "0", RESTRICT, f"{SCENE} modes=2"),
    ("query", "one query object: + shadow where hit", "1", "", f"{SCENE} modes=2"),
    ("query", "one query object: + camera again", "1", "", f"{SCENE} modes=8"),
    ("query", "one query object: + camera, every px", "1", "", f"{SCENE} modes=16"),
]
HANG_SECONDS = 5.0


def shell(cmd: str) -> str:
    return subprocess.run([str(rp.ADB), "shell", cmd], capture_output=True, text=True).stdout


def run_case(driver: str, env: str, args: str) -> tuple[str, float, str]:
    """(verdict, wall seconds, the probe's output)."""
    start = time.monotonic()
    out = shell(f"cd {rp.REMOTE} && {env} ./rt_probe {driver} {args} 2>&1; echo EXIT=$?")
    wall = time.monotonic() - start
    code = re.search(r"EXIT=(\d+)", out)
    hits = re.findall(r"camera hits\s+([\d.]+)%(?: \| second ray hits\s+([\d.]+)%)?", out)
    if "VkResult -4" in out:
        verdict = "DEVICE LOST"
    elif not code or code.group(1) != "0":
        failed = re.search(r"FAILED: (.*)", out)
        verdict = f"exit {code.group(1) if code else '?'}" + (f" ({failed.group(1)})" if failed else "")
    else:
        cam, second = hits[-1] if hits else ("?", "")
        verdict = f"camera {cam}%" + (f", second {second}%" if second else "")
        if "CORRUPT" in out:
            verdict += ", corrupt pixels"
    if wall > HANG_SECONDS:
        verdict += f" after a {wall:.0f} s stall"
    return verdict, wall, out


def main() -> int:
    args = sys.argv[1:]
    only = (rp.take(args, "--only") or [""])[-1]
    extra_env = " ".join(rp.take(args, "--env"))
    if len(args) != 1:
        print(__doc__)
        return 3
    if shell("echo connected").strip() != "connected":
        print("No phone answers adb.")
        return 3
    running = shell("ps -A -o NAME | grep -E 'ludashi|cyport'")
    if ":game" in running:
        print("The game is running on the phone: close it first (a hung GPU job would stall it).")
        return 3
    rp.adb("shell", f"mkdir -p {rp.REMOTE}")
    rp.adb("push", args[0], f"{rp.REMOTE}/rt_driver.so")
    turnip = f"driver={rp.REMOTE}/rt_driver.so"
    built = None
    info_shown = False
    for group, label, q_mode, env, probe_args in CASES:
        if only and group != only:
            continue
        if built != q_mode:
            rp.build("0", q_mode)
            rp.push_probe()
            built = q_mode
        reference, _, _ = run_case("", "", probe_args)
        verdict, wall, out = run_case(turnip, f"{extra_env} {env}".strip(), probe_args)
        if not info_shown:
            for line in out.splitlines():
                if line.startswith(("device:", "subgroups:")):
                    print(line)
            info_shown = True
        build = re.search(r"build ([\d.]+) ms each", out)
        print(f"[{group}] {label:38} Turnip: {verdict:44} | system driver: {reference}"
              + (f" | bottom level built in {build.group(1)} ms" if build and group == "build" else ""))
        sys.stdout.flush()
    rp.build("0", "0")  # leave the default variant in work/qgl_probe
    return 0


if __name__ == "__main__":
    sys.exit(main())
