#!/usr/bin/env python3
"""Compiler statistics of translated shaders on the phone's drivers, and the difference between two translations.

    py -3 tools/qgl_probe/shader_stats.py collect <spv_dir> <out.tsv> [--driver <so>] [--glob '*__cs_*.spv']
                                                [--limit N] [--chunk 40]
    py -3 tools/qgl_probe/shader_stats.py diff <before.tsv> <after.tsv> [--stat 'Instruction Count'] [--top 20]

collect: pushes the matching SPIR-V files of <spv_dir> (work/air_corpus/<NAME> of tests/test_shaders/
run_air_corpus.py) to the phone and compiles them with qgl_probe in chunks: compute shaders with `comp`, fragment
shaders with `fs` (generated pass-through vertex shader), vertex shaders are skipped. One TSV row per shader and
executable: file, executable, then every statistic the driver reports. A chunk the driver crashes on is retried one
file at a time, and the file that crashes is written with executable "CRASH".
--driver: a driver package's .so (Turnip, e.g. work/turnip_pkg/Turnip-v27.0.0-20261123-A8xx/libvulkan_freedreno.so);
default: the system driver (Qualcomm).

diff: for every statistic both files have, the sums over the shaders both compiled and how many shaders went up /
down; with --stat, the shaders that changed most in that statistic. This is the measurement of the phase 4 items in
docs/runtime-audit.md (S11-S15): translate the corpus before and after a translator change, collect both, diff.
"""
from __future__ import annotations

import argparse
import collections
import csv
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_probe  # noqa: E402

REMOTE_SPV = f"{run_probe.REMOTE}/spv"


def stage_of(name: str) -> str | None:
    if "__cs_" in name:
        return "comp"
    if "__fs_" in name:
        return "fs"
    return None


def parse(out: str, rows: list[list[str]], keys: dict[str, None]) -> set[str]:
    """STATS lines -> rows; returns the files that compiled (OK) or failed with a VkResult."""
    done = set()
    for line in out.splitlines():
        if line.startswith("STATS\t"):
            parts = line.split("\t")
            stats = {}
            for kv in parts[3:]:
                k, _, v = kv.partition("=")
                stats[k] = v
                keys.setdefault(k, None)
            rows.append([parts[1], parts[2], stats])
        elif line.startswith("OK ") or line.startswith("FAILED "):
            name = line.split()[1].rsplit("/", 1)[-1].rstrip(":")
            done.add(name)
            if line.startswith("FAILED "):
                rows.append([name, "FAILED", {}])
    return done


def collect(args: argparse.Namespace) -> int:
    src = Path(args.spv_dir)
    files = sorted(f for f in src.glob(args.glob) if stage_of(f.name))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print(f"no shaders matching {args.glob} in {src}")
        return 1
    run_probe.build()
    drv = [run_probe.push_driver(args.driver)] if args.driver else []
    # One push of the whole selection: a temporary directory of the chosen files would cost a copy; adb push of
    # single files is slow, so push the directory when most of it is wanted, else file by file.
    run_probe.adb("shell", f"rm -rf {REMOTE_SPV} && mkdir -p {REMOTE_SPV}")
    if len(files) > 200:
        subprocess.run([str(run_probe.ADB), "push", str(src) + "/.", REMOTE_SPV], check=True,
                       stdout=subprocess.DEVNULL)
    else:
        for f in files:
            run_probe.adb("push", str(f), f"{REMOTE_SPV}/{f.name}")
    rows: list[list[str]] = []
    keys: dict[str, None] = {}
    by_stage = collections.defaultdict(list)
    for f in files:
        by_stage[stage_of(f.name)].append(f.name)
    total = 0
    for stage, names in by_stage.items():
        for i in range(0, len(names), args.chunk):
            chunk = names[i:i + args.chunk]
            code, out = run_probe.run(drv + [stage] + [f"{REMOTE_SPV}/{n}" for n in chunk])
            done = parse(out, rows, keys)
            missing = [n for n in chunk if n not in done]
            if missing and code not in (0, 2):
                # The driver crashed somewhere in the chunk: one file at a time for the rest.
                for n in missing:
                    c1, o1 = run_probe.run(drv + [stage, f"{REMOTE_SPV}/{n}"])
                    if not parse(o1, rows, keys):
                        rows.append([n, "CRASH", {}])
                        print(f"  driver crash on {n} (exit {c1})")
            total += len(chunk)
            print(f"{stage}: {total}/{len(files)}", flush=True)
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, delimiter="\t")
        w.writerow(["file", "executable"] + list(keys))
        for name, exe, st in rows:
            w.writerow([name, exe] + [st.get(k, "") for k in keys])
    crashed = sum(1 for r in rows if r[1] == "CRASH")
    failed = sum(1 for r in rows if r[1] == "FAILED")
    print(f"{len(rows)} rows -> {args.out} ({failed} failed, {crashed} driver crashes)")
    return 0


def load(path: str) -> tuple[dict[tuple[str, str], dict[str, float]], list[str]]:
    data = {}
    with open(path, encoding="utf-8") as fh:
        r = csv.reader(fh, delimiter="\t")
        head = next(r)
        keys = head[2:]
        for row in r:
            if row[1] in ("FAILED", "CRASH"):
                continue
            vals = {}
            for k, v in zip(keys, row[2:]):
                try:
                    vals[k] = float(v)
                except ValueError:
                    pass
            # The executable name carries the subgroup size; the stage alone pairs rows of two runs.
            data[(row[0], row[1].split(" (")[0])] = vals
    return data, keys


def diff(args: argparse.Namespace) -> int:
    a, keys_a = load(args.before)
    b, _ = load(args.after)
    common = sorted(set(a) & set(b))
    print(f"{len(a)} / {len(b)} executables, {len(common)} in both")
    print(f"{'statistic':58s} {'before':>12s} {'after':>12s} {'change':>8s} {'up':>6s} {'down':>6s}")
    for k in keys_a:
        sa = sum(a[x].get(k, 0) for x in common)
        sb = sum(b[x].get(k, 0) for x in common)
        up = sum(1 for x in common if b[x].get(k, 0) > a[x].get(k, 0))
        down = sum(1 for x in common if b[x].get(k, 0) < a[x].get(k, 0))
        if sa == 0 and sb == 0:
            continue
        ch = (sb - sa) / sa * 100 if sa else float("inf")
        print(f"{k[:58]:58s} {sa:12.0f} {sb:12.0f} {ch:7.2f}% {up:6d} {down:6d}")
    if args.stat:
        moved = sorted(common, key=lambda x: b[x].get(args.stat, 0) - a[x].get(args.stat, 0))
        print(f"\nlargest drops in '{args.stat}':")
        for x in moved[:args.top]:
            print(f"  {a[x].get(args.stat, 0):8.0f} -> {b[x].get(args.stat, 0):8.0f}  {x[0]} {x[1]}")
        print(f"largest rises in '{args.stat}':")
        for x in reversed(moved[-args.top:]):
            print(f"  {a[x].get(args.stat, 0):8.0f} -> {b[x].get(args.stat, 0):8.0f}  {x[0]} {x[1]}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("spv_dir")
    c.add_argument("out")
    c.add_argument("--driver")
    c.add_argument("--glob", default="*.spv")
    c.add_argument("--limit", type=int, default=0)
    c.add_argument("--chunk", type=int, default=40)
    d = sub.add_parser("diff")
    d.add_argument("before")
    d.add_argument("after")
    d.add_argument("--stat")
    d.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    return collect(args) if args.cmd == "collect" else diff(args)


if __name__ == "__main__":
    sys.exit(main())
