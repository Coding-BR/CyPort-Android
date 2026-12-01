#!/usr/bin/env python3
"""Build the host AIR->SPIR-V corpus checker (zig c++) and run it over a shader dump directory.

Usage: python tests/test_shaders/run_air_corpus.py <dump_dir> [--filter SUBSTR] [--no-val] [--show N]
                                                   [--out NAME] [--target-env ENV] [--jobs N]

Prints translation failure reasons grouped by stage, then runs spirv-val (default Vulkan 1.3 env, the runtime's
API version) over every produced module and groups validation errors. Outputs go to work/air_corpus/ (modules in
work/air_corpus/<NAME>, default "spv"; results.tsv / val_errors.txt get a "_<NAME>" suffix for another NAME).
"""
import argparse
import collections
import concurrent.futures
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / "work" / "air_corpus"
METAL = ROOT / "runtime" / "graphics" / "metal"
# The translator: AIR module (decode, layout, constant hoisting, ray tracing link) and the lowering (air_lower*.cpp).
TRANSLATOR = [METAL / f"{n}.cpp" for n in (
    "air_decode", "air_layout", "air_const_hoist", "air_rt_link", "air_lower", "air_lower_interface",
    "air_lower_memory", "air_lower_cfg", "air_lower_ops", "air_lower_textures", "air_lower_builtins",
    "air_cfg_struct")]
HEADERS = [METAL / n for n in ("air_module.hpp", "air_lower.hpp", "air_cfg_struct.hpp", "metal_shaders.hpp")]
SOURCES = [ROOT / "tests" / "test_shaders" / "air_corpus_main.cpp"] + TRANSLATOR + [
    METAL / "metal_shaders.cpp",
    METAL / "spirv_relaxed.cpp",  # metal_shaders.cpp calls it (P3 experiment)
]


def find_spirv_val():
    """spirv-val of the NDK that tools/toolchain.py finds; None (validation skipped) when there is none."""
    sys.path.insert(0, str(ROOT / "tools"))
    import toolchain
    try:
        cand = toolchain.find().shader_tool("spirv-val")
    except SystemExit as e:  # ToolchainError: no SDK / NDK here
        print(f"spirv-val unavailable: {e}", file=sys.stderr)
        return None
    return cand if cand.exists() else None


def build():
    WORK.mkdir(parents=True, exist_ok=True)
    exe = WORK / "air_corpus.exe"
    newest = max(p.stat().st_mtime for p in SOURCES + HEADERS)
    if exe.exists() and exe.stat().st_mtime >= newest:
        return exe
    cmd = ["zig", "c++", "-target", "x86_64-windows-gnu", "-std=c++20", "-O1", "-g0",
           "-w", "-I", str(ROOT / "runtime")] + [str(s) for s in SOURCES] + ["-o", str(exe)]
    print(">>", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return exe


def normalize(reason):
    reason = re.sub(r"0x[0-9a-fA-F]+", "X", reason)
    return re.sub(r"\d+", "N", reason)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump_dir")
    ap.add_argument("--filter", default="")
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--show", type=int, default=40)
    ap.add_argument("--out", default="spv", help="output subdirectory of work/air_corpus")
    ap.add_argument("--target-env", default="vulkan1.3")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    exe = build()
    out_dir = WORK / args.out
    suffix = "" if args.out == "spv" else f"_{args.out}"
    if out_dir.exists():
        for f in out_dir.glob("*.spv"):
            f.unlink()
    cmd = [str(exe), args.dump_dir, str(out_dir)] + ([args.filter] if args.filter else [])
    res = subprocess.run(cmd, capture_output=True, text=True)
    (WORK / f"results{suffix}.tsv").write_text(res.stdout, encoding="utf-8")
    sys.stderr.write(res.stderr)

    fails = collections.Counter()
    per_stage = collections.Counter()
    oks = []
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        name, stage, status, reason = parts[0], parts[1], parts[2], parts[3]
        per_stage[(stage, status)] += 1
        if status == "fail":
            fails[f"{stage} | {normalize(reason)}"] += 1
        elif status == "ok":  # "linked": a ray tracing function, checked as part of the kernels that link it
            oks.append(name)
    print("stage results:", dict(sorted(per_stage.items())))
    print(f"-- translation failures (top {args.show}) --")
    for reason, n in fails.most_common(args.show):
        print(f"{n:6d} {reason[:200]}")

    if args.no_val:
        return 0
    val = find_spirv_val()
    if not val:
        print("spirv-val not found; skipping validation")
        return 0
    val_errs = collections.Counter()
    examples = {}
    bad = 0

    def validate(spv):
        r = subprocess.run([str(val), "--target-env", args.target_env, str(spv)], capture_output=True, text=True)
        return spv, r.returncode, (r.stderr or r.stdout)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        for spv, rc, text in pool.map(validate, sorted(out_dir.glob("*.spv"))):
            if rc != 0:
                bad += 1
                msg = text.strip().splitlines()
                first = msg[0] if msg else "?"
                key = normalize(re.sub(r"'[^']*'", "'?'", first))[:180]
                val_errs[key] += 1
                examples.setdefault(key, spv.name)
    print(f"-- spirv-val ({args.target_env}): {len(oks) - bad} valid / {bad} invalid of {len(oks)} --")
    for key, n in val_errs.most_common(args.show):
        print(f"{n:6d} {key}   e.g. {examples[key]}")
    (WORK / f"val_errors{suffix}.txt").write_text(
        "\n".join(f"{n}\t{k}\t{examples[k]}" for k, n in val_errs.most_common()), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
