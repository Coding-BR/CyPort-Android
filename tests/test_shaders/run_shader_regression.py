#!/usr/bin/env python3
"""Shader translator regression check on the PC: AIR -> SPIR-V over the shaders of every game we have, then spirv-val.

Usage:
  python tests/test_shaders/run_shader_regression.py                 # run, compare with the saved baseline
  python tests/test_shaders/run_shader_regression.py --save-baseline # run and make this the baseline
  python tests/test_shaders/run_shader_regression.py --sets cp_main,stray --configs qcom

Corpus sets (a set whose source is missing on this machine is skipped with a note):
  cp_main      Cyberpunk 2077, work/shaders/shadermetal_final.cache (graphics, 20 109 functions)
  cp_static    Cyberpunk 2077, work/shaders/staticshadermetal_final.cache (compute)
  lop_global   Lies of P, Global_SF_METAL_SM5.0.metallib (UE4 4.27 global shaders), read in place, never written
  lop_chunk1   Lies of P, LiesofP_Chunk1_SF_METAL_SM5.0.metallib (materials)
  stray        Stray, the AIR dump of the Stray port (D:/Ports/Stray/work/shader_dump_dev)
Driver configurations (the translator emits different code for them):
  turnip       defaults (Mesa Turnip)
  qcom         Qualcomm's driver: no clustered subgroup ops, u64 split by convert + shift, broadcasts from active lanes

Per set and configuration it records every module (translated or not, valid or not, size, SHA-1 of the SPIR-V) in
work/air_corpus/regress/<set>_<config>.json; the baseline is regress/baseline/<same name>. The comparison lists:
  REGRESSION  a module that translated before and now fails, or was valid and now is not (exit code 1)
  fixed       the other way round
  changed     the SPIR-V differs (expected after a translator change; the size delta shows the direction)
Game files are only read. Outputs stay under work/ (ignored by git).
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_air_corpus as corpus  # noqa: E402  (build(), find_spirv_val(), ROOT, WORK)

ROOT = corpus.ROOT
REG = corpus.WORK / "regress"
LOP = Path(r"D:\Ports\Lies of P\Lies of P\Lies Of P.app\Contents\UE4\LiesofP\Content")
SETS = {
    "cp_main": ROOT / "work" / "shaders" / "shadermetal_final.cache",
    "cp_static": ROOT / "work" / "shaders" / "staticshadermetal_final.cache",
    "lop_global": LOP / "Global_SF_METAL_SM5.0.metallib",
    "lop_chunk1": LOP / "LiesofP_Chunk1_SF_METAL_SM5.0.metallib",
    "stray": Path(r"D:\Ports\Stray\work\shader_dump_dev"),
}
CONFIGS = {
    "turnip": {},
    "qcom": {"CYP_CORPUS_NO_CLUSTERED": "1", "CYP_CORPUS_NO_U64_BITCAST": "1", "CYP_CORPUS_SG_ACTIVE_SOURCE": "1"},
}


def run_one(exe, val, set_name, src, cfg_name, jobs):
    """Translates one set in one configuration, validates, returns {module: record}."""
    out_dir = REG / "spv" / f"{set_name}_{cfg_name}"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    env = dict(os.environ)
    for k in ("CYP_CORPUS_NO_CLUSTERED", "CYP_CORPUS_NO_U64_BITCAST", "CYP_CORPUS_SG_ACTIVE_SOURCE"):
        env.pop(k, None)
    env.update(CONFIGS[cfg_name])
    t0 = time.time()
    res = subprocess.run([str(exe), str(src), str(out_dir)], capture_output=True, text=True, env=env)
    mods = {}
    for line in res.stdout.splitlines():
        parts = line.split("\t")
        if len(parts) < 4 or parts[2] == "linked":
            continue
        name = parts[0][:-7] if parts[0].endswith(".air.bc") else parts[0]
        mods[name] = {"stage": parts[1], "ok": parts[2] == "ok", "reason": parts[3] if parts[2] != "ok" else ""}
    t_tr = time.time() - t0

    def check(name):
        spv = out_dir / f"{name}.spv"
        data = spv.read_bytes()
        r = subprocess.run([str(val), "--target-env", "vulkan1.3", str(spv)], capture_output=True, text=True) \
            if val else None
        msg = "" if r is None or r.returncode == 0 else ((r.stderr or r.stdout).strip().splitlines() or ["?"])[0]
        return name, hashlib.sha1(data).hexdigest()[:16], len(data) // 4, r is None or r.returncode == 0, msg

    ok_names = [n for n, m in mods.items() if m["ok"]]
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool:
        for name, sha, words, valid, msg in pool.map(check, ok_names):
            mods[name].update(sha=sha, words=words, valid=valid, val_error=msg[:300])
    print(f"   {set_name}/{cfg_name}: {len(mods)} functions in {t_tr:.0f} s + validation {time.time() - t0 - t_tr:.0f} s",
          flush=True)
    return mods


def summary(mods):
    ok = sum(1 for m in mods.values() if m["ok"])
    valid = sum(1 for m in mods.values() if m.get("valid"))
    words = sum(m.get("words", 0) for m in mods.values())
    return len(mods), ok, valid, words


def compare(name, cur, base):
    regress, fixed, changed, grew, shrank = [], [], 0, 0, 0
    words_delta = 0
    for k, m in cur.items():
        b = base.get(k)
        if b is None:
            continue
        if b["ok"] and not m["ok"]:
            regress.append(f"{k}: now fails to translate: {m['reason'][:160]}")
        elif b.get("valid") and m["ok"] and not m.get("valid"):
            regress.append(f"{k}: SPIR-V now invalid: {m.get('val_error', '')[:160]}")
        elif (not b["ok"] and m["ok"] and m.get("valid")) or (b["ok"] and not b.get("valid") and m.get("valid")):
            fixed.append(k)
        if m["ok"] and b["ok"] and m.get("sha") != b.get("sha"):
            changed += 1
            d = m.get("words", 0) - b.get("words", 0)
            words_delta += d
            grew += d > 0
            shrank += d < 0
    gone = [k for k in base if k not in cur]
    print(f"   {name}: {len(regress)} REGRESSIONS, {len(fixed)} fixed, {changed} changed "
          f"({shrank} smaller, {grew} larger, {words_delta:+d} words), {len(gone)} no longer present")
    for r in regress[:15]:
        print(f"      REGRESSION {r}")
    if len(regress) > 15:
        print(f"      ... {len(regress) - 15} more in {REG / (name + '.json')}")
    return len(regress)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default=",".join(SETS))
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--save-baseline", action="store_true")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    exe = corpus.build()
    val = corpus.find_spirv_val()
    if not val:
        print("spirv-val not found: modules are translated but not validated")
    REG.mkdir(parents=True, exist_ok=True)
    (REG / "baseline").mkdir(exist_ok=True)

    jobs = []
    for s in args.sets.split(","):
        src = SETS[s]
        if not src.exists():
            print(f"-- {s}: source missing ({src}), skipped")
            continue
        for c in args.configs.split(","):
            jobs.append((s, src, c))
    # Each translation is one single-threaded process: run the sets side by side, validation shares the rest.
    results = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, min(len(jobs), 4))) as pool:
        futs = {pool.submit(run_one, exe, val, s, src, c, max(1, args.jobs // 2)): f"{s}_{c}" for s, src, c in jobs}
        for f in concurrent.futures.as_completed(futs):
            results[futs[f]] = f.result()

    regressions = 0
    print("\n-- results (functions / translated / valid SPIR-V / total words) --")
    for name in sorted(results):
        mods = results[name]
        (REG / f"{name}.json").write_text(json.dumps(mods, indent=0, sort_keys=True), encoding="utf-8")
        n, ok, valid, words = summary(mods)
        print(f"   {name:18s} {n:6d} {ok:6d} ({100 * ok / max(n, 1):5.1f} %) {valid:6d} ({100 * valid / max(n, 1):5.1f} %) "
              f"{words:10d}")
    print("\n-- against the baseline --")
    for name in sorted(results):
        base_file = REG / "baseline" / f"{name}.json"
        if args.save_baseline:
            shutil.copyfile(REG / f"{name}.json", base_file)
            print(f"   {name}: saved as the baseline")
        elif base_file.exists():
            regressions += compare(name, results[name], json.loads(base_file.read_text(encoding="utf-8")))
        else:
            print(f"   {name}: no baseline yet (--save-baseline)")
    return 1 if regressions else 0


if __name__ == "__main__":
    sys.exit(main())
