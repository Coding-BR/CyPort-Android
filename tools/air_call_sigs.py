#!/usr/bin/env python3
"""Histogram of AIR intrinsic call signatures over a shader corpus (evidence for translator lowering).

Usage:
  1. Dump the raw AIR bitcode of a cache next to the translated modules:
       $env:CYP_CORPUS_DUMP_BC = "1"
       work\\air_corpus\\air_corpus.exe work\\shaders\\shadermetal_final.cache <bc_dir>
  2. python tools/air_call_sigs.py <llvm-dis.exe> <bc_dir> <out.txt> [callee_regex]

callee_regex defaults to texture sampling (air.sample*/gather*/calculate*). SSA operands are normalized
to %v and constants are kept, so the output shows which argument forms (level vs bias flags, offsets,
min_lod clamps) the game actually uses, counted per shader stage.
"""
import collections
import concurrent.futures as cf
import os
import re
import subprocess
import sys


def main():
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    dis, bc_dir, out = sys.argv[1], sys.argv[2], sys.argv[3]
    callee = sys.argv[4] if len(sys.argv) > 4 else r"air\.(?:sample|gather|calculate)[\w.]*"
    pat = re.compile(r"call [^@]*@(" + callee + r")\((.*)\)")
    files = [os.path.join(bc_dir, f) for f in os.listdir(bc_dir) if f.endswith(".air.bc")]

    def stage(f):
        m = re.search(r"_(vs|fs|cs)_[0-9a-f]+", os.path.basename(f))
        return m.group(1) if m else "?"

    def work(f):
        try:
            txt = subprocess.run([dis, f, "-o", "-"], capture_output=True, text=True, timeout=120).stdout
        except (OSError, subprocess.SubprocessError):
            return f, None
        res = []
        for line in txt.splitlines():
            m = pat.search(line)
            if m:
                res.append((m.group(1), re.sub(r"%[\w.]+", "%v", m.group(2))))
        return f, res

    names, sigs, example = collections.Counter(), collections.Counter(), {}
    failed = 0
    with cf.ThreadPoolExecutor(max_workers=max(4, os.cpu_count() or 4)) as ex:
        for f, res in ex.map(work, files):
            if res is None:
                failed += 1
                continue
            st = stage(f)
            for n, a in res:
                names[(st, n)] += 1
                sigs[(st, n, a)] += 1
                example.setdefault((st, n, a), os.path.basename(f))
    with open(out, "w", encoding="utf-8") as o:
        o.write(f"files={len(files)} disassembly_failed={failed}\n== by name ==\n")
        for (st, n), c in sorted(names.items(), key=lambda x: -x[1]):
            o.write(f"{c:7d} {st} {n}\n")
        o.write("== by signature ==\n")
        for (st, n, a), c in sorted(sigs.items(), key=lambda x: -x[1]):
            o.write(f"{c:7d} {st} {n}({a})  e.g. {example[(st, n, a)]}\n")
    print(f"{len(files)} files, {sum(names.values())} calls -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
