#!/usr/bin/env python3
"""Compare two on-demand frame probe dumps (cyport_probe_f<frame>_<label>.txt) of ONE run.

Take one frame that shows a defect and one clean frame at the same camera spot, then pull both dumps from the phone's
log folder. The script lines the sample sets of the two frames up (same texture, mip, layer and role, n-th
occurrence) and picks the points of interest: grid points whose final screen image is much darker in the bad frame
(or the points given with --points). For those points it walks the frame in queue order and prints every sample set
where they differ, marking the first one. That is the pass or dispatch where the defect enters.

    py -3 tools/probe_diff.py <bad dump> <good dump> [--points "i,j i,j ..."] [--thr 0.25] [--all]

Texture ids are only stable inside one run, so both dumps must come from the same launch. Grid point (i, j) is image
texel x = floor((2i+1)*w/(2*grid)), y = floor((2j+1)*h/(2*grid)) of each set (see the dump header).
"""
from __future__ import annotations

import argparse
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

HDR = re.compile(r"^R (\S+) (\d+) (0x[0-9a-f]+) (-?\d+) (\d+) (\d+) (\d+) (\d+) \| (.*)$")
GRID = re.compile(r"grid (\d+)x(\d+)")


class Set:
    __slots__ = ("logged", "seq", "tex", "fmt", "w", "h", "mip", "layer", "where", "role", "vals")

    def __init__(self, m: re.Match):
        self.logged = m.group(1)
        self.seq = int(m.group(2))
        self.tex = m.group(3)
        self.fmt = int(m.group(4))
        self.w, self.h, self.mip, self.layer = (int(m.group(k)) for k in (5, 6, 7, 8))
        self.where = m.group(9)
        self.role = role_of(self.where)
        self.vals: list[tuple[float, ...]] | None = None


def role_of(where: str) -> str:
    """Where-text without the frame-specific numbers: 'att0 AFTER', 'color0 BEFORE', 'SCREEN INPUT 1', 'compute'."""
    m = re.match(r"(?:pass|cs)#\d+ (.*)", where)
    rest = m.group(1) if m else where
    if rest.startswith("AFTER compute"):
        return "compute"
    m = re.match(r"(att\d+ AFTER|color\d+ BEFORE|depth BEFORE|SCREEN INPUT fs texture \d+)", rest)
    return m.group(1) if m else rest[:24]


def parse_texel(t: str) -> tuple[float, ...]:
    if t.startswith("x"):
        return (float("nan"),)
    return tuple(float(c) for c in t.split(","))


def load(path: Path) -> tuple[int, list[Set]]:
    grid = 16
    sets: list[Set] = []
    last: dict[tuple, list] = {}
    cur: Set | None = None
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("#"):
                m = GRID.search(line)
                if m:
                    grid = int(m.group(1))
                continue
            if line.startswith("R "):
                m = HDR.match(line.rstrip("\n"))
                cur = Set(m) if m else None
                if cur:
                    sets.append(cur)
                continue
            if line.startswith("V") and cur is not None:
                key = (cur.tex, cur.mip, cur.layer)
                body = line[1:].strip()
                if body == "=":
                    cur.vals = last.get(key)
                else:
                    cur.vals = [parse_texel(t) for t in body.split()]
                    last[key] = cur.vals
    return grid, sets


def align(a: list[Set], b: list[Set]) -> list[tuple[Set, Set | None]]:
    seen: dict[tuple, int] = defaultdict(int)
    keyed_b: dict[tuple, Set] = {}
    for s in b:
        k = (s.tex, s.mip, s.layer, s.role)
        keyed_b[k + (seen[k],)] = s
        seen[k] += 1
    seen.clear()
    out = []
    for s in a:
        k = (s.tex, s.mip, s.layer, s.role)
        out.append((s, keyed_b.get(k + (seen[k],))))
        seen[k] += 1
    return out


def lum(v: tuple[float, ...]) -> float:
    if not v or any(math.isnan(c) for c in v[:3]):
        return float("nan")
    if len(v) >= 3:
        return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]
    return v[0]


def differs(x: tuple[float, ...], y: tuple[float, ...], thr: float) -> bool:
    for p, q in zip(x, y):
        if math.isnan(p) != math.isnan(q):
            return True
        if math.isnan(p):
            continue
        if abs(p - q) > max(0.02, thr * max(abs(p), abs(q))):
            return True
    return False


def fmt_v(v: tuple[float, ...]) -> str:
    return "(" + ",".join(f"{c:.3g}" for c in v) + ")"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bad")
    ap.add_argument("good")
    ap.add_argument("--points", help='grid points "i,j i,j ..." (default: darker on screen in the bad frame)')
    ap.add_argument("--thr", type=float, default=0.25, help="relative difference that counts (default 0.25)")
    ap.add_argument("--all", action="store_true", help="print every differing set, not only the first 60")
    args = ap.parse_args()

    grid, bad = load(Path(args.bad))
    grid_b, good = load(Path(args.good))
    if grid != grid_b:
        sys.exit(f"grids differ ({grid} vs {grid_b})")
    pairs = align(bad, good)
    matched = sum(1 for _, g in pairs if g is not None)
    print(f"bad: {len(bad)} sets, good: {len(good)} sets, {matched} lined up; grid {grid}x{grid}")

    if args.points:
        poi = [tuple(int(c) for c in p.split(",")) for p in args.points.split()]
        poi = [j * grid + i for i, j in poi]
    else:
        # The image that goes to the screen: the last 'SCREEN INPUT' set present in both frames, else the last
        # large colour set.
        final = [(s, g) for s, g in pairs if g is not None and s.role.startswith("SCREEN INPUT") and s.vals and g.vals]
        if not final:
            final = [(s, g) for s, g in pairs if g is not None and s.vals and g.vals and s.w >= 480 and s.fmt != 130]
        if not final:
            sys.exit("no screen image in both dumps: give --points")
        s, g = final[-1]
        poi = [k for k in range(min(len(s.vals), len(g.vals)))
               if not math.isnan(lum(g.vals[k])) and lum(g.vals[k]) > 0.02 and lum(s.vals[k]) < 0.5 * lum(g.vals[k])]
        print(f"points of interest from {s.where[:60]} ({s.tex} {s.w}x{s.h}): {len(poi)} grid points at most half "
              f"as bright in the bad frame")
        for k in poi[:24]:
            print(f"   ({k % grid},{k // grid}) bad {fmt_v(s.vals[k])} good {fmt_v(g.vals[k])}")
        if not poi:
            print("nothing darker on screen: give --points")
            return 0

    # Work the CPU recorded differently: render passes whose draw counts differ between the two frames.
    dd = []
    for s, g in pairs:
        if g is None or s.role != "att0 AFTER":  # one line per pass
            continue
        ms, mg = re.search(r"draws=(\d+)", s.where), re.search(r"draws=(\d+)", g.where)
        if ms and mg and ms.group(1) != mg.group(1):
            dd.append((s, int(ms.group(1)), int(mg.group(1))))
    print(f"render passes with different draw counts: {len(dd)}")
    for s, nb, ng in dd[:20]:
        print(f"   q={s.seq} {s.tex} {s.w}x{s.h}: bad {nb} draws, good {ng} | {s.where[:110]}")

    shown, first = 0, None
    prev: dict[tuple, tuple] = {}
    for s, g in pairs:
        if g is None or not s.vals or not g.vals:
            continue
        key = (s.tex, s.mip, s.layer)
        if prev.get(key) == (id(s.vals), id(g.vals)):
            continue  # both sets repeat the previous snapshot of this texture
        prev[key] = (id(s.vals), id(g.vals))
        diff = [k for k in poi if k < len(s.vals) and k < len(g.vals) and differs(s.vals[k], g.vals[k], args.thr)]
        if not diff:
            continue
        mark = ""
        if first is None:
            first = s
            mark = "  <== FIRST"
        if shown < 60 or args.all:
            k = diff[0]
            print(f"{s.logged:>5} q={s.seq} {s.tex} fmt={s.fmt} {s.w}x{s.h} m{s.mip} {s.role:<26} "
                  f"{len(diff):>3}/{len(poi)} pts, ({k % grid},{k // grid}) bad {fmt_v(s.vals[k])} "
                  f"good {fmt_v(g.vals[k])}{mark}")
            print(f"        {s.where[:150]}")
        shown += 1
    if first is None:
        print("the points of interest never differ in the lined-up sets")
    elif shown > 60 and not args.all:
        print(f"... {shown - 60} more differing sets (--all)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
