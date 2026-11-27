#!/usr/bin/env python3
"""Measurement M1 (docs/optimization-audit-4.md): how SurfaceFlinger composes the game's surface. Read over adb while
the game runs; nothing is installed or changed on the phone.

`dumpsys SurfaceFlinger` has, per display, an "HWC layers" table with each visible layer's composition type and
transform:

    Comp Type  DEVICE  the display hardware scans the buffer out itself (overlay): no GPU work, nothing to gain
               CLIENT  SurfaceFlinger draws the layer with the GPU into the frame buffer: an extra full-screen pass on
                       the same GPU the game uses every refresh
    Transform  0 / NONE  the buffer is already in the display's orientation (pre-rotation works)
               ROT_90 / ROT_270 / ...  the display hardware (or, with CLIENT, the GPU) rotates the buffer

The script takes `--samples` dumps `--interval` seconds apart (the table changes when a panel or a toast shows up),
prints the game's rows and those of the layers above it, and a verdict. The picture's orientation on the screen
still needs a look by eye.

Usage:
    py -3 tools/sf_layers.py [--samples 5] [--interval 1] [--match cyport] [--save FILE]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys
import time

ADB = pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / "adb.exe"

COMP_TYPES = ("DEVICE", "CLIENT", "SOLID_COLOR", "CURSOR", "SIDEBAND", "DISPLAY_DECORATION",
              "REFRESH_RATE_INDICATOR", "INVALID")
DEFAULT_MATCH = ("cyport", "ludashi")


def adb(*args: str, timeout: int = 60) -> str:
    r = subprocess.run([str(ADB), *args], capture_output=True, timeout=timeout)
    if r.returncode != 0 and not r.stdout:
        sys.exit(f"adb {' '.join(args)} failed: {r.stderr.decode('utf-8', 'replace').strip()}")
    return r.stdout.decode("utf-8", "replace")


def hwc_tables(dump: str) -> list[tuple[str, list[dict]]]:
    """[(display header, [row])]; a row is {name, comp, transform, cells}. Tolerant of the column layout: the layer
    name sits on its own line, the next line with '|' carries the cells; the composition type is the cell that is
    one of COMP_TYPES and the transform the cell after it."""
    tables: list[tuple[str, list[dict]]] = []
    rows: list[dict] | None = None
    name = ""
    for ln in dump.splitlines():
        if "HWC layers" in ln:
            rows = []
            tables.append((ln.strip(), rows))
            name = ""
            continue
        if rows is None:
            continue
        s = ln.strip()
        if not s:
            if rows:  # the table ends at the first empty line after its rows
                rows = None
            continue
        if set(s) <= set("-="):
            continue
        if "|" not in s:
            if not s.startswith("Layer name"):
                name = s
            continue
        cells = [c.strip() for c in s.split("|")]
        comp_i = next((i for i, c in enumerate(cells) if c in COMP_TYPES), -1)
        if comp_i < 0:
            continue  # the column header line
        transform = cells[comp_i + 1] if comp_i + 1 < len(cells) else "?"
        rows.append({"name": name, "comp": cells[comp_i], "transform": transform, "cells": cells})
    return tables


def is_rotated(transform: str) -> bool:
    t = transform.strip().upper()
    return t not in ("0", "NONE", "", "?")


def layer_details(dump: str, match: tuple[str, ...]) -> list[str]:
    """Lines about the game's layers from the per-layer part of the dump (buffer size, format, transforms)."""
    keys = re.compile(r"(transform|buffer|format|dataspace|rotation|crop|frame=|composition|z=)", re.I)
    out: list[str] = []
    lines = dump.splitlines()
    for i, ln in enumerate(lines):
        if not any(m in ln for m in match) or "HWC" in ln:
            continue
        if not re.match(r"\s*[+*-]?\s*(Layer|BufferStateLayer|SurfaceView|\w+Layer)\b", ln) and "Layer" not in ln:
            continue
        out.append(ln.rstrip())
        for nxt in lines[i + 1:i + 40]:
            if re.match(r"\s*[+*]\s*\w*Layer", nxt):
                break
            if keys.search(nxt):
                out.append("    " + nxt.strip())
        if len(out) > 200:
            break
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--interval", type=float, default=1.0)
    ap.add_argument("--match", action="append", help="substring of the game's layer name (default: cyport, ludashi)")
    ap.add_argument("--save", help="also write the last full dumpsys output to this file")
    args = ap.parse_args()
    match = tuple(args.match) if args.match else DEFAULT_MATCH
    if not ADB.exists():
        sys.exit(f"adb not found at {ADB}")
    devs = [ln for ln in adb("devices").splitlines()[1:] if ln.strip().endswith("device")]
    if not devs:
        sys.exit("no phone on adb (adb devices lists none)")

    seen: dict[tuple[str, str], int] = {}  # (comp, transform) of the game's layers -> samples
    game_rows = 0
    last = ""
    for k in range(args.samples):
        if k:
            time.sleep(args.interval)
        last = adb("shell", "dumpsys", "SurfaceFlinger")
        print(f"--- sample {k + 1}/{args.samples}")
        tables = hwc_tables(last)
        if not tables:
            print("  no 'HWC layers' table in the dump (different Android layout?) - use --save and read it by hand")
        for header, rows in tables:
            if not rows:
                continue
            mine = [i for i, r in enumerate(rows) if any(m in r["name"] for m in match)]
            if not mine:
                continue
            print(f"  {header}")
            for i, r in enumerate(rows):
                if i < mine[0]:
                    continue  # layers below the game (wallpaper, the launcher's own window)
                tag = "GAME " if i in mine else "above"
                print(f"    {tag} {r['comp']:<12} transform {r['transform']:<8} {r['name'][:110]}")
                if i in mine:
                    game_rows += 1
                    key = (r["comp"], r["transform"])
                    seen[key] = seen.get(key, 0) + 1
    if args.save:
        pathlib.Path(args.save).write_text(last, encoding="utf-8")
        print(f"full dump of the last sample: {args.save}")

    details = layer_details(last, match)
    if details:
        print("--- the game's layers in the per-layer dump (last sample)")
        for ln in details:
            print(ln)

    print("--- verdict (M1)")
    if not game_rows:
        print(f"  no HWC row matched {match}: is the game in the foreground? (--match to change the name)")
        return 1
    for (comp, tr), n in sorted(seen.items(), key=lambda kv: -kv[1]):
        print(f"  {n} game rows: {comp}, transform {tr}")
    client = sum(n for (comp, _), n in seen.items() if comp == "CLIENT")
    rotated = sum(n for (_, tr), n in seen.items() if is_rotated(tr))
    if client:
        print("  CLIENT composition: SurfaceFlinger redraws the game's frame with the GPU every refresh -> find why "
              "(rotation, scaling, format, a layer above) before anything else in plan stage 2")
    else:
        print("  DEVICE (overlay) composition: no GPU work in SurfaceFlinger for the game's frame")
    if rotated:
        print("  the display rotates the game's buffer: pre-rotation is not in effect")
    else:
        print("  no transform on the game's buffer: pre-rotation in effect (check the picture's orientation by eye)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
