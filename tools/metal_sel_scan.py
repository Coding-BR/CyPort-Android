#!/usr/bin/env python3
"""Which Objective-C selectors the game's C++ code really sends (read-only scan of the Mach-O).

The game calls Metal through metal-cpp: every selector of the wrapper is a C string in __TEXT,__cstring whether it is
used or not, a static initializer turns each into a SEL (sel_registerName) and stores it in a global slot, and a call
site loads that slot (adrp + ldr) before objc_msgSend. So a selector's string proves nothing; the number of loads of
its slot does. This finds the initializer(s), maps slot -> selector, and counts the loads outside the initializer.

    py -3 tools/metal_sel_scan.py <Cyberpunk2077 binary> [--out work/metal_selectors.tsv]
                                  [--filter <regex> [--sites]] [--runtime runtime]

--filter prints the matching selectors with their load counts (--sites adds the address of every load); --runtime
lists selectors the game loads at least once that no string literal in that directory's sources names.
"""
from __future__ import annotations

import argparse
import array
import collections
import re
import struct
import sys
from pathlib import Path

SEEDS = (b"newBufferWithLength:options:", b"newCommandQueue", b"commandBuffer", b"supportsRaytracing")
RET = 0xD65F03C0


def sections(data: bytes):
    magic, _, _, _, ncmds = struct.unpack_from("<IiiII", data, 0)
    if magic != 0xFEEDFACF:
        sys.exit("not a 64-bit Mach-O")
    out, off = {}, 32
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            seg = data[off + 8:off + 24].rstrip(b"\0").decode()
            so = off + 72
            for _ in range(struct.unpack_from("<I", data, off + 64)[0]):
                name = data[so:so + 16].rstrip(b"\0").decode()
                addr, length, foff = struct.unpack_from("<QQI", data, so + 32)
                out[f"{seg},{name}"] = (addr, length, foff)
                so += 80
        off += size
    return out


def adrp_target(insn: int, pc: int) -> int:
    imm = (((insn >> 5) & 0x7FFFF) << 2) | ((insn >> 29) & 3)
    if imm & (1 << 20):
        imm -= 1 << 21
    return (pc & ~0xFFF) + (imm << 12)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("binary")
    ap.add_argument("--out")
    ap.add_argument("--filter")
    ap.add_argument("--sites", action="store_true", help="with --filter: print the address of every load")
    ap.add_argument("--runtime")
    args = ap.parse_args()

    data = Path(args.binary).read_bytes()
    sect = sections(data)
    text_addr, text_size, text_off = sect["__TEXT,__text"]
    cstr_addr, cstr_size, cstr_off = sect["__TEXT,__cstring"]
    code = array.array("I")
    code.frombytes(data[text_off:text_off + (text_size & ~3)])

    def cstring(addr: int) -> str | None:
        if not cstr_addr <= addr < cstr_addr + cstr_size:
            return None
        o = cstr_off + addr - cstr_addr
        return data[o:data.index(b"\0", o)].decode("latin-1")

    # 1. Call sites of sel_registerName on a seed selector locate the initializer(s).
    seed_pages = set()
    for s in SEEDS:
        i = data.find(b"\0" + s + b"\0", cstr_off, cstr_off + cstr_size)
        if i >= 0:
            seed_pages.add((cstr_addr + i + 1 - cstr_off) & ~0xFFF)
    seed_sites = [i for i, insn in enumerate(code)
                  if insn & 0x9F000000 == 0x90000000 and adrp_target(insn, text_addr + i * 4) in seed_pages]

    # 2. Walk every function that holds such a site, tracking adrp / add / mov: `bl` turns the C string in x0 into
    #    its SEL, `str` of that SEL to a known address is the slot.
    slots: dict[int, str] = {}
    init_ranges: list[tuple[int, int]] = []
    done = set()
    for site in seed_sites:
        start = site
        while start > 0 and code[start - 1] != RET:
            start -= 1
        if start in done:
            continue
        done.add(start)
        regs: dict[int, object] = {}
        found, i = 0, start
        while i < len(code) and code[i] != RET:
            insn, pc = code[i], text_addr + i * 4
            rd = insn & 31
            if insn & 0x9F000000 == 0x90000000:  # adrp
                regs[rd] = adrp_target(insn, pc)
            elif insn & 0xFFC00000 == 0x91000000:  # add xd, xn, #imm
                base = regs.get((insn >> 5) & 31)
                regs[rd] = base + ((insn >> 10) & 0xFFF) if isinstance(base, int) else None
            elif insn & 0xFFE0FFE0 == 0xAA0003E0:  # mov xd, xm
                regs[rd] = regs.get((insn >> 16) & 31)
            elif insn & 0xFC000000 == 0x94000000:  # bl
                arg = regs.get(0)
                name = cstring(arg) if isinstance(arg, int) else None
                for r in range(19):
                    regs.pop(r, None)
                if name:
                    regs[0] = ("sel", name)
            elif insn & 0xFFC00000 == 0xF9000000:  # str xt, [xn, #imm]
                val, base = regs.get(rd), regs.get((insn >> 5) & 31)
                if isinstance(val, tuple) and isinstance(base, int):
                    slots[base + ((insn >> 10) & 0xFFF) * 8] = val[1]
                    found += 1
            else:
                regs.pop(rd, None)  # anything else: forget what the destination register held
            i += 1
        if found > 8:
            init_ranges.append((start, i))
    if not slots:
        sys.exit("no selector initializer found (not metal-cpp, or a different code shape)")

    # 3. Loads of a slot anywhere else. The slots are merged into one block, so a call site forms the address as
    #    adrp + add (the block's base, possibly kept in a register for several sends) + the ldr's own offset.
    #    Registers are tracked only while one of them holds an address near the block, which keeps this fast.
    lo, hi = (min(slots) & ~0xFFF) - 0x10000, max(slots)
    loads: collections.Counter[int] = collections.Counter()
    sites: dict[int, list[int]] = collections.defaultdict(list)
    in_init = lambda i: any(a <= i < b for a, b in init_ranges)  # noqa: E731
    regs: dict[int, int] = {}
    for i, insn in enumerate(code):
        if insn & 0x9F000000 == 0x90000000:  # adrp
            target = adrp_target(insn, text_addr + i * 4)
            if lo <= target <= hi:
                regs[insn & 31] = target
            elif regs:
                regs.pop(insn & 31, None)
            continue
        if not regs:
            continue
        rd, rn, op = insn & 31, (insn >> 5) & 31, insn & 0xFFC00000
        if op == 0xF9400000:  # ldr xt, [xn, #imm]
            base = regs.get(rn)
            if base is not None and base + ((insn >> 10) & 0xFFF) * 8 in slots and not in_init(i):
                loads[base + ((insn >> 10) & 0xFFF) * 8] += 1
                sites[base + ((insn >> 10) & 0xFFF) * 8].append(text_addr + i * 4)
            regs.pop(rd, None)
        elif op == 0x91000000:  # add xd, xn, #imm
            base = regs.get(rn)
            if base is not None:
                regs[rd] = base + ((insn >> 10) & 0xFFF)
            else:
                regs.pop(rd, None)
        elif insn & 0xFFE0FFE0 == 0xAA0003E0:  # mov xd, xm
            src = regs.get((insn >> 16) & 31)
            if src is not None:
                regs[rd] = src
            else:
                regs.pop(rd, None)
        elif insn & 0xFC000000 == 0x94000000:  # bl: the caller-saved registers are gone
            for r in [r for r in regs if r < 19]:
                del regs[r]
        elif insn == RET:
            regs.clear()
        elif insn & 0x3B000000 != 0x39000000 and insn & 0x3A000000 != 0x28000000:
            regs.pop(rd, None)  # not a store (str / stp keep their Rt): the destination register changes

    rows = sorted(((loads.get(slot, 0), name, slot) for slot, name in slots.items()), key=lambda r: (-r[0], r[1]))
    used = [r for r in rows if r[0]]
    print(f"{len(slots)} selector slots in {len(init_ranges)} initializer(s); {len(used)} loaded by code, "
          f"{len(rows) - len(used)} never")
    if args.out:
        Path(args.out).write_text("loads\tselector\tslot\n" + "".join(f"{n}\t{s}\t0x{a:x}\n" for n, s, a in rows),
                                  encoding="utf-8")
        print(f"table: {args.out}")
    if args.filter:
        rx = re.compile(args.filter)
        for n, s, slot in rows:
            if rx.search(s):
                print(f"{n:6d}  {s}" + ("  @ " + " ".join(f"0x{a:x}" for a in sites[slot]) if args.sites else ""))
    if args.runtime:
        known = set()
        for f in Path(args.runtime).rglob("*"):
            if f.suffix in (".cpp", ".inl", ".hpp", ".mm") and "third_party" not in f.parts:
                known.update(re.findall(r'"([A-Za-z_][\w:]*)"', f.read_text(encoding="utf-8", errors="replace")))
        missing = [(n, s) for n, s, _ in used if s not in known]
        print(f"loaded by the game but not named anywhere in {args.runtime}: {len(missing)}")
        for n, s in missing:
            print(f"{n:6d}  {s}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
