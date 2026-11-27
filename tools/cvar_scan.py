#!/usr/bin/env python3
"""Lists the engine's config variables ("cvars") of the Cyberpunk 2077 macOS ARM64 binary. Read-only analysis.

Every config variable is a static object built by a C++ static initializer:

    x0 = &object, x1 = "Group/Name", x2 = "VarName", w3 = flags
    bl   <base constructor>            ; stores vtable, name (+0x08), group (+0x10), flags (+0x28)
    str  <derived vtable>, [object]    ; the type: bool / int / float / ...
    str* <defaults>, [object, #0x29..] ; value and default
    bl   <register>                    ; applies the ini value, adds the object to the registry

The script finds every call of the base constructor, resolves the four arguments by walking the straight-line code
backwards, and prints one row per variable: group, name, flags, object address, vtable address and the constant
stores that follow (the defaults). The output feeds runtime/game/cp2077_cvars.cpp and docs/game-cvars.md.

Usage:
    py -3 tools/cvar_scan.py <Cyberpunk2077 binary> [--out work/cvars.tsv] [--grep TEXT]
"""
from __future__ import annotations

import argparse
import collections
import struct
import sys

# Base constructor of the config variable class, identified by its body (see check_ctor): it must sit here for the
# game build this runtime targets. A different build fails the check instead of producing a wrong table.
CTOR = 0x1012BE4A4
CTOR_WORDS = (0xA9000808, 0xA901FC1F, 0xF9000801, 0x3900A003, 0xD65F03C0)  # stp x8,x2 / stp xzr,xzr / str x1 / strb w3 / ret


def read_macho(path: str):
    with open(path, "rb") as f:
        data = f.read()
    magic, _cpu, _sub, _ft, ncmds, _size, _flags, _res = struct.unpack_from("<IiiIIIII", data, 0)
    if magic != 0xFEEDFACF:
        sys.exit("not a thin 64-bit Mach-O")
    off = 32
    sections = {}
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd == 0x19:  # LC_SEGMENT_64
            segname = data[off + 8:off + 24].rstrip(b"\0").decode()
            nsects = struct.unpack_from("<I", data, off + 64)[0]
            so = off + 72
            for _s in range(nsects):
                sectname = data[so:so + 16].rstrip(b"\0").decode()
                addr, ssize, foff = struct.unpack_from("<QQI", data, so + 32)
                sections.setdefault((segname, sectname), (addr, ssize, foff))
                so += 80
        off += size
    return data, sections


class Image:
    def __init__(self, path: str):
        self.data, self.sections = read_macho(path)
        self.text_addr, self.text_size, self.text_off = self.sections[("__TEXT", "__text")]
        n = self.text_size // 4
        self.words = struct.unpack_from("<%dI" % n, self.data, self.text_off)
        self.ranges = sorted((a, s, o) for (a, s, o) in self.sections.values() if o)

    def idx(self, addr: int) -> int:
        return (addr - self.text_addr) // 4

    def addr(self, idx: int) -> int:
        return self.text_addr + idx * 4

    def u64(self, addr: int) -> int | None:
        for a, s, o in self.ranges:
            if a <= addr < a + s:
                return struct.unpack_from("<Q", self.data, o + (addr - a))[0]
        return None

    def cstr(self, addr: int | None) -> str | None:
        if addr is None:
            return None
        for a, s, o in self.ranges:
            if a <= addr < a + s:
                p = o + (addr - a)
                e = self.data.find(b"\0", p, p + 256)
                if e < 0:
                    return None
                try:
                    return self.data[p:e].decode("ascii")
                except UnicodeDecodeError:
                    return None
        return None


def sx(v: int, bits: int) -> int:
    return v - (1 << bits) if v & (1 << (bits - 1)) else v


def writes_reg(w: int) -> int | None:
    """Destination register of the instruction kinds that appear in these initializers, else None."""
    if (w & 0x9F000000) == 0x90000000 or (w & 0x9F000000) == 0x10000000:  # adrp / adr
        return w & 31
    if (w & 0x1F000000) == 0x11000000:  # add/sub imm
        return w & 31
    if (w & 0x1F800000) == 0x12800000 or (w & 0x1F800000) == 0x12000000:  # movz/movn/movk, logical imm
        return w & 31
    if (w & 0x1F000000) == 0x0A000000 or (w & 0x1F000000) == 0x0B000000:  # logical / add shifted reg (incl. mov)
        return w & 31
    if (w & 0x3B000000) == 0x39000000 and ((w >> 22) & 1):  # ldr imm
        return w & 31
    if (w & 0x3B000000) == 0x18000000:  # ldr literal
        return w & 31
    return None


def resolve(img: Image, reg: int, i: int, depth: int = 0, limit: int = 4000) -> int | None:
    """Value of general register `reg` just before instruction index `i`, or None when it is not a constant."""
    if reg == 31:
        return 0
    if depth > 6:
        return None
    words = img.words
    pending_add = None  # immediate of an `add reg, reg, #imm` waiting for its adrp
    pending_movk = []
    j = i - 1
    stop = max(0, i - limit)
    while j >= stop:
        w = words[j]
        if (w & 0xFC000000) == 0x94000000:  # bl: x0..x18 do not survive
            if reg <= 18:
                return None
            j -= 1
            continue
        if w == 0xD65F03C0 and pending_add is None:  # ret: previous function
            return None
        rd = writes_reg(w)
        if rd != reg:
            j -= 1
            continue
        if (w & 0x9F000000) == 0x90000000:  # adrp
            imm = (((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3)
            page = (img.addr(j) & ~0xFFF) + (sx(imm, 21) << 12)
            return page + (pending_add or 0)
        if (w & 0x9F000000) == 0x10000000:  # adr
            imm = (((w >> 5) & 0x7FFFF) << 2) | ((w >> 29) & 3)
            return img.addr(j) + sx(imm, 21) + (pending_add or 0)
        if (w & 0x7F800000) == 0x11000000:  # add imm (32 or 64 bit)
            rn = (w >> 5) & 31
            imm = (w >> 10) & 0xFFF
            if (w >> 22) & 1:
                imm <<= 12
            if rn == reg:
                pending_add = (pending_add or 0) + imm
                j -= 1
                continue
            base = resolve(img, rn, j, depth + 1)
            return None if base is None else base + imm + (pending_add or 0)
        if pending_add is not None:
            return None
        if (w & 0x7F800000) == 0x52800000:  # movz
            val = ((w >> 5) & 0xFFFF) << (16 * ((w >> 21) & 3))
            for kimm, kshift in pending_movk:
                val = (val & ~(0xFFFF << kshift)) | (kimm << kshift)
            return val
        if (w & 0x7F800000) == 0x72800000:  # movk
            pending_movk.append(((w >> 5) & 0xFFFF, 16 * ((w >> 21) & 3)))
            j -= 1
            continue
        if (w & 0x7F800000) == 0x12800000:  # movn
            val = ~(((w >> 5) & 0xFFFF) << (16 * ((w >> 21) & 3)))
            return val & (0xFFFFFFFFFFFFFFFF if w >> 31 else 0xFFFFFFFF)
        if (w & 0x7FE0FFE0) == 0x2A0003E0:  # mov rd, rm (orr rd, zr, rm)
            return resolve(img, (w >> 16) & 31, j, depth + 1)
        if (w & 0xFFC00000) == 0xF9400000:  # ldr xd, [xn, #imm]: a GOT slot that points into this image
            base = resolve(img, (w >> 5) & 31, j, depth + 1)
            if base is None:
                return None
            raw = img.u64(base + (((w >> 10) & 0xFFF) << 3))
            if raw is None or raw >> 63:  # a bind (imported symbol), not a rebase
                return None
            return 0x100000000 + (raw & 0xFFFFFFFFF)  # DYLD_CHAINED_PTR_64_OFFSET: low 36 bits = image offset
        return None
    return None


def scan(img: Image):
    words = img.words
    if tuple(words[img.idx(CTOR):img.idx(CTOR) + 2]) != (0xD0032DE8, 0x91066108) or \
            tuple(words[img.idx(CTOR) + 2:img.idx(CTOR) + 7]) != CTOR_WORDS:
        sys.exit("config variable constructor not found at %#x: different game build" % CTOR)
    rows = []
    for i, w in enumerate(words):
        if (w & 0xFC000000) != 0x94000000:
            continue
        if img.addr(i) + sx(w & 0x03FFFFFF, 26) * 4 != CTOR:
            continue
        obj = resolve(img, 0, i)
        group = resolve(img, 1, i)
        name = resolve(img, 2, i)
        flags = resolve(img, 3, i)
        # The object stays in the register that x0 was copied from (callee-saved); stores to it follow the call.
        # An element of an array of variables is addressed as base register + offset (add x0, x21, #0x40).
        base_regs = {0: 0}
        for back in range(1, 8):
            pw = words[i - back]
            if (pw & 0x7FE0FFE0) == 0x2A0003E0 and (pw & 31) == 0:
                base_regs[(pw >> 16) & 31] = 0
                break
            if (pw & 0xFF800000) == 0x91000000 and (pw & 31) == 0 and ((pw >> 5) & 31) != 0:
                base_regs[(pw >> 5) & 31] = ((pw >> 10) & 0xFFF) << (12 if (pw >> 22) & 1 else 0)
                break
        vtable = None
        stores = []
        for j in range(i + 1, i + 14):
            x = words[j]
            if (x & 0xFC000000) == 0x94000000 or x == 0xD65F03C0:
                break
            if (x & 0x3B400000) == 0x39000000 and ((x >> 26) & 1) == 0:  # str/strb/strh (int) unsigned offset
                size = x >> 30
                rn = (x >> 5) & 31
                rt = x & 31
                if rn not in base_regs:
                    continue
                off = (((x >> 10) & 0xFFF) << size) - base_regs[rn]
                val = resolve(img, rt, j)
                if off == 0 and size == 3:
                    vtable = val
                else:
                    stores.append("%d@%#x=%s" % (1 << size, off, "?" if val is None else "%#x" % val))
            elif (x & 0x3B400000) == 0x3D000000:  # str of an FP/SIMD register
                size = x >> 30
                rn = (x >> 5) & 31
                if rn in base_regs:
                    stores.append("f%d@%#x" % (1 << size, (((x >> 10) & 0xFFF) << size) - base_regs[rn]))
            elif (x & 0x7FC00000) == 0x29000000:  # stp (int)
                rn = (x >> 5) & 31
                if rn in base_regs:
                    scale = 3 if x >> 31 else 2
                    off = (sx((x >> 15) & 0x7F, 7) << scale) - base_regs[rn]
                    a = resolve(img, x & 31, j)
                    b = resolve(img, (x >> 10) & 31, j)
                    stores.append("%d@%#x=%s,%s" % (1 << scale, off, "?" if a is None else "%#x" % a,
                                                    "?" if b is None else "%#x" % b))
        rows.append({
            "site": img.addr(i), "obj": obj, "group": img.cstr(group), "name": img.cstr(name), "flags": flags,
            "vtable": vtable, "stores": stores,
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("binary")
    ap.add_argument("--out", help="write the full table here (TSV)")
    ap.add_argument("--grep", action="append", default=[], help="print rows whose group/name contains TEXT")
    args = ap.parse_args()
    img = Image(args.binary)
    rows = scan(img)
    resolved = [r for r in rows if r["group"] and r["name"] and r["obj"]]
    print("constructor calls: %d, fully resolved: %d" % (len(rows), len(resolved)))
    by_vt = collections.Counter(r["vtable"] for r in resolved)
    print("vtables (type of the variable):")
    for vt, n in by_vt.most_common(14):
        sample = next(r for r in resolved if r["vtable"] == vt)
        print("  %-12s %5d  e.g. %s/%s  %s" % ("?" if vt is None else "%#x" % vt, n, sample["group"], sample["name"],
                                              " ".join(sample["stores"])))
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as f:
            f.write("group\tname\tflags\tobject\tvtable\tstores\tsite\n")
            for r in sorted(resolved, key=lambda r: (r["group"], r["name"])):
                f.write("%s\t%s\t%s\t%#x\t%s\t%s\t%#x\n" % (
                    r["group"], r["name"], "?" if r["flags"] is None else "%#x" % r["flags"], r["obj"],
                    "?" if r["vtable"] is None else "%#x" % r["vtable"], " ".join(r["stores"]), r["site"]))
        print("written:", args.out)
    for text in args.grep:
        t = text.lower()
        for r in sorted(resolved, key=lambda r: (r["group"], r["name"])):
            if t in (r["group"] + "/" + r["name"]).lower():
                print("  %s / %s  obj=%#x vt=%s %s" % (r["group"], r["name"], r["obj"],
                                                     "?" if r["vtable"] is None else "%#x" % r["vtable"],
                                                     " ".join(r["stores"])))


if __name__ == "__main__":
    main()
