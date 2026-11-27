#!/usr/bin/env python3
"""Function addresses of a Mach-O from its export trie (LC_DYLD_EXPORTS_TRIE), by the tail of the mangled name.

    py -3 tools/macho_exports.py <binary> [regex] [--out file.tsv]

The game's main binary is stripped of local symbols, but its export trie names about 170 000 functions
(for example ...OnFSR3FrameGenToggleValidationEv). A trie stores a name as a chain of edge labels, so what is
printed is the last label of each name (the tail after the prefix it shares with its neighbours), which is
enough to recognise a function: `104395800  5ResetE13UpscalingType19FrameGenerationTypejj...`.

Why labels and not a walk from the root: walking the child lists from offset 0 (what `llvm-objdump --macho
--exports-trie` does too) reaches only 73 388 of the names in Cyberpunk 2077 2.x for macOS; the rest of the trie
is well formed (every label read here is followed by a child node with a 5-byte terminal: flags 0, address) but
is not reached that way. The cause was not looked for. So every printable, zero-terminated run in the trie is
taken as a label candidate and kept when the node it points to is a plain terminal with an address inside the
image.
"""
from __future__ import annotations

import re
import struct
import sys


def main() -> int:
    args = sys.argv[1:]
    out_path = None
    if "--out" in args:
        i = args.index("--out")
        out_path = args[i + 1]
        del args[i:i + 2]
    if not args:
        print(__doc__)
        return 2
    data = open(args[0], "rb").read()
    want = re.compile((args[1] if len(args) > 1 else ".").encode())
    ncmds = struct.unpack_from("<I", data, 16)[0]
    off = 32
    trie_off = trie_size = 0
    base = text_size = 0
    for _ in range(ncmds):
        cmd, size = struct.unpack_from("<II", data, off)
        if cmd == 0x80000033:  # LC_DYLD_EXPORTS_TRIE
            trie_off, trie_size = struct.unpack_from("<II", data, off + 8)
        elif cmd == 0x19 and data[off + 8:off + 15] == b"__TEXT\0":
            base, text_size = struct.unpack_from("<QQ", data, off + 24)
        off += size
    if not trie_size:
        print("no LC_DYLD_EXPORTS_TRIE in this file")
        return 1
    trie = data[trie_off:trie_off + trie_size]

    def uleb(p: int) -> tuple[int, int]:
        v = shift = 0
        while True:
            b = trie[p]
            p += 1
            v |= (b & 0x7F) << shift
            if not b & 0x80:
                return v, p
            shift += 7

    rows = set()
    for m in re.finditer(rb"[!-~]{2,400}\x00", trie):
        label = m.group(0)[:-1]
        if not want.search(label):
            continue
        try:
            child, _ = uleb(m.end())
            if child >= len(trie):
                continue
            term, q = uleb(child)
            if not term or term > 12:
                continue
            flags, q = uleb(q)
            addr, q = uleb(q)
        except IndexError:
            continue
        if flags == 0 and 0 < addr < text_size:
            rows.add((base + addr, label.decode("ascii", "replace")))
    lines = [f"{addr:x}\t{label}" for addr, label in sorted(rows, key=lambda r: (r[1].lstrip("0123456789").lower(), r[0]))]
    if out_path:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"{len(lines)} labels with a function address -> {out_path}")
    else:
        print("\n".join(lines))
        print(f"{len(lines)} labels with a function address", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
