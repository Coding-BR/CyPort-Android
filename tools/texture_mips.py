#!/usr/bin/env python3
"""Measures (and later rewrites) the 4K textures in the game's .archive files.

Goal: smaller install by dropping the top mip level of 4096-pixel textures (4096 -> 2048). Phones render at
1080p at most, so the 4096 level is never sampled at full detail there.

    python tools/texture_mips.py measure <game folder> [--csv out.csv]

Reads only; never writes into the game folder. Needs a Kraken decoder: on the PC we use ooz (GPL-3,
work/third_party/ooz) built as work/ooz_build/ooz.dll with zig (see notes in docs/texture_mip_strip.md).

Archive layout (RDAR v12, as found in the Mac 2.5.0 files):
  header  : 'RDAR', version, index offset/size, debug offset/size, file size
  index   : file entries (56 bytes), segments (16 bytes: offset, zsize, size), dependencies
  segment : 'KARK' + u32 raw size + Kraken data, or raw bytes when zsize == size
A texture (.xbm) is a CR2W file: segment 0 = header + exports (CBitmapTexture, rendRenderTextureBlobPC),
segment 1 = the texture data buffer holding every mip of every slice.
"""

from __future__ import annotations

import argparse
import ctypes
import os
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OOZ_DLL = REPO / "work" / "ooz_build" / "ooz.dll"
SAFE_SPACE = 64  # the Kraken decoder may write up to 64 bytes past the output end

_ooz = None


def kraken_decompress(src: bytes, raw_size: int) -> bytes:
    global _ooz
    if _ooz is None:
        _ooz = ctypes.CDLL(str(OOZ_DLL))
        _ooz.ooz_decompress.restype = ctypes.c_int
        _ooz.ooz_decompress.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    out = ctypes.create_string_buffer(raw_size + SAFE_SPACE)
    n = _ooz.ooz_decompress(src, len(src), out, raw_size)
    if n != raw_size:
        raise ValueError(f"Kraken decode failed ({n} of {raw_size})")
    return out.raw[:raw_size]


# ---------------------------------------------------------------- archive

@dataclass
class Entry:
    name_hash: int
    timestamp: int
    inline_buffers: int
    seg_start: int
    seg_end: int
    dep_start: int
    dep_end: int
    sha1: bytes


@dataclass
class Archive:
    path: Path
    version: int
    index_pos: int
    index_size: int
    entries: list
    segments: list  # (offset, zsize, size)
    deps: list


def read_archive(path: Path) -> Archive:
    with open(path, "rb") as f:
        magic, ver, ipos, isz, _dpos, _dsz, _fsz = struct.unpack("<4sIQIQIQ", f.read(0x28))
        if magic != b"RDAR":
            raise ValueError(f"{path}: not an RDAR archive")
        f.seek(ipos)
        idx = f.read(isz)
    _fto, _fts, _crc, nfe, nseg, ndep = struct.unpack_from("<IIQIII", idx, 0)
    pos = 28
    entries = [Entry(*struct.unpack_from("<QqIIIII20s", idx, pos + i * 56)) for i in range(nfe)]
    pos += nfe * 56
    segments = [struct.unpack_from("<QII", idx, pos + i * 16) for i in range(nseg)]
    pos += nseg * 16
    deps = [struct.unpack_from("<Q", idx, pos + i * 8)[0] for i in range(ndep)]
    return Archive(path, ver, ipos, isz, entries, segments, deps)


def read_segment(f, seg) -> bytes:
    off, zsize, size = seg
    f.seek(off)
    b = f.read(zsize)
    if zsize == size:
        return b
    if b[:4] != b"KARK":
        raise ValueError(f"segment at {off:#x}: no KARK header")
    n = struct.unpack_from("<I", b, 4)[0]
    if n != size:
        raise ValueError(f"segment at {off:#x}: KARK size {n} != index size {size}")
    return kraken_decompress(b[8:], n)


# ---------------------------------------------------------------- CR2W

SIMPLE = {"Uint8": "<B", "Uint16": "<H", "Uint32": "<I", "Uint64": "<Q", "Int8": "<b", "Int16": "<h",
          "Int32": "<i", "Int64": "<q", "Float": "<f", "Bool": "<B"}


@dataclass
class Field:
    path: str
    type: str
    pos: int      # offset of the value in the CR2W data
    value: object


class Cr2w:
    def __init__(self, d: bytes):
        if d[:4] != b"CR2W":
            raise ValueError("not CR2W")
        self.d = d
        (_m, self.version, self.flags, _ts, _build, self.objects_end, self.buffers_end, _crc,
         _nch) = struct.unpack_from("<4sIIQIIIII", d, 0)
        self.tables = [struct.unpack_from("<III", d, 40 + 12 * i) for i in range(10)]
        so, ssz, _ = self.tables[0]
        strings = d[so:so + ssz]
        no, nn, _ = self.tables[1]
        self.names = []
        for i in range(nn):
            off, _h = struct.unpack_from("<II", d, no + 8 * i)
            self.names.append(strings[off:strings.index(b"\0", off)].decode("utf-8", "replace"))
        eo, en, _ = self.tables[4]
        self.exports = [struct.unpack_from("<HHIIIII", d, eo + 24 * i) for i in range(en)]
        bo, bn, _ = self.tables[5]
        self.buffers = [struct.unpack_from("<IIIIII", d, bo + 24 * i) for i in range(bn)]

    def export_class(self, i: int) -> str:
        return self.names[self.exports[i][0]]

    def fields(self, i: int) -> list:
        _cls, _fl, _par, dsz, doff, _t, _c = self.exports[i]
        out = []
        self._struct(doff, doff + dsz, out, "")
        return out

    def _struct(self, pos, end, out, prefix):
        d, names = self.d, self.names
        if d[pos] != 0:
            raise ValueError(f"struct at {pos} does not start with 0")
        pos += 1
        while pos + 2 <= end:
            ni = struct.unpack_from("<H", d, pos)[0]
            if ni == 0 or pos + 8 > end:
                return pos + 2
            ti = struct.unpack_from("<H", d, pos + 2)[0]
            size = struct.unpack_from("<I", d, pos + 4)[0]
            vpos, vend = pos + 8, pos + 4 + size
            name, typ = names[ni], names[ti]
            path = prefix + name
            if typ in SIMPLE:
                out.append(Field(path, typ, vpos, struct.unpack_from(SIMPLE[typ], d, vpos)[0]))
            elif typ.startswith("array:"):
                cnt = struct.unpack_from("<I", d, vpos)[0]
                out.append(Field(path + "#count", "Uint32", vpos, cnt))
                p = vpos + 4
                for k in range(cnt):
                    p = self._struct(p, vend, out, f"{path}[{k}].")
            elif vend - vpos == 2:   # enum / CName stored as a name index
                v = struct.unpack_from("<H", d, vpos)[0]
                out.append(Field(path, typ, vpos, names[v] if v < len(names) else v))
            elif d[vpos] == 0 and not typ.startswith(("handle:", "serialization")):
                self._struct(vpos, vend, out, path + ".")
            else:
                out.append(Field(path, typ, vpos, d[vpos:vend]))
            pos = vend
        return pos


@dataclass
class TextureInfo:
    width: int
    height: int
    depth: int
    slices: int
    mips: int
    data_size: int
    slice_size: int
    compression: str
    group: str
    mip_offsets: list = field(default_factory=list)
    mip_sizes: list = field(default_factory=list)
    fields: dict = field(default_factory=dict)


def texture_info(c: Cr2w) -> TextureInfo | None:
    if not c.exports or c.export_class(0) != "CBitmapTexture":
        return None
    blob = None
    for i in range(len(c.exports)):
        if c.export_class(i) == "rendRenderTextureBlobPC":
            blob = i
    if blob is None:
        return None
    bt = {f.path: f for f in c.fields(0)}
    bf = c.fields(blob)
    fd = {f.path: f for f in bf}

    def v(name, default=0):
        f = fd.get(name)
        return f.value if f else default

    mips = v("header.textureInfo.mipCount", 1)
    t = TextureInfo(
        width=v("header.sizeInfo.width"), height=v("header.sizeInfo.height"), depth=v("header.sizeInfo.depth", 1),
        slices=v("header.textureInfo.sliceCount", 1), mips=mips,
        data_size=v("header.textureInfo.textureDataSize"), slice_size=v("header.textureInfo.sliceSize"),
        compression=str(bt["setup.compression"].value) if "setup.compression" in bt else "?",
        group=str(bt["setup.group"].value) if "setup.group" in bt else "?",
        fields=fd)
    for k in range(v("header.mipMapInfo#count")):
        t.mip_offsets.append(v(f"header.mipMapInfo[{k}].placement.offset"))
        t.mip_sizes.append(v(f"header.mipMapInfo[{k}].placement.size"))
    return t


# ---------------------------------------------------------------- measure

def iter_archives(root: Path):
    return sorted(p for p in root.rglob("*") if p.suffix.lower() == ".archive" and p.is_file())


def measure(root: Path, csv_path: Path | None, min_dim: int):
    rows = []
    grand = defaultdict(int)
    fmt_stats = defaultdict(lambda: [0, 0, 0])
    dims = defaultdict(int)
    dims_bytes = defaultdict(int)
    detail = open(csv_path, "w", encoding="utf-8") if csv_path else None
    if detail:
        detail.write("archive,hash,width,height,slices,mips,compression,group,raw,zsize,top_raw,est_save_kraken,save_raw_store\n")
    for ap in iter_archives(root):
        a = read_archive(ap)
        st = defaultdict(int)
        with open(ap, "rb") as f:
            for e in a.entries:
                segs = a.segments[e.seg_start:e.seg_end]
                if len(segs) < 2 or segs[1][2] < min_dim // 4 * 8:
                    continue  # buffer too small for even one 4-texel-high row of blocks of a min_dim level
                try:
                    d = read_segment(f, segs[0])
                    if b"rendRenderTextureBlobPC" not in d:
                        continue
                    c = Cr2w(d)
                    t = texture_info(c)
                except Exception as ex:  # report, keep going
                    st["errors"] += 1
                    if st["errors"] <= 3:
                        print(f"  {ap.name} {e.name_hash:#018x}: {ex}", file=sys.stderr)
                    continue
                if t is None:
                    continue
                st["textures_scanned"] += 1
                dims[max(t.width, t.height)] += 1
                dims_bytes[max(t.width, t.height)] += segs[1][1]
                if max(t.width, t.height) < min_dim:
                    continue
                if not t.mip_sizes or t.mips < 2:
                    st["no_lower_mip"] += 1
                    continue
                if len(segs) != 2 or c.buffers[0][3] != segs[1][1]:
                    st["odd_layout"] += 1
                    continue
                zsize, raw = segs[1][1], segs[1][2]
                top = t.mip_sizes[0] * max(1, t.slices)
                est = zsize * top / raw
                raw_store = zsize - (raw - top)
                st["n"] += 1
                st["zsize"] += zsize
                st["raw"] += raw
                st["top"] += top
                st["est"] += est
                st["raw_store"] += raw_store
                fs = fmt_stats[t.compression]
                fs[0] += 1; fs[1] += zsize; fs[2] += est
                if detail:
                    detail.write(f"{ap.relative_to(root)},{e.name_hash:#018x},{t.width},{t.height},{t.slices},{t.mips},"
                                 f"{t.compression},{t.group},{raw},{zsize},{top},{est:.0f},{raw_store}\n")
        size = ap.stat().st_size
        rows.append((str(ap.relative_to(root)), size, st))
        for k, val in st.items():
            grand[k] += val
        grand["size"] += size
        if st["n"] or st["errors"]:
            print(f"{ap.relative_to(root)}: {st['n']} textures >= {min_dim}, est. -{st['est']/2**20:.0f} MiB "
                  f"(errors {st['errors']})", flush=True)
    if detail:
        detail.close()
    MiB, GiB = 2 ** 20, 2 ** 30
    print()
    print(f"{'archive':48} {'size MiB':>9} {'4K tex':>7} {'4K MiB':>8} {'save (Kraken)':>14} {'save (raw store)':>17}")
    for name, size, st in rows:
        if not st["n"]:
            continue
        print(f"{name:48} {size/MiB:9.0f} {st['n']:7d} {st['zsize']/MiB:8.0f} {st['est']/MiB:14.0f} {st['raw_store']/MiB:17.0f}")
    print(f"{'TOTAL':48} {grand['size']/MiB:9.0f} {grand['n']:7d} {grand['zsize']/MiB:8.0f} {grand['est']/MiB:14.0f} "
          f"{grand['raw_store']/MiB:17.0f}")
    print(f"\nall archives {grand['size']/GiB:.2f} GiB; 4K textures {grand['zsize']/GiB:.2f} GiB packed "
          f"({grand['raw']/GiB:.2f} GiB unpacked, top levels {grand['top']/GiB:.2f} GiB unpacked)")
    print(f"saved if repacked with Kraken (estimate): {grand['est']/GiB:.2f} GiB "
          f"({100*grand['est']/grand['size']:.1f} %)")
    print(f"saved if the trimmed data is stored unpacked: {grand['raw_store']/GiB:.2f} GiB")
    print(f"textures scanned {grand['textures_scanned']}, without lower mips {grand['no_lower_mip']}, "
          f"other layout {grand['odd_layout']}, read errors {grand['errors']}")
    print("\nscanned textures (buffer >= 1/4 of a level of min-dim) by largest side:")
    for k in sorted(dims):
        print(f"  {k:6d}: {dims[k]:6d} textures, {dims_bytes[k]/MiB:8.0f} MiB packed")
    print("\nby compression:")
    for k, (n, z, est) in sorted(fmt_stats.items(), key=lambda x: -x[1][1]):
        print(f"  {k:24} {n:6d} textures {z/MiB:8.0f} MiB packed, est. -{est/MiB:.0f} MiB")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure", help="report what dropping the top level of big textures saves")
    m.add_argument("game", type=Path, help="game folder (the one holding archive/)")
    m.add_argument("--csv", type=Path, help="per-texture CSV")
    m.add_argument("--min-dim", type=int, default=4096, help="largest side that counts as 4K (default 4096)")
    args = ap.parse_args()
    if args.cmd == "measure":
        measure(args.game, args.csv, args.min_dim)


if __name__ == "__main__":
    main()
