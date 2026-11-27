#!/usr/bin/env python3
"""
tools/macho_inspect.py — инспектор ARM64 Mach-O бинарников для CyPort-Android.

Парсит заголовки, load commands, сегменты/секции, dylib-зависимости,
LC_SYMTAB, LC_DYLD_INFO_ONLY, LC_DYLD_CHAINED_FIXUPS, TLS, unwind,
Objective-C метаданные и признаки использования Metal API / шейдеров.

Генерирует отчёты в docs/ и JSON-дамп в work/inspect_report.json.
"""

from __future__ import annotations

import argparse
import json
import plistlib
import re
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Mach-O constants
MH_MAGIC_64 = 0xFEEDFACF
FAT_MAGIC = 0xCAFEBABE
FAT_CIGAM = 0xBEBAFECA
FAT_MAGIC_64 = 0xCAFEBABF
FAT_CIGAM_64 = 0xBFBAFECA
CPU_TYPE_ARM64 = 0x0100000C

MH_FILETYPES = {
    0x1: "MH_OBJECT",
    0x2: "MH_EXECUTE",
    0x6: "MH_DYLIB",
    0x7: "MH_DYLINKER",
    0x8: "MH_BUNDLE",
}

LC_REQ_DYLD = 0x80000000
LOAD_COMMANDS = {
    0x1: "LC_SEGMENT",
    0x2: "LC_SYMTAB",
    0x4: "LC_THREAD",
    0x5: "LC_UNIXTHREAD",
    0xB: "LC_DYSYMTAB",
    0xC: "LC_LOAD_DYLIB",
    0xD: "LC_ID_DYLIB",
    0xE: "LC_LOAD_DYLINKER",
    0x18 | LC_REQ_DYLD: "LC_LOAD_WEAK_DYLIB",
    0x19: "LC_SEGMENT_64",
    0x1B: "LC_UUID",
    0x1C | LC_REQ_DYLD: "LC_RPATH",
    0x1D: "LC_CODE_SIGNATURE",
    0x1E: "LC_SEGMENT_SPLIT_INFO",
    0x1F | LC_REQ_DYLD: "LC_REEXPORT_DYLIB",
    0x20: "LC_LAZY_LOAD_DYLIB",
    0x22: "LC_DYLD_INFO",
    0x22 | LC_REQ_DYLD: "LC_DYLD_INFO_ONLY",
    0x23 | LC_REQ_DYLD: "LC_LOAD_UPWARD_DYLIB",
    0x24: "LC_VERSION_MIN_MACOSX",
    0x25: "LC_VERSION_MIN_IPHONEOS",
    0x26: "LC_FUNCTION_STARTS",
    0x27: "LC_DYLD_ENVIRONMENT",
    0x28 | LC_REQ_DYLD: "LC_MAIN",
    0x29: "LC_DATA_IN_CODE",
    0x2A: "LC_SOURCE_VERSION",
    0x2B: "LC_DYLIB_CODE_SIGN_DRS",
    0x32: "LC_BUILD_VERSION",
    0x33 | LC_REQ_DYLD: "LC_DYLD_EXPORTS_TRIE",
    0x34 | LC_REQ_DYLD: "LC_DYLD_CHAINED_FIXUPS",
}

PLATFORMS = {
    1: "macOS",
    2: "iOS",
    3: "tvOS",
    4: "watchOS",
    5: "bridgeOS",
    6: "MacCatalyst",
    7: "iOSSimulator",
    8: "tvOSSimulator",
    9: "watchOSSimulator",
    10: "DriverKit",
    11: "visionOS",
}

DYLIB_COMMANDS = {
    0xC,
    0x18 | LC_REQ_DYLD,
    0x1F | LC_REQ_DYLD,
    0x20,
    0x23 | LC_REQ_DYLD,
}


def decode_version(v: int) -> str:
    return f"{(v >> 16) & 0xFFFF}.{(v >> 8) & 0xFF}.{v & 0xFF}"


def prot_str(p: int) -> str:
    return (
        ("r" if p & 1 else "-")
        + ("w" if p & 2 else "-")
        + ("x" if p & 4 else "-")
    )


def cstr(data: bytes, offset: int) -> str:
    if offset < 0 or offset >= len(data):
        return ""
    end = data.find(b"\x00", offset)
    if end == -1:
        end = len(data)
    return data[offset:end].decode("utf-8", errors="replace")


def read_uleb128(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    return result, pos


def read_sleb128(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    b = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        shift += 7
        if (b & 0x80) == 0:
            break
    if (b & 0x40) != 0:
        result -= 1 << shift
    return result, pos


@dataclass
class SectionInfo:
    sectname: str
    segname: str
    addr: int
    size: int
    offset: int
    align: int
    reloff: int
    nreloc: int
    flags: int


@dataclass
class SegmentInfo:
    segname: str
    vmaddr: int
    vmsize: int
    fileoff: int
    filesize: int
    maxprot: int
    initprot: int
    flags: int
    sections: list[SectionInfo] = field(default_factory=list)


@dataclass
class DylibInfo:
    cmd: str
    name: str
    timestamp: int
    current_version: str
    compat_version: str


@dataclass
class ImportSymbol:
    name: str
    lib_ordinal: int
    lib_name: str
    weak: bool = False
    addend: int = 0
    source: str = ""


class MachOInspector:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.raw = path.read_bytes()
        self.slice_offset = 0
        self.slice_size = len(self.raw)
        self.data = memoryview(self.raw)
        self.header: dict[str, Any] = {}
        self.segments: list[SegmentInfo] = []
        self.sections_by_name: dict[str, SectionInfo] = {}
        self.dylibs: list[DylibInfo] = []
        self.rpaths: list[str] = []
        self.load_commands: list[dict[str, Any]] = []
        self.build_versions: list[dict[str, Any]] = []
        self.uuid: str | None = None
        self.main_entry: dict[str, int] | None = None
        self.symtab_info: dict[str, int] | None = None
        self.dysymtab_info: dict[str, int] | None = None
        self.dyld_info: dict[str, int] | None = None
        self.chained_fixups_loc: tuple[int, int] | None = None
        self.exports_trie_loc: tuple[int, int] | None = None
        self.pointer_format: int | None = None
        self.image_base: int = 0x100000000
        self.imports: list[ImportSymbol] = []
        self.chained_bind_slots: dict[int, ImportSymbol] = {}
        self.undef_symbols_symtab: list[ImportSymbol] = []
        self.defined_exports_count: int = 0
        self.objc_info: dict[str, Any] = {}
        self.metal_info: dict[str, Any] = {}

    def select_slice(self) -> None:
        magic_be = struct.unpack_from(">I", self.raw, 0)[0]
        if magic_be in (FAT_MAGIC, FAT_MAGIC_64):
            nfat = struct.unpack_from(">I", self.raw, 4)[0]
            pos = 8
            for _ in range(nfat):
                if magic_be == FAT_MAGIC:
                    cputype, cpusubtype, off, size, align = struct.unpack_from(">IIIII", self.raw, pos)
                    pos += 20
                else:
                    cputype, cpusubtype, off, size, align, _ = struct.unpack_from(">IIQQII", self.raw, pos)
                    pos += 32
                if cputype == CPU_TYPE_ARM64:
                    self.slice_offset = off
                    self.slice_size = size
                    self.data = memoryview(self.raw)[off : off + size]
                    return
            raise RuntimeError("Fat binary does not contain ARM64 slice")
        magic_le = struct.unpack_from("<I", self.raw, 0)[0]
        if magic_le != MH_MAGIC_64:
            raise RuntimeError(f"Unsupported magic: {magic_le:#x}")

    def vm_to_off(self, vmaddr: int) -> int | None:
        for seg in self.segments:
            if seg.vmaddr <= vmaddr < seg.vmaddr + seg.filesize:
                return seg.fileoff + (vmaddr - seg.vmaddr)
        return None

    def off_to_vm(self, fileoff: int) -> int | None:
        for seg in self.segments:
            if seg.fileoff <= fileoff < seg.fileoff + seg.filesize:
                return seg.vmaddr + (fileoff - seg.fileoff)
        return None

    def lib_name_for_ordinal(self, ordinal: int) -> str:
        if ordinal == 0:
            return "<SELF>"
        if 1 <= ordinal <= len(self.dylibs):
            return self.dylibs[ordinal - 1].name
        specials = {
            253: "<WEAK_LOOKUP>",
            254: "<FLAT_LOOKUP>",
            255: "<MAIN_EXECUTABLE>",
            0xFFFD: "<WEAK_LOOKUP>",
            0xFFFE: "<FLAT_LOOKUP>",
            0xFFFF: "<MAIN_EXECUTABLE>",
        }
        return specials.get(ordinal, f"<ORDINAL_{ordinal}>")

    def parse(self) -> None:
        self.select_slice()
        b = self.data.tobytes()
        magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, reserved = struct.unpack_from(
            "<IIIIIIII", b, 0
        )
        if magic != MH_MAGIC_64:
            raise RuntimeError(f"Expected 64-bit Mach-O, got {magic:#x}")
        self.header = {
            "magic": hex(magic),
            "cputype": hex(cputype),
            "cpusubtype": hex(cpusubtype),
            "filetype": MH_FILETYPES.get(filetype, hex(filetype)),
            "ncmds": ncmds,
            "sizeofcmds": sizeofcmds,
            "flags": hex(flags),
            "slice_offset": self.slice_offset,
            "slice_size": self.slice_size,
        }

        pos = 32
        for idx in range(ncmds):
            cmd, cmdsize = struct.unpack_from("<II", b, pos)
            cmd_name = LOAD_COMMANDS.get(cmd, f"LC_UNKNOWN_{cmd:#x}")
            self.load_commands.append({"index": idx, "cmd": cmd_name, "cmd_id": hex(cmd), "size": cmdsize})

            if cmd == 0x19:  # LC_SEGMENT_64
                segname_raw, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, nsects, segflags = (
                    struct.unpack_from("<16sQQQQIIII", b, pos + 8)
                )
                segname = segname_raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")
                seg = SegmentInfo(segname, vmaddr, vmsize, fileoff, filesize, maxprot, initprot, segflags)
                if segname == "__TEXT":
                    self.image_base = vmaddr
                spos = pos + 72
                for _ in range(nsects):
                    (
                        sectname_raw,
                        s_segname_raw,
                        addr,
                        size,
                        offset,
                        align,
                        reloff,
                        nreloc,
                        sflags,
                        _r1,
                        _r2,
                        _r3,
                    ) = struct.unpack_from("<16s16sQQIIIIIIII", b, spos)
                    sectname = sectname_raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    s_segname = s_segname_raw.split(b"\x00", 1)[0].decode("ascii", errors="replace")
                    sec = SectionInfo(sectname, s_segname, addr, size, offset, align, reloff, nreloc, sflags)
                    seg.sections.append(sec)
                    self.sections_by_name[f"{s_segname}.{sectname}"] = sec
                    spos += 80
                self.segments.append(seg)

            elif cmd in DYLIB_COMMANDS:
                str_off, ts, cur_ver, compat_ver = struct.unpack_from("<IIII", b, pos + 8)
                name = cstr(b, pos + str_off)
                self.dylibs.append(
                    DylibInfo(
                        cmd=cmd_name,
                        name=name,
                        timestamp=ts,
                        current_version=decode_version(cur_ver),
                        compat_version=decode_version(compat_ver),
                    )
                )

            elif cmd == (0x1C | LC_REQ_DYLD):  # LC_RPATH
                str_off = struct.unpack_from("<I", b, pos + 8)[0]
                self.rpaths.append(cstr(b, pos + str_off))

            elif cmd == 0x1B:  # LC_UUID
                raw_uuid = b[pos + 8 : pos + 24]
                self.uuid = "-".join(
                    [
                        raw_uuid[0:4].hex(),
                        raw_uuid[4:6].hex(),
                        raw_uuid[6:8].hex(),
                        raw_uuid[8:10].hex(),
                        raw_uuid[10:16].hex(),
                    ]
                ).upper()

            elif cmd == (0x28 | LC_REQ_DYLD):  # LC_MAIN
                entryoff, stacksize = struct.unpack_from("<QQ", b, pos + 8)
                self.main_entry = {"entryoff": entryoff, "stacksize": stacksize}

            elif cmd == 0x32:  # LC_BUILD_VERSION
                platform, minos, sdk, ntools = struct.unpack_from("<IIII", b, pos + 8)
                self.build_versions.append(
                    {
                        "type": "LC_BUILD_VERSION",
                        "platform": PLATFORMS.get(platform, str(platform)),
                        "minos": decode_version(minos),
                        "sdk": decode_version(sdk),
                        "ntools": ntools,
                    }
                )

            elif cmd == 0x24:  # LC_VERSION_MIN_MACOSX
                version, sdk = struct.unpack_from("<II", b, pos + 8)
                self.build_versions.append(
                    {
                        "type": "LC_VERSION_MIN_MACOSX",
                        "platform": "macOS",
                        "minos": decode_version(version),
                        "sdk": decode_version(sdk),
                    }
                )

            elif cmd == 0x2:  # LC_SYMTAB
                symoff, nsyms, stroff, strsize = struct.unpack_from("<IIII", b, pos + 8)
                self.symtab_info = {
                    "symoff": symoff,
                    "nsyms": nsyms,
                    "stroff": stroff,
                    "strsize": strsize,
                }

            elif cmd == 0xB:  # LC_DYSYMTAB
                vals = struct.unpack_from("<18I", b, pos + 8)
                self.dysymtab_info = {
                    "ilocalsym": vals[0],
                    "nlocalsym": vals[1],
                    "iextdefsym": vals[2],
                    "nextdefsym": vals[3],
                    "iundefsym": vals[4],
                    "nundefsym": vals[5],
                    "indirectsymoff": vals[12],
                    "nindirectsyms": vals[13],
                }

            elif cmd in (0x22, 0x22 | LC_REQ_DYLD):  # LC_DYLD_INFO(_ONLY)
                vals = struct.unpack_from("<10I", b, pos + 8)
                self.dyld_info = {
                    "rebase_off": vals[0],
                    "rebase_size": vals[1],
                    "bind_off": vals[2],
                    "bind_size": vals[3],
                    "weak_bind_off": vals[4],
                    "weak_bind_size": vals[5],
                    "lazy_bind_off": vals[6],
                    "lazy_bind_size": vals[7],
                    "export_off": vals[8],
                    "export_size": vals[9],
                }

            elif cmd == (0x34 | LC_REQ_DYLD):  # LC_DYLD_CHAINED_FIXUPS
                dataoff, datasize = struct.unpack_from("<II", b, pos + 8)
                self.chained_fixups_loc = (dataoff, datasize)

            elif cmd == (0x33 | LC_REQ_DYLD):  # LC_DYLD_EXPORTS_TRIE
                dataoff, datasize = struct.unpack_from("<II", b, pos + 8)
                self.exports_trie_loc = (dataoff, datasize)

            pos += cmdsize

        self._parse_symtab(b)
        self._parse_chained_fixups(b)
        self._parse_dyld_info_binds(b)
        self._parse_objc(b)
        self._scan_metal_and_shaders(b)

    def _parse_symtab(self, b: bytes) -> None:
        if not self.symtab_info:
            return
        symoff = self.symtab_info["symoff"]
        nsyms = self.symtab_info["nsyms"]
        stroff = self.symtab_info["stroff"]
        strsize = self.symtab_info["strsize"]
        strtab = b[stroff : stroff + strsize]

        for i in range(nsyms):
            n_strx, n_type, n_sect, n_desc, n_value = struct.unpack_from("<IBBHQ", b, symoff + i * 16)
            # N_STAB = 0xe0, N_TYPE = 0x0e, N_EXT = 0x01, N_UNDF = 0x0
            if (n_type & 0xE0) == 0 and (n_type & 0x0E) == 0x0 and (n_type & 0x01) != 0 and n_value == 0:
                name = cstr(strtab, n_strx)
                ordinal = (n_desc >> 8) & 0xFF
                weak = bool(n_desc & 0x0040)  # N_WEAK_REF
                self.undef_symbols_symtab.append(
                    ImportSymbol(
                        name=name,
                        lib_ordinal=ordinal,
                        lib_name=self.lib_name_for_ordinal(ordinal),
                        weak=weak,
                        source="LC_SYMTAB",
                    )
                )
        if not self.chained_fixups_loc and not self.dyld_info:
            self.imports = list(self.undef_symbols_symtab)

    def _parse_chained_fixups(self, b: bytes) -> None:
        if not self.chained_fixups_loc:
            return
        base_off, datasize = self.chained_fixups_loc
        (
            fixups_version,
            starts_offset,
            imports_offset,
            symbols_offset,
            imports_count,
            imports_format,
            symbols_format,
        ) = struct.unpack_from("<7I", b, base_off)

        # Read pointer_format from starts_in_image -> first starts_in_segment
        starts_base = base_off + starts_offset
        seg_count = struct.unpack_from("<I", b, starts_base)[0]
        for s_idx in range(seg_count):
            seg_info_off = struct.unpack_from("<I", b, starts_base + 4 + s_idx * 4)[0]
            if seg_info_off != 0:
                # dyld_chained_starts_in_segment: size(I), page_size(H), pointer_format(H)
                _, _, ptr_fmt = struct.unpack_from("<IHH", b, starts_base + seg_info_off)
                self.pointer_format = ptr_fmt
                break

        sym_pool = b[base_off + symbols_offset : base_off + datasize]
        imp_pos = base_off + imports_offset
        parsed_imports: list[ImportSymbol] = []
        for idx in range(imports_count):
            if imports_format == 1:  # DYLD_CHAINED_IMPORT
                raw = struct.unpack_from("<I", b, imp_pos)[0]
                imp_pos += 4
                lib_ord = raw & 0xFF
                weak = bool((raw >> 8) & 1)
                name_off = (raw >> 9) & 0x7FFFFF
                addend = 0
            elif imports_format == 2:  # DYLD_CHAINED_IMPORT_ADDEND
                raw, addend = struct.unpack_from("<Ii", b, imp_pos)
                imp_pos += 8
                lib_ord = raw & 0xFF
                weak = bool((raw >> 8) & 1)
                name_off = (raw >> 9) & 0x7FFFFF
            elif imports_format == 3:  # DYLD_CHAINED_IMPORT_ADDEND64
                raw, addend = struct.unpack_from("<Qq", b, imp_pos)
                imp_pos += 16
                lib_ord = raw & 0xFFFF
                weak = bool((raw >> 16) & 1)
                name_off = (raw >> 32) & 0xFFFFFFFF
            else:
                raise RuntimeError(f"Unsupported chained imports_format={imports_format}")

            name = cstr(sym_pool, name_off)
            sym = ImportSymbol(
                name=name,
                lib_ordinal=lib_ord,
                lib_name=self.lib_name_for_ordinal(lib_ord),
                weak=weak,
                addend=addend,
                source="LC_DYLD_CHAINED_FIXUPS",
            )
            parsed_imports.append(sym)
            self.chained_bind_slots[idx] = sym

        self.imports = parsed_imports

    def _parse_dyld_info_binds(self, b: bytes) -> None:
        if not self.dyld_info or self.chained_fixups_loc:
            return
        seen: dict[tuple[str, int], ImportSymbol] = {}
        for region_key in ("bind", "weak_bind", "lazy_bind"):
            off = self.dyld_info[f"{region_key}_off"]
            sz = self.dyld_info[f"{region_key}_size"]
            if off == 0 or sz == 0:
                continue
            end = off + sz
            pos = off
            lib_ordinal = 0
            sym_name = ""
            weak = region_key == "weak_bind"
            addend = 0
            while pos < end:
                opcode = b[pos] & 0xF0
                imm = b[pos] & 0x0F
                pos += 1
                if opcode == 0x00:  # DONE
                    if region_key != "lazy_bind":
                        break
                elif opcode == 0x10:  # SET_DYLIB_ORDINAL_IMM
                    lib_ordinal = imm
                elif opcode == 0x20:  # SET_DYLIB_ORDINAL_ULEB
                    lib_ordinal, pos = read_uleb128(b, pos)
                elif opcode == 0x30:  # SET_DYLIB_SPECIAL_IMM
                    lib_ordinal = (imm | 0xF0) if imm else 0
                elif opcode == 0x40:  # SET_SYMBOL_TRAILING_FLAGS_IMM
                    weak = bool(imm & 0x1)
                    sym_name = cstr(b, pos)
                    pos += len(sym_name.encode("utf-8")) + 1
                elif opcode == 0x50:  # SET_TYPE_IMM
                    pass
                elif opcode == 0x60:  # SET_ADDEND_SLEB
                    addend, pos = read_sleb128(b, pos)
                elif opcode == 0x70:  # SET_SEGMENT_AND_OFFSET_ULEB
                    _, pos = read_uleb128(b, pos)
                elif opcode == 0x80:  # ADD_ADDR_ULEB
                    _, pos = read_uleb128(b, pos)
                elif opcode in (0x90, 0xA0, 0xB0, 0xC0):  # DO_BIND*
                    if opcode == 0xA0:
                        _, pos = read_uleb128(b, pos)
                    elif opcode == 0xB0:
                        _, pos = read_uleb128(b, pos)
                    elif opcode == 0xC0:
                        _, pos = read_uleb128(b, pos)
                        _, pos = read_uleb128(b, pos)
                    if sym_name:
                        seen[(sym_name, lib_ordinal)] = ImportSymbol(
                            name=sym_name,
                            lib_ordinal=lib_ordinal,
                            lib_name=self.lib_name_for_ordinal(lib_ordinal),
                            weak=weak,
                            addend=addend,
                            source=f"LC_DYLD_INFO:{region_key}",
                        )
        if seen:
            self.imports = list(seen.values())
        elif self.undef_symbols_symtab:
            self.imports = list(self.undef_symbols_symtab)

    def _decode_ptr_to_vm(self, raw_qword: int) -> tuple[bool, int]:
        """Возвращает (is_bind, vmaddr_or_ordinal)."""
        if self.pointer_format is None:
            return False, raw_qword
        # DYLD_CHAINED_PTR_64 = 2, DYLD_CHAINED_PTR_64_OFFSET = 6
        if self.pointer_format in (2, 6):
            is_bind = bool((raw_qword >> 63) & 1)
            if is_bind:
                ordinal = raw_qword & 0xFFFFFF
                return True, ordinal
            target = raw_qword & 0xFFFFFFFFF  # 36 bits
            if self.pointer_format == 6:
                return False, self.image_base + target
            return False, target
        # DYLD_CHAINED_PTR_ARM64E = 1, 7, 9, 12
        is_auth = bool((raw_qword >> 63) & 1)
        is_bind = bool((raw_qword >> 62) & 1)
        if is_bind:
            return True, raw_qword & 0xFFFF
        if is_auth:
            target_off = raw_qword & 0xFFFFFFFF
            return False, self.image_base + target_off
        target = raw_qword & 0x7FFFFFFFFFF
        high8 = (raw_qword >> 43) & 0xFF
        val = (high8 << 56) | target
        if val < self.image_base:
            return False, self.image_base + val
        return False, val

    def _read_cstring_section(self, b: bytes, key: str) -> list[str]:
        sec = self.sections_by_name.get(key)
        if not sec or sec.size == 0:
            return []
        chunk = b[sec.offset : sec.offset + sec.size]
        return [s.decode("utf-8", errors="replace") for s in chunk.split(b"\x00") if s]

    def _read_ptr_table_strings(self, b: bytes, key: str) -> tuple[list[str], list[str]]:
        """Читает таблицу 64-битных указателей (__objc_selrefs / __objc_classrefs)."""
        sec = self.sections_by_name.get(key)
        if not sec or sec.size == 0:
            return [], []
        local_strings: list[str] = []
        bound_names: list[str] = []
        count = sec.size // 8
        for i in range(count):
            qword = struct.unpack_from("<Q", b, sec.offset + i * 8)[0]
            if qword == 0:
                continue
            is_bind, val = self._decode_ptr_to_vm(qword)
            if is_bind:
                sym = self.chained_bind_slots.get(val)
                if sym:
                    bound_names.append(sym.name)
            else:
                off = self.vm_to_off(val)
                if off is not None:
                    s = cstr(b, off)
                    if s:
                        local_strings.append(s)
        return local_strings, bound_names

    def _parse_objc(self, b: bytes) -> None:
        methnames = self._read_cstring_section(b, "__TEXT.__objc_methname")
        classnames = self._read_cstring_section(b, "__TEXT.__objc_classname")
        methtypes = self._read_cstring_section(b, "__TEXT.__objc_methtype")

        selrefs_local, selrefs_bound = self._read_ptr_table_strings(b, "__DATA.__objc_selrefs")
        if not selrefs_local and not selrefs_bound:
            selrefs_local, selrefs_bound = self._read_ptr_table_strings(b, "__DATA_CONST.__objc_selrefs")

        classrefs_local, classrefs_bound = self._read_ptr_table_strings(b, "__DATA.__objc_classrefs")
        if not classrefs_local and not classrefs_bound:
            classrefs_local, classrefs_bound = self._read_ptr_table_strings(b, "__DATA_CONST.__objc_classrefs")

        superrefs_local, superrefs_bound = self._read_ptr_table_strings(b, "__DATA.__objc_superrefs")
        if not superrefs_local and not superrefs_bound:
            superrefs_local, superrefs_bound = self._read_ptr_table_strings(b, "__DATA_CONST.__objc_superrefs")

        classlist_sec = (
            self.sections_by_name.get("__DATA.__objc_classlist")
            or self.sections_by_name.get("__DATA_CONST.__objc_classlist")
        )
        catlist_sec = (
            self.sections_by_name.get("__DATA.__objc_catlist")
            or self.sections_by_name.get("__DATA_CONST.__objc_catlist")
        )
        protolist_sec = (
            self.sections_by_name.get("__DATA.__objc_protolist")
            or self.sections_by_name.get("__DATA_CONST.__objc_protolist")
        )

        ext_classes = sorted(
            {
                imp.name[len("_OBJC_CLASS_$_") :]
                for imp in self.imports
                if imp.name.startswith("_OBJC_CLASS_$_")
            }
            | set(classrefs_bound)
        )
        ext_metaclasses = sorted(
            {
                imp.name[len("_OBJC_METACLASS_$_") :]
                for imp in self.imports
                if imp.name.startswith("_OBJC_METACLASS_$_")
            }
        )

        self.objc_info = {
            "methnames_count": len(methnames),
            "classnames_count": len(classnames),
            "classnames_sample": sorted(set(classnames))[:80],
            "methtypes_count": len(methtypes),
            "selrefs": sorted(set(selrefs_local + selrefs_bound)),
            "external_classrefs": ext_classes,
            "external_metaclassrefs": ext_metaclasses,
            "internal_classlist_count": (classlist_sec.size // 8) if classlist_sec else 0,
            "catlist_count": (catlist_sec.size // 8) if catlist_sec else 0,
            "protolist_count": (protolist_sec.size // 8) if protolist_sec else 0,
            "superrefs_bound": sorted(set(superrefs_bound)),
        }

    def _scan_metal_and_shaders(self, b: bytes) -> None:
        metal_imports = [
            imp
            for imp in self.imports
            if any(k in imp.lib_name for k in ("Metal", "QuartzCore", "CoreGraphics"))
            or "MTL" in imp.name
            or "CAMetal" in imp.name
        ]
        selrefs = self.objc_info.get("selrefs", [])
        metal_selectors = [
            s
            for s in selrefs
            if any(
                kw in s
                for kw in (
                    "Metal",
                    "MTL",
                    "CommandBuffer",
                    "CommandQueue",
                    "CommandEncoder",
                    "RenderPipeline",
                    "ComputePipeline",
                    "Library",
                    "Function",
                    "Drawable",
                    "Texture",
                    "Buffer",
                    "Sampler",
                    "DepthStencil",
                    "Heap",
                    "Fence",
                    "Event",
                    "Blit",
                    "DispatchThreadgroups",
                    "newLibrary",
                    "newFunction",
                    "VertexDescriptor",
                    "RenderPass",
                )
            )
        ]

        # Scan __TEXT.__cstring and __TEXT.__const for MTLB magic and shader strings
        mtlb_hits: list[dict[str, Any]] = []
        idx = 0
        while True:
            pos = b.find(b"MTLB", idx)
            if pos == -1:
                break
            # Valid Apple metallib header starts with "MTLB", version uint16/uint16, flags, type, size
            if pos + 24 <= len(b):
                ver_maj, ver_min = struct.unpack_from("<HH", b, pos + 4)
                file_sz = struct.unpack_from("<Q", b, pos + 16)[0] if pos + 24 <= len(b) else 0
                if ver_maj in (1, 2) and 64 <= file_sz <= 128 * 1024 * 1024:
                    mtlb_hits.append(
                        {
                            "file_offset": hex(pos),
                            "vmaddr": hex(self.off_to_vm(pos) or 0),
                            "header_ver": f"{ver_maj}.{ver_min}",
                            "declared_size": file_sz,
                        }
                    )
            idx = pos + 4

        shader_strings: set[str] = set()
        cstring_sec = self.sections_by_name.get("__TEXT.__cstring")
        if cstring_sec:
            raw_cstr = b[cstring_sec.offset : cstring_sec.offset + cstring_sec.size]
            for s_bytes in raw_cstr.split(b"\x00"):
                if len(s_bytes) < 4 or len(s_bytes) > 260:
                    continue
                if any(
                    tok in s_bytes
                    for tok in (b".metallib", b".metal", b"shader", b"Shader", b"MTL", b"air64", b"SPIRV", b"DXBC", b"glsl")
                ):
                    s = s_bytes.decode("utf-8", errors="replace")
                    if s.isprintable():
                        shader_strings.add(s)

        self.metal_info = {
            "metal_imports": [
                {"name": imp.name, "lib": imp.lib_name, "weak": imp.weak} for imp in metal_imports
            ],
            "metal_selectors": sorted(set(metal_selectors)),
            "embedded_mtlb_hits": mtlb_hits[:50],
            "embedded_mtlb_total": len(mtlb_hits),
            "shader_strings_sample": sorted(shader_strings)[:120],
            "shader_strings_total": len(shader_strings),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "binary": str(self.path),
            "header": self.header,
            "uuid": self.uuid,
            "main_entry": self.main_entry,
            "build_versions": self.build_versions,
            "rpaths": self.rpaths,
            "pointer_format": self.pointer_format,
            "segments": [
                {
                    "name": s.segname,
                    "vmaddr": hex(s.vmaddr),
                    "vmsize": s.vmsize,
                    "fileoff": s.fileoff,
                    "filesize": s.filesize,
                    "initprot": prot_str(s.initprot),
                    "maxprot": prot_str(s.maxprot),
                    "sections": [
                        {
                            "name": f"{sec.segname}.{sec.sectname}",
                            "addr": hex(sec.addr),
                            "size": sec.size,
                            "offset": sec.offset,
                        }
                        for sec in s.sections
                    ],
                }
                for s in self.segments
            ],
            "dylibs": [
                {
                    "cmd": d.cmd,
                    "name": d.name,
                    "current_version": d.current_version,
                    "compat_version": d.compat_version,
                }
                for d in self.dylibs
            ],
            "imports_count": len(self.imports),
            "imports": [
                {
                    "name": imp.name,
                    "lib": imp.lib_name,
                    "ordinal": imp.lib_ordinal,
                    "weak": imp.weak,
                    "addend": imp.addend,
                }
                for imp in self.imports
            ],
            "objc": self.objc_info,
            "metal": self.metal_info,
        }


def categorize_lib_symbol(sym_name: str) -> str:
    s = sym_name.lstrip("_")
    if s.startswith("objc_") or s.startswith("OBJC_"):
        return "ObjC Runtime"
    if s.startswith("dispatch_"):
        return "libdispatch (GCD)"
    if s.startswith("pthread_") or s.startswith("sched_") or s.startswith("os_unfair_lock"):
        return "Threads & Sync"
    if s.startswith(("mach_", "vm_", "task_", "thread_", "semaphore_", "host_")):
        return "Mach Kernel API"
    if s.startswith(("mmap", "munmap", "mprotect", "madvise", "malloc", "free", "calloc", "realloc", "posix_memalign", "aligned_alloc")):
        return "Memory"
    if s.startswith(("_dyld", "dlopen", "dlsym", "dlclose", "dlerror", "dladdr")):
        return "Dynamic Linker (dyld)"
    if s.startswith(("sysctl", "uname", "getpid", "getuid", "getenv", "setenv")):
        return "Sysctl / Process Env"
    if s.startswith(("open", "close", "read", "write", "pread", "pwrite", "lseek", "stat", "fstat", "lstat", "fcntl", "ioctl", "mkdir", "unlink", "rename", "opendir", "readdir", "closedir", "fsync", "ftruncate", "realpath", "access", "getcwd")):
        return "Filesystem / POSIX IO"
    if s.startswith(("socket", "connect", "bind", "listen", "accept", "send", "recv", "getsockopt", "setsockopt", "poll", "select", "kqueue", "kevent", "getaddrinfo", "freeaddrinfo")):
        return "Network / Events"
    if s.startswith(("_Block", "Block_")):
        return "Blocks Runtime"
    if s.startswith("_Unwind") or "gxx_personality" in s or s.startswith("__cxa_"):
        return "C++ ABI / Unwind"
    if s.startswith("_ZN") or s.startswith("_ZNK") or s.startswith("_ZTV") or s.startswith("_ZTI"):
        return "C++ STL / Mangled"
    return "Other / C Runtime"


def write_reports(inspector: MachOInspector, docs_dir: Path, app_plist: dict[str, Any] | None) -> None:
    docs_dir.mkdir(parents=True, exist_ok=True)
    h = inspector.header

    # 1. dependencies.md
    dep_lines = [
        "# Зависимости и структура Mach-O Cyberpunk 2077 (macOS ARM64)\n",
        f"- **Файл**: `{inspector.path}`",
        f"- **Архитектура / Тип**: `{h['filetype']}`, `cputype={h['cputype']}`, `cpusubtype={h['cpusubtype']}`, `flags={h['flags']}`",
        f"- **UUID**: `{inspector.uuid}`",
        f"- **Размер slice**: `{h['slice_size']:,}` байт",
        f"- **Точка входа (`LC_MAIN`)**: `{inspector.main_entry}`",
        f"- **Fixups**: `{'LC_DYLD_CHAINED_FIXUPS' if inspector.chained_fixups_loc else 'LC_DYLD_INFO'}` (pointer_format={inspector.pointer_format})",
    ]
    if inspector.build_versions:
        for bv in inspector.build_versions:
            dep_lines.append(f"- **SDK / OS (`{bv['type']}`)**: platform=`{bv['platform']}`, minos=`{bv['minos']}`, sdk=`{bv['sdk']}`")
    if app_plist:
        dep_lines.append(
            f"- **Info.plist**: `CFBundleIdentifier={app_plist.get('CFBundleIdentifier')}`, "
            f"`CFBundleShortVersionString={app_plist.get('CFBundleShortVersionString')}`, "
            f"`LSMinimumSystemVersion={app_plist.get('LSMinimumSystemVersion')}`"
        )
    dep_lines.append("\n## RPATHs\n")
    for rp in inspector.rpaths or ["(нет)"]:
        dep_lines.append(f"- `{rp}`")

    dep_lines.append("\n## Динамические библиотеки (`LC_LOAD_*DYLIB`)\n")
    dep_lines.append("| # | Тип | Путь | Current | Compat |")
    dep_lines.append("| ---: | :--- | :--- | :--- | :--- |")
    for idx, d in enumerate(inspector.dylibs, 1):
        dep_lines.append(f"| {idx} | `{d.cmd}` | `{d.name}` | {d.current_version} | {d.compat_version} |")

    dep_lines.append("\n## Сегменты и ключевые секции\n")
    dep_lines.append("| Сегмент | VMAddr | VMSize | FileOff | FileSize | Prot (init/max) | Секций |")
    dep_lines.append("| :--- | :--- | ---: | ---: | ---: | :--- | ---: |")
    for seg in inspector.segments:
        dep_lines.append(
            f"| `{seg.segname}` | `{hex(seg.vmaddr)}` | {seg.vmsize:,} | {seg.fileoff:,} | {seg.filesize:,} | `{prot_str(seg.initprot)}/{prot_str(seg.maxprot)}` | {len(seg.sections)} |"
        )

    dep_lines.append("\n### Критичные секции для Loader / ObjC / Unwind / TLS\n")
    interesting = (
        "__TEXT.__text",
        "__TEXT.__stubs",
        "__TEXT.__unwind_info",
        "__TEXT.__eh_frame",
        "__DATA.__thread_vars",
        "__DATA.__thread_data",
        "__DATA.__thread_bss",
        "__DATA.__objc_selrefs",
        "__DATA_CONST.__objc_selrefs",
        "__DATA.__objc_classrefs",
        "__DATA_CONST.__objc_classrefs",
        "__DATA.__objc_classlist",
        "__DATA_CONST.__objc_classlist",
        "__DATA.__objc_protolist",
        "__DATA_CONST.__objc_protolist",
    )
    for k in interesting:
        sec = inspector.sections_by_name.get(k)
        if sec:
            dep_lines.append(f"- `{k}`: addr=`{hex(sec.addr)}`, size=`{sec.size:,}`, offset=`{sec.offset:,}`")

    (docs_dir / "dependencies.md").write_text("\n".join(dep_lines) + "\n", encoding="utf-8")

    # 2. required-symbols.md
    by_lib: dict[str, list[ImportSymbol]] = defaultdict(list)
    by_cat: dict[str, int] = defaultdict(int)
    for imp in inspector.imports:
        by_lib[imp.lib_name].append(imp)
        if "libSystem" in imp.lib_name or "libc++" in imp.lib_name or "libobjc" in imp.lib_name or imp.lib_name.startswith("<"):
            by_cat[categorize_lib_symbol(imp.name)] += 1

    sym_lines = [
        "# Требуемые внешние символы Cyberpunk 2077 (macOS ARM64)\n",
        f"Всего импортируемых символов: **{len(inspector.imports)}**\n",
        "## Сводка по библиотекам\n",
        "| Библиотека | Кол-во импортов |",
        "| :--- | ---: |",
    ]
    for lib, items in sorted(by_lib.items(), key=lambda kv: -len(kv[1])):
        sym_lines.append(f"| `{lib}` | {len(items)} |")

    sym_lines.append("\n## Разбивка системных импортов по категориям (`runtime/darwin/` и `runtime/objc/`)\n")
    for cat, cnt in sorted(by_cat.items(), key=lambda kv: -kv[1]):
        sym_lines.append(f"- **{cat}**: {cnt}")

    sym_lines.append("\n## Полный список внешних импортов по библиотекам\n")
    sym_lines.append("> Примечание: `<WEAK_LOOKUP>` (coalesced C++/RTTI символы внутри самого бинарника) вынесены в `work/inspect_report.json`, чтобы не перегружать отчёт.\n")
    for lib, items in sorted(by_lib.items(), key=lambda kv: -len(kv[1])):
        if lib == "<WEAK_LOOKUP>":
            continue
        sym_lines.append(f"### `{lib}` ({len(items)})\n")
        for imp in sorted(items, key=lambda x: x.name):
            weak_tag = " *(weak)*" if imp.weak else ""
            sym_lines.append(f"- `{imp.name}`{weak_tag}")
        sym_lines.append("")

    (docs_dir / "required-symbols.md").write_text("\n".join(sym_lines) + "\n", encoding="utf-8")

    # 3. objc-metadata.md
    objc = inspector.objc_info
    objc_lines = [
        "# Objective-C метаданные Cyberpunk 2077 (macOS ARM64)\n",
        f"- **Внутренних классов (`__objc_classlist`)**: {objc['internal_classlist_count']}",
        f"- **Категорий (`__objc_catlist`)**: {objc['catlist_count']}",
        f"- **Протоколов (`__objc_protolist`)**: {objc['protolist_count']}",
        f"- **Имён методов (`__objc_methname`)**: {objc['methnames_count']}",
        f"- **Ссылок на селекторы (`__objc_selrefs`)**: {len(objc['selrefs'])}",
        f"- **Внешних классов (`__objc_classrefs` / `superrefs`)**: {len(objc['external_classrefs'])} / {len(objc['superrefs_bound'])}",
        "\n## Внешние Objective-C классы (`__objc_classrefs`)\n",
    ]
    for c in objc["external_classrefs"]:
        objc_lines.append(f"- `{c}`")
    if objc["superrefs_bound"]:
        objc_lines.append("\n## Внешние superclasses (`__objc_superrefs`)\n")
        for c in objc["superrefs_bound"]:
            objc_lines.append(f"- `{c}`")
    objc_lines.append(f"\n## Ссылки на селекторы (`__objc_selrefs`, {len(objc['selrefs'])})\n")
    for s in objc["selrefs"]:
        objc_lines.append(f"- `{s}`")
    (docs_dir / "objc-metadata.md").write_text("\n".join(objc_lines) + "\n", encoding="utf-8")

    # 4. metal-api-usage.md
    m = inspector.metal_info
    mtl_lines = [
        "# Использование Metal API и шейдеров в Cyberpunk 2077 (macOS ARM64)\n",
        f"- **C/ObjC импортов из Metal/QuartzCore/CoreGraphics**: {len(m['metal_imports'])}",
        f"- **Metal-подобных ObjC селекторов**: {len(m['metal_selectors'])}",
        f"- **Встроенных заголовков `MTLB` (metallib) в бинарнике**: {m['embedded_mtlb_total']}",
        f"- **Шейдерных строковых литералов в `__cstring`**: {m['shader_strings_total']}",
        "\n## Импорты из графических фреймворков\n",
    ]
    for item in m["metal_imports"]:
        mtl_lines.append(f"- `{item['name']}` (`{item['lib']}`{' weak' if item['weak'] else ''})")

    mtl_lines.append("\n## Metal / CAMetalLayer ObjC-селекторы\n")
    for sel in m["metal_selectors"]:
        mtl_lines.append(f"- `{sel}`")

    mtl_lines.append("\n## Найденные встроенные `MTLB` (metallib) сигнатуры\n")
    if m["embedded_mtlb_hits"]:
        for hit in m["embedded_mtlb_hits"]:
            mtl_lines.append(
                f"- offset=`{hit['file_offset']}`, vmaddr=`{hit['vmaddr']}`, ver=`{hit['header_ver']}`, size=`{hit['declared_size']}`"
            )
    else:
        mtl_lines.append("- *(не обнаружено в исполняемом файле; проверить игровые архивы / компиляцию в runtime)*")

    mtl_lines.append("\n## Примеры строк, связанных с шейдерами (`__TEXT.__cstring`)\n")
    for s in m["shader_strings_sample"]:
        mtl_lines.append(f"- `{s}`")

    (docs_dir / "metal-api-usage.md").write_text("\n".join(mtl_lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect ARM64 Mach-O binary for CyPort-Android")
    parser.add_argument(
        "binary",
        nargs="?",
        type=Path,
        default=Path("work/cp2077_bin/payload/Cyberpunk2077.app/Contents/MacOS/Cyberpunk2077"),
        help="Path to Mach-O binary",
    )
    parser.add_argument("--docs", type=Path, default=Path("docs"), help="Output docs directory")
    parser.add_argument(
        "--json-out",
        type=Path,
        default=Path("work/inspect_report.json"),
        help="Output JSON report path",
    )
    args = parser.parse_args()

    if not args.binary.exists():
        print(f"ERROR: binary not found: {args.binary}", file=sys.stderr)
        return 1

    app_plist = None
    plist_path = args.binary.parent.parent / "Info.plist"
    if plist_path.exists():
        with plist_path.open("rb") as pf:
            app_plist = plistlib.load(pf)

    inspector = MachOInspector(args.binary)
    inspector.parse()
    write_reports(inspector, args.docs, app_plist)

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(inspector.to_dict(), indent=2), encoding="utf-8")

    print(f"Inspected: {args.binary}")
    print(f"  Dylibs:  {len(inspector.dylibs)}")
    print(f"  Imports: {len(inspector.imports)}")
    print(f"  ObjC external classrefs: {len(inspector.objc_info['external_classrefs'])}")
    print(f"  ObjC selrefs:            {len(inspector.objc_info['selrefs'])}")
    print(f"  Metal selectors:         {len(inspector.metal_info['metal_selectors'])}")
    print(f"  Embedded MTLB hits:      {inspector.metal_info['embedded_mtlb_total']}")
    print(f"Reports written to {args.docs}/ and {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
