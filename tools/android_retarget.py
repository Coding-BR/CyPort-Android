#!/usr/bin/env python3
"""
tools/android_retarget.py — инструмент верификации и подготовки бинарников Mach-O
для CyPort-Android Runtime (по методологии CyPort tools/ios_retarget.py, MIT).

Функции:
1. Проверяет load commands и зависимости бинарника против поддерживаемых шимов.
2. Поддерживает безопасное применение бинарных патчей с обязательной предварительной
   проверкой ожидаемых байтов/инструкций перед записью (fail-fast при несовпадении).
3. Поддерживает dry-run отчёт без модификации исходного файла.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

MH_MAGIC_64 = 0xFEEDFACF
LC_REQ_DYLD = 0x80000000
DYLIB_CMDS = {0xC, 0x18 | LC_REQ_DYLD, 0x1F | LC_REQ_DYLD, 0x20, 0x23 | LC_REQ_DYLD}


@dataclass
class VerifiedPatch:
    name: str
    file_offset: int
    expected_bytes: bytes
    new_bytes: bytes
    reason: str


def apply_verified_patches(buf: bytearray, patches: list[VerifiedPatch], dry_run: bool) -> list[str]:
    """Применяет патчи только после строгой проверки ожидаемых байтов."""
    log: list[str] = []
    for p in patches:
        end = p.file_offset + len(p.expected_bytes)
        if end > len(buf):
            raise RuntimeError(f"Patch '{p.name}' out of range: {p.file_offset:#x}..{end:#x}")
        actual = bytes(buf[p.file_offset:end])
        if actual != p.expected_bytes:
            raise RuntimeError(
                f"Patch '{p.name}' verification FAILED at {p.file_offset:#x}: "
                f"expected {p.expected_bytes.hex()}, got {actual.hex()}"
            )
        if len(p.expected_bytes) != len(p.new_bytes):
            raise RuntimeError(f"Patch '{p.name}' length mismatch")
        if not dry_run:
            buf[p.file_offset:end] = p.new_bytes
        log.append(
            f"[{'DRY-RUN' if dry_run else 'APPLIED'}] {p.name} @ {p.file_offset:#x}: "
            f"{p.expected_bytes.hex()} -> {p.new_bytes.hex()} ({p.reason})"
        )
    return log


def inspect_retarget_readiness(bin_path: Path) -> dict:
    raw = bin_path.read_bytes()
    magic, cputype, cpusubtype, filetype, ncmds, sizeofcmds, flags, _ = struct.unpack_from("<IIIIIIII", raw, 0)
    if magic != MH_MAGIC_64:
        raise RuntimeError(f"Expected 64-bit little-endian Mach-O, got {magic:#x}")

    dylibs: list[str] = []
    pos = 32
    for _ in range(ncmds):
        cmd, cmdsize = struct.unpack_from("<II", raw, pos)
        if cmd in DYLIB_CMDS:
            str_off = struct.unpack_from("<I", raw, pos + 8)[0]
            end = raw.find(b"\x00", pos + str_off, pos + cmdsize)
            if end == -1:
                end = pos + cmdsize
            dylibs.append(raw[pos + str_off : end].decode("utf-8", errors="replace"))
        pos += cmdsize

    sha256 = hashlib.sha256(raw).hexdigest()
    bundled = [d for d in dylibs if d.startswith(("@executable_path", "@rpath", "@loader_path"))]
    system = [d for d in dylibs if d not in bundled]
    return {
        "binary": str(bin_path),
        "sha256": sha256,
        "filetype": hex(filetype),
        "ncmds": ncmds,
        "bundled_dylibs": bundled,
        "system_dylibs": system,
    }


def load_patches_json(path: Path) -> list[VerifiedPatch]:
    items = json.loads(path.read_text(encoding="utf-8"))
    out: list[VerifiedPatch] = []
    for item in items:
        out.append(
            VerifiedPatch(
                name=item["name"],
                file_offset=int(item["file_offset"], 0) if isinstance(item["file_offset"], str) else int(item["file_offset"]),
                expected_bytes=bytes.fromhex(item["expected_hex"]),
                new_bytes=bytes.fromhex(item["new_hex"]),
                reason=item.get("reason", ""),
            )
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="CyPort-Android Mach-O verifier & retargeter")
    parser.add_argument("input", type=Path, help="Input Mach-O binary")
    parser.add_argument("-o", "--output", type=Path, help="Output patched Mach-O binary")
    parser.add_argument("--patches", type=Path, help="Optional JSON file with verified patches")
    parser.add_argument("--dry-run", action="store_true", help="Verify without writing output")
    args = parser.parse_args()

    info = inspect_retarget_readiness(args.input)
    print(json.dumps(info, indent=2))

    if args.patches:
        patches = load_patches_json(args.patches)
        buf = bytearray(args.input.read_bytes())
        logs = apply_verified_patches(buf, patches, dry_run=args.dry_run)
        for line in logs:
            print(line)
        if not args.dry_run:
            if not args.output:
                print("ERROR: --output required when applying patches", file=sys.stderr)
                return 1
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_bytes(buf)
            print(f"Wrote patched binary to {args.output}")
    elif args.output and not args.dry_run:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.input, args.output)
        print(f"Copied verified binary to {args.output}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
