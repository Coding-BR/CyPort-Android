#!/usr/bin/env python3
"""
Безопасное потоковое извлечение исполняемого бинарника, библиотек и метаданных
Cyberpunk 2077 (macOS ARM64) из .pkg в локальную рабочую папку work/.

Папка game/ открывается строго на чтение.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path


def parse_xar_scripts_offset(pkg_path: Path) -> tuple[int, int]:
    """Возвращает (абсолютное смещение Scripts, размер Scripts) в .pkg."""
    with pkg_path.open("rb") as f:
        hdr = f.read(28)
        magic, hdr_size, version, toc_len_comp, toc_len_uncomp, csum_alg = struct.unpack(
            ">IHHQQI", hdr
        )
        if magic != 0x78617221:  # 'xar!'
            raise RuntimeError(f"Unexpected magic: {magic:#x}")
        f.seek(hdr_size)
        toc_xml = zlib.decompress(f.read(toc_len_comp))
        heap_start = hdr_size + toc_len_comp

    root = ET.fromstring(toc_xml)
    for elem in root.iter("file"):
        if elem.findtext("name") == "Scripts":
            data = elem.find("data")
            if data is not None:
                offset = int(data.findtext("offset"))
                length = int(data.findtext("length"))
                return heap_start + offset, length
    raise RuntimeError("Scripts entry not found in XAR TOC")


def should_extract(rel_path: str, filesize: int) -> bool:
    """Извлекаем только исполняемый код, dylib, Info.plist, шейдеры и .app метаданные."""
    norm = rel_path.lstrip("./")
    if norm.startswith("payload/Cyberpunk2077.app/"):
        # Извлекаем всё из .app, кроме потенциально гигантских ассетов (> 512 МБ)
        return filesize <= 512 * 1024 * 1024
    if norm in ("postinstall", "payload/Contents/Resources/goggame-1423049311.info"):
        return True
    if norm.endswith((".dylib", ".metallib", ".metal", "Info.plist")) and filesize <= 256 * 1024 * 1024:
        return True
    return False


def extract_from_pkg(pkg_path: Path, out_dir: Path, stop_after_app: bool = True) -> None:
    scripts_off, scripts_len = parse_xar_scripts_offset(pkg_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    buf = bytearray()
    read_total = 0
    chunk_size = 8 * 1024 * 1024
    seen_app = False
    extracted_files: list[tuple[str, int, str]] = []

    with pkg_path.open("rb") as f:
        f.seek(scripts_off)

        def fill(min_bytes: int) -> bool:
            nonlocal read_total
            while len(buf) < min_bytes and read_total < scripts_len:
                to_read = min(chunk_size, scripts_len - read_total)
                raw = f.read(to_read)
                if not raw:
                    return False
                read_total += len(raw)
                buf.extend(decomp.decompress(raw))
            return len(buf) >= min_bytes

        while fill(76):
            if buf[:6] != b"070707":
                raise RuntimeError(f"Unsupported cpio magic: {bytes(buf[:6])!r}")
            hdr = bytes(buf[:76]).decode("ascii")
            mode = int(hdr[18:24], 8)
            namesize = int(hdr[59:65], 8)
            filesize = int(hdr[65:76], 8)
            if not fill(76 + namesize):
                break
            name = bytes(buf[76 : 76 + namesize - 1]).decode("utf-8", errors="replace")
            del buf[: 76 + namesize]

            if name == "TRAILER!!!":
                break

            norm = name.lstrip("./")
            if norm.startswith("payload/Cyberpunk2077.app/"):
                seen_app = True
            elif stop_after_app and seen_app and not norm.startswith("payload/Cyberpunk2077.app"):
                print(f"[stop] Left Cyberpunk2077.app at entry: {norm} (size={filesize})")
                break

            is_dir = (mode & 0o170000) == 0o040000
            is_symlink = (mode & 0o170000) == 0o120000

            if is_dir:
                continue

            if should_extract(name, filesize) and not is_symlink:
                target = out_dir / norm
                target.parent.mkdir(parents=True, exist_ok=True)
                hasher = hashlib.sha256()
                remaining = filesize
                with target.open("wb") as out_f:
                    while remaining > 0:
                        if not buf:
                            if not fill(1):
                                raise RuntimeError(f"Unexpected EOF reading {name}")
                        take = min(remaining, len(buf))
                        chunk = bytes(buf[:take])
                        out_f.write(chunk)
                        hasher.update(chunk)
                        del buf[:take]
                        remaining -= take
                digest = hasher.hexdigest()
                extracted_files.append((norm, filesize, digest))
                print(f"[extracted] {norm} ({filesize} bytes, sha256={digest[:16]}...)")
            else:
                if is_symlink:
                    fill(filesize)
                    sym_target = bytes(buf[:filesize]).decode("utf-8", errors="replace")
                    print(f"[symlink-skipped] {norm} -> {sym_target}")
                    del buf[:filesize]
                else:
                    print(f"[skipped] {norm} ({filesize} bytes)")
                    remaining = filesize
                    while remaining > 0:
                        if not buf:
                            if not fill(1):
                                break
                        drop = min(remaining, len(buf))
                        del buf[:drop]
                        remaining -= drop

    manifest = out_dir / "EXTRACTION_MANIFEST.txt"
    with manifest.open("w", encoding="utf-8") as mf:
        mf.write(f"Source: {pkg_path}\n")
        for norm, sz, sha in extracted_files:
            mf.write(f"{sha}  {sz:12d}  {norm}\n")
    print(f"\nDone. Extracted {len(extracted_files)} files. Manifest: {manifest}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Extract CP2077 macOS Mach-O binary & metadata from .pkg")
    parser.add_argument(
        "--pkg",
        type=Path,
        default=Path("game/cyberpunk_2077_english_2_5_macOS_v2.pkg"),
        help="Path to macOS .pkg installer (read-only)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("work/cp2077_bin"),
        help="Output directory inside work/",
    )
    parser.add_argument(
        "--scan-all",
        action="store_true",
        help="Do not stop after leaving Cyberpunk2077.app",
    )
    args = parser.parse_args()
    if not args.pkg.exists():
        print(f"ERROR: pkg not found: {args.pkg}", file=sys.stderr)
        return 1
    extract_from_pkg(args.pkg, args.out, stop_after_app=not args.scan_all)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
