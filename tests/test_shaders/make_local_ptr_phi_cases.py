#!/usr/bin/env python3
"""Builds AIR test cases for phi/select of pointers into different local arrays (fs:6da953332021 crash).

Takes a real game vertex shader (vs:6b4f3350ece4, which indexes two `[4 x float]` allocas with a dynamic
index and selects between the loaded values) and rewrites the select into the pointer form the crashing
fragment shader uses:
  select : %p = select i1 %c, ptr %gepA, ptr %gepB ; load %p
  phi    : br %c -> two blocks -> %p = phi ptr [%gepA], [%gepB] ; store 0.5 to %p ; load %p
Writes <out_dir>/<name>_vs_<hash>.air.bc (bitcode wrapper like the runtime's dumps) for air_corpus.

Usage: python tests/test_shaders/make_local_ptr_phi_cases.py <vs_6b4f.ll> <out_dir> [<fs_d4f4.ll>]
  (.ll from llvm-dis of the runtime's .air.bc dumps; the optional fs adds the simple-CFG phi case)
"""
import struct
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import toolchain  # noqa: E402


def find_llvm_as():
    c = toolchain.find().ndk_tool("llvm-as")
    if not c.exists():
        sys.exit(f"llvm-as not found ({c})")
    return c


SELECT_OLD = "  %941 = select i1 %922, float %933, float %940\n"
SELECT_NEW = ("  %lp.sel = select i1 %922, ptr %932, ptr %939\n"
              "  %941 = load float, ptr %lp.sel, align 4\n")
PHI_NEW = ("  br i1 %922, label %lp.a, label %lp.b\n"
           "lp.a:\n  br label %lp.m\n"
           "lp.b:\n  br label %lp.m\n"
           "lp.m:\n"
           "  %lp.phi = phi ptr [ %932, %lp.a ], [ %939, %lp.b ]\n"
           "  store float 5.000000e-01, ptr %lp.phi, align 4\n"
           "  %941 = load float, ptr %lp.phi, align 4\n")
PRED_OLD = "[ %869, %914 ]"
PRED_NEW = "[ %869, %lp.m ]"


def wrap(bc: bytes) -> bytes:
    # Same 20-byte bitcode wrapper as the runtime's .air.bc dumps (magic, version, offset, size, cputype).
    # llvm-as already writes one for Apple triples.
    if bc[:4] == struct.pack("<I", 0x0B17C0DE):
        return bc
    return struct.pack("<IIIII", 0x0B17C0DE, 0, 20, len(bc), 0xFFFFFFFF) + bc


# Simple-CFG variant (plain OpPhi lowering, as in the crashing fs:6da953332021): a new entry block in
# fs:d4f4824e25d7 (ps_main_(<4 x float> %0, <4 x float> %1, ...)) builds the phi; the original entry
# (implicit %5) gets an explicit label.
FS_DEFINE_TAIL = "ptr addrspace(2) %4) local_unnamed_addr {\n"
FS_PRELUDE = (
    "lp.entry:\n"
    "  %lp.A = alloca [4 x float], align 4\n"
    "  %lp.B = alloca [4 x float], align 4\n"
    "  %lp.x = extractelement <4 x float> %1, i64 0\n"
    "  %lp.u = fptoui float %lp.x to i32\n"
    "  %lp.i = sext i32 %lp.u to i64\n"
    "  %lp.ga = getelementptr inbounds [4 x float], ptr %lp.A, i64 0, i64 %lp.i\n"
    "  %lp.gb = getelementptr inbounds [4 x float], ptr %lp.B, i64 0, i64 2\n"
    "  store float 1.000000e+00, ptr %lp.ga, align 4\n"
    "  store float 2.000000e+00, ptr %lp.gb, align 4\n"
    "  %lp.c = fcmp olt float %lp.x, 5.000000e-01\n"
    "  br i1 %lp.c, label %lp.a, label %lp.b\n"
    "lp.a:\n  br label %lp.m\n"
    "lp.b:\n  br label %lp.m\n"
    "lp.m:\n"
    "  %lp.p = phi ptr [ %lp.ga, %lp.a ], [ %lp.gb, %lp.b ]\n"
    "  store float 3.000000e+00, ptr %lp.p, align 4\n"
    "  %lp.v = load float, ptr %lp.p, align 4\n"
    "  br label %5\n"
    "5:\n")
FS_USE_OLD = "  store float %7, ptr %retSvTarget0, align 16\n"
FS_USE_NEW = "  %lp.s = fadd float %7, %lp.v\n  store float %lp.s, ptr %retSvTarget0, align 16\n"


def main():
    src, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    fs_src = Path(sys.argv[3]) if len(sys.argv) > 3 else None
    out_dir.mkdir(parents=True, exist_ok=True)
    text = src.read_text(encoding="utf-8")
    if text.count(SELECT_OLD) != 1 or text.count(PRED_OLD) != 1:
        sys.exit("source does not match the expected vs:6b4f3350ece4 IR")
    cases = {
        "lpsel": text.replace(SELECT_OLD, SELECT_NEW),
        "lpphi": text.replace(SELECT_OLD, PHI_NEW).replace(PRED_OLD, PRED_NEW),
    }
    names = {"lpsel": "0000_vs_main__lpsel_vs_6b4f3350ece47e6d", "lpphi": "0000_vs_main__lpphi_vs_6b4f3350ece47e6d"}
    if fs_src:
        fs_text = fs_src.read_text(encoding="utf-8")
        if fs_text.count(FS_DEFINE_TAIL) != 1 or fs_text.count(FS_USE_OLD) != 1:
            sys.exit("fs source does not match the expected fs:d4f4824e25d7 IR")
        cases["lpphi_plain"] = fs_text.replace(FS_DEFINE_TAIL, FS_DEFINE_TAIL + FS_PRELUDE).replace(FS_USE_OLD, FS_USE_NEW)
        names["lpphi_plain"] = "0000_ps_main__lpphi_plain_fs_d4f4824e25d7c904"
    llvm_as = find_llvm_as()
    for name, ir in cases.items():
        ll = out_dir / f"{name}.ll"
        ll.write_text(ir, encoding="utf-8")
        bc = out_dir / f"{name}.bc"
        subprocess.run([str(llvm_as), str(ll), "-o", str(bc)], check=True)
        (out_dir / f"{names[name]}.air.bc").write_bytes(wrap(bc.read_bytes()))
        print("wrote", name)


if __name__ == "__main__":
    main()
