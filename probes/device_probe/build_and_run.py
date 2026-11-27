#!/usr/bin/env python3
"""Builds and runs the CyPort-Android device probe (Gate 1 macho_test + Gate 3 vulkan_probe) on the connected phone.

The JDK and the Android SDK / NDK are found by tools/toolchain.py (JAVA_HOME, ANDROID_HOME, .deps/, Android Studio)."""

from __future__ import annotations

import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE_DIR = Path(__file__).resolve().parent
WORK = ROOT / "work" / "probe_build"

sys.path.insert(0, str(ROOT / "tools"))
import toolchain  # noqa: E402

TC = toolchain.find(java=True)
PLATFORM_JAR = TC.platform_jar
CLANG = TC.ndk_tool("clang")
CLANGXX = TC.ndk_wrapper("aarch64-linux-android34-clang++")
GLSLC = TC.shader_tool("glslc")
LLD = TC.lld
AAPT2 = TC.aapt2
D8 = TC.d8
ZIPALIGN = TC.zipalign
APKSIGNER = TC.apksigner
ADB = TC.adb
JAVAC = TC.javac
KEYTOOL = TC.keytool


def run(cmd: list[str | Path], **kwargs) -> subprocess.CompletedProcess:
    str_cmd = [str(c) for c in cmd]
    print(">>", " ".join(str_cmd))
    # d8 / apksigner are Java programs: give them the JDK that was found.
    return subprocess.run(str_cmd, check=True, env=TC.env(), **kwargs)


def bytes_to_c_array(name: str, data: bytes) -> str:
    hex_bytes = ", ".join(f"0x{b:02x}" for b in data)
    return (
        f"alignas(8) inline constexpr unsigned char {name}[] = {{{hex_bytes}}};\n"
        f"inline constexpr size_t {name}Size = sizeof({name});\n"
    )


def main() -> int:
    if WORK.exists():
        shutil.rmtree(WORK)
    (WORK / "gen").mkdir(parents=True)
    (WORK / "classes").mkdir(parents=True)
    (WORK / "dex").mkdir(parents=True)
    (WORK / "apk" / "lib" / "arm64-v8a").mkdir(parents=True)

    # 1. Build ARM64 Mach-O guest.dylib
    guest_o = WORK / "guest.o"
    guest_dylib = WORK / "guest.dylib"
    run([CLANG, "--target=arm64-apple-macos15", "-O2", "-fPIC", "-c", PROBE_DIR / "macho_guest" / "guest.c", "-o", guest_o])
    run([LLD, "-flavor", "darwin", "-arch", "arm64", "-macosx_version_min", "15.0", "-sdk_version", "15.0", "-dylib", "-undefined", "dynamic_lookup", "-o", guest_dylib, guest_o])

    # 2. Compile SPIR-V shaders
    vert_spv = WORK / "tri.vert.spv"
    frag_spv = WORK / "tri.frag.spv"
    run([GLSLC, PROBE_DIR / "shaders" / "tri.vert", "-o", vert_spv])
    run([GLSLC, PROBE_DIR / "shaders" / "tri.frag", "-o", frag_spv])

    # 3. Generate probe_assets.h
    header = [
        "#pragma once",
        "#include <cstddef>",
        bytes_to_c_array("kGuestMachO", guest_dylib.read_bytes()),
        bytes_to_c_array("kTriVertSpv", vert_spv.read_bytes()),
        bytes_to_c_array("kTriFragSpv", frag_spv.read_bytes()),
    ]
    (WORK / "gen" / "probe_assets.h").write_text("\n".join(header), encoding="utf-8")

    # 4. Compile libprobe.so (arm64-v8a)
    so_out = WORK / "apk" / "lib" / "arm64-v8a" / "libprobe.so"
    run([
        CLANGXX,
        "-std=c++20",
        "-O2",
        "-shared",
        "-fPIC",
        f"-I{WORK / 'gen'}",
        PROBE_DIR / "cpp" / "probe_main.cpp",
        "-o",
        so_out,
        "-landroid",
        "-lvulkan",
        "-llog",
        "-static-libstdc++",
    ])

    # 5. Compile Java + DEX
    run([
        JAVAC,
        "--release",
        "17",
        "-cp",
        PLATFORM_JAR,
        "-d",
        WORK / "classes",
        PROBE_DIR / "src" / "com" / "cyport" / "android" / "probe" / "ProbeActivity.java",
    ])
    class_files = list((WORK / "classes").rglob("*.class"))
    run([D8, "--lib", PLATFORM_JAR, "--min-api", "31", "--output", WORK / "dex", *class_files])

    # 6. Link APK with aapt2, add dex & native libs, zipalign, apksigner
    unaligned_apk = WORK / "unaligned.apk"
    aligned_apk = WORK / "aligned.apk"
    signed_apk = WORK / "device_probe.apk"

    run([
        AAPT2,
        "link",
        "-I",
        PLATFORM_JAR,
        "--manifest",
        PROBE_DIR / "AndroidManifest.xml",
        "--min-sdk-version",
        "31",
        "--target-sdk-version",
        "35",
        "-o",
        unaligned_apk,
    ])

    import zipfile

    with zipfile.ZipFile(unaligned_apk, "a", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.write(WORK / "dex" / "classes.dex", "classes.dex")
        zf.write(so_out, "lib/arm64-v8a/libprobe.so")

    run([ZIPALIGN, "-f", "4", unaligned_apk, aligned_apk])

    keystore = ROOT / "work" / "debug.keystore"
    if not keystore.exists():
        run([
            KEYTOOL,
            "-genkeypair",
            "-v",
            "-keystore",
            keystore,
            "-alias",
            "androiddebugkey",
            "-keyalg",
            "RSA",
            "-keysize",
            "2048",
            "-validity",
            "10000",
            "-storepass",
            "android",
            "-keypass",
            "android",
            "-dname",
            "CN=CyPort-Android Debug,O=CyPort-Android,C=US",
        ])

    run([
        APKSIGNER,
        "sign",
        "--ks",
        keystore,
        "--ks-pass",
        "pass:android",
        "--key-pass",
        "pass:android",
        "--out",
        signed_apk,
        aligned_apk,
    ])

    # 7. Install, launch, wait for report, pull it
    run([ADB, "install", "-r", signed_apk])
    remote_report = "/sdcard/Android/data/com.cyport.android.probe/files/probe_report.txt"
    subprocess.run([str(ADB), "shell", "rm", "-f", remote_report], check=False)
    run([ADB, "shell", "am", "start", "-n", "com.cyport.android.probe/.ProbeActivity"])

    print("Waiting for device probe report...")
    local_report = ROOT / "work" / "probe_report.txt"
    for _ in range(30):
        time.sleep(0.5)
        res = subprocess.run(
            [str(ADB), "shell", f"test -s {remote_report} && echo READY"],
            capture_output=True,
            text=True,
        )
        if "READY" in res.stdout:
            break
    run([ADB, "pull", remote_report, local_report])
    print("\n--- DEVICE PROBE REPORT ---\n")
    print(local_report.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
