#!/usr/bin/env python3
"""Finds the toolchain CyPort-Android is built with, and downloads whatever is missing.

What the build needs (versions are pinned below):
  * a JDK 17 or newer (runs kotlinc, d8, apksigner, keytool and sdkmanager);
  * the Android SDK with platform-tools, build-tools, the android-36 platform and NDK r26d;
  * the Kotlin compiler (kotlinc).

Each one is looked for in this order: its environment variable (JAVA_HOME, ANDROID_HOME / ANDROID_SDK_ROOT,
KOTLIN_HOME), the project's own download folder (.deps/, or CYPORT_DEPS_DIR), the copies Android Studio ships or
installs in their default places, and finally PATH. Whatever is still missing is downloaded into .deps/ (the JDK from
Eclipse Adoptium, the Kotlin compiler from JetBrains' GitHub releases, the Android command-line tools from Google),
each archive checked against its published checksum. Missing SDK packages are installed with Google's tools
(`android sdk install` of command-line tools 23+, with --no-metrics, or the older sdkmanager) after you accept the
Android SDK terms: the script asks, or --accept-licenses says yes for you.

Run on its own to check (and fetch) everything without building:
    python tools/toolchain.py [--no-download] [--accept-licenses]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEPS = Path(os.environ.get("CYPORT_DEPS_DIR", ROOT / ".deps")).resolve()

NDK_VERSION = "26.3.11579264"  # NDK r26d
BUILD_TOOLS_VERSION = "36.0.0"
PLATFORM = "android-36"
KOTLIN_VERSION = "2.3.10"
JDK_FEATURE = 21  # version downloaded when no JDK is found; any JDK >= JDK_MIN works
JDK_MIN = 17
SDK_PACKAGES = ["platform-tools", f"build-tools;{BUILD_TOOLS_VERSION}", f"platforms;{PLATFORM}", f"ndk;{NDK_VERSION}"]

SDK_REPOSITORY = "https://dl.google.com/android/repository/repository2-3.xml"
SDK_DOWNLOAD_BASE = "https://dl.google.com/android/repository/"
ADOPTIUM_API = "https://api.adoptium.net/v3/assets/latest/{feature}/hotspot?architecture={arch}&image_type=jdk&os={os}&vendor=eclipse"
KOTLIN_URL = "https://github.com/JetBrains/kotlin/releases/download/v{v}/kotlin-compiler-{v}.zip"
USER_AGENT = "cyport-android-build"

IS_WINDOWS = os.name == "nt"
IS_MAC = sys.platform == "darwin"
EXE = ".exe" if IS_WINDOWS else ""
BAT = ".bat" if IS_WINDOWS else ""
CMD = ".cmd" if IS_WINDOWS else ""
# The NDK ships x86_64 host binaries only (they run under emulation on ARM Windows / Apple silicon).
NDK_HOST = "windows-x86_64" if IS_WINDOWS else ("darwin-x86_64" if IS_MAC else "linux-x86_64")


class ToolchainError(SystemExit):
    pass


@dataclass
class Toolchain:
    java_home: Path
    sdk: Path
    kotlin_home: Path

    @property
    def ndk(self) -> Path:
        return self.sdk / "ndk" / NDK_VERSION

    @property
    def ndk_bin(self) -> Path:
        return self.ndk / "toolchains" / "llvm" / "prebuilt" / NDK_HOST / "bin"

    @property
    def build_tools(self) -> Path:
        return self.sdk / "build-tools" / BUILD_TOOLS_VERSION

    @property
    def platform_jar(self) -> Path:
        return self.sdk / "platforms" / PLATFORM / "android.jar"

    def ndk_tool(self, name: str) -> Path:
        """clang++, llvm-strip, ... from the NDK (`name` without .exe)."""
        return self.ndk_bin / f"{name}{EXE}"

    def ndk_wrapper(self, name: str) -> Path:
        """Target-prefixed compiler wrappers such as aarch64-linux-android34-clang++ (.cmd on Windows)."""
        return self.ndk_bin / f"{name}{CMD}"

    @property
    def shader_tools(self) -> Path:
        return self.ndk / "shader-tools" / NDK_HOST

    def shader_tool(self, name: str) -> Path:
        """glslc, spirv-val, ... from the NDK's shader-tools (`name` without .exe)."""
        return self.shader_tools / f"{name}{EXE}"

    @property
    def aapt2(self) -> Path:
        return self.build_tools / f"aapt2{EXE}"

    @property
    def d8(self) -> Path:
        return self.build_tools / f"d8{BAT}"

    @property
    def zipalign(self) -> Path:
        return self.build_tools / f"zipalign{EXE}"

    @property
    def apksigner(self) -> Path:
        return self.build_tools / f"apksigner{BAT}"

    @property
    def lld(self) -> Path:
        return self.build_tools / f"lld{EXE}"

    @property
    def adb(self) -> Path:
        return self.sdk / "platform-tools" / f"adb{EXE}"

    @property
    def keytool(self) -> Path:
        return self.java_home / "bin" / f"keytool{EXE}"

    @property
    def javac(self) -> Path:
        return self.java_home / "bin" / f"javac{EXE}"

    @property
    def kotlinc(self) -> Path:
        return self.kotlin_home / "bin" / f"kotlinc{BAT}"

    @property
    def kotlin_stdlib(self) -> Path:
        return self.kotlin_home / "lib" / "kotlin-stdlib.jar"

    def env(self) -> dict[str, str]:
        """Environment for the Java-based tools (kotlinc, d8, apksigner, sdkmanager)."""
        env = os.environ.copy()
        env["JAVA_HOME"] = str(self.java_home)
        env["PATH"] = str(self.java_home / "bin") + os.pathsep + env.get("PATH", "")
        return env

    def describe(self) -> str:
        return (f"   JDK     {self.java_home} (Java {jdk_version(self.java_home)})\n"
                f"   SDK     {self.sdk}\n"
                f"   NDK     {self.ndk}\n"
                f"   Kotlin  {self.kotlin_home} ({kotlin_version(self.kotlin_home)})")


# --------------------------------------------------------------------------------------------------------------------
# Downloads


def _request(url: str) -> urllib.request.Request:
    return urllib.request.Request(url, headers={"User-Agent": USER_AGENT})


def fetch_text(url: str) -> str:
    with urllib.request.urlopen(_request(url), timeout=120) as r:
        return r.read().decode("utf-8")


def download(url: str, dest: Path, algo: str | None = None, expected: str | None = None) -> Path:
    """Downloads `url` to `dest` and checks its hash (when given). A partial file never takes the final name."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and algo and expected:  # left over from an earlier run that stopped later on
        h = hashlib.new(algo)
        with open(dest, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        if h.hexdigest().lower() == expected.lower():
            print(f"   using the already downloaded {dest.name}")
            return dest
    part = dest.with_name(dest.name + ".part")
    print(f"   downloading {url}")
    h = hashlib.new(algo) if algo else None
    with urllib.request.urlopen(_request(url), timeout=120) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, next_report = 0, 0.1
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            if h:
                h.update(chunk)
            done += len(chunk)
            if total and done / total >= next_report:
                print(f"     {done >> 20} / {total >> 20} MiB")
                next_report += 0.1
    if h and expected and h.hexdigest().lower() != expected.lower():
        part.unlink(missing_ok=True)
        raise ToolchainError(f"checksum mismatch for {url}: {algo} {h.hexdigest()}, expected {expected}")
    part.replace(dest)
    return dest


def _long(p: Path) -> str:
    """Path for file operations: on Windows with the \\\\?\\ prefix, so the deep folders inside the SDK archives
    (cmdline-tools has 170-character entries) do not hit the 260-character MAX_PATH limit."""
    s = str(Path(p).resolve())
    if IS_WINDOWS and not s.startswith("\\\\?\\"):
        s = "\\\\?\\UNC\\" + s[2:] if s.startswith("\\\\") else "\\\\?\\" + s
    return s


def _rmtree(p: Path) -> None:
    if p.exists():
        shutil.rmtree(_long(p))


def _move(src: Path, dst: Path) -> None:
    _rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(_long(src), _long(dst))


def _make_executable_tree(root: Path) -> None:
    if IS_WINDOWS:
        return
    for p in root.rglob("*"):
        if p.is_file() and (p.parent.name == "bin" or p.suffix in ("", ".sh")):
            p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def extract(archive: Path, into: Path) -> Path:
    """Unpacks a .zip or .tar.gz into a fresh folder and returns its single top-level directory."""
    _rmtree(into)
    into.mkdir(parents=True)
    base = os.path.normcase(str(into.resolve()))
    if archive.name.endswith(".zip"):
        with zipfile.ZipFile(archive) as zf:
            for info in zf.infolist():
                target = Path(os.path.normpath(os.path.join(str(into.resolve()), info.filename)))
                if not os.path.normcase(str(target)).startswith(base):
                    raise ToolchainError(f"{archive}: entry {info.filename!r} points outside the target folder")
                zf.extract(info, _long(into))
                mode = info.external_attr >> 16
                if mode and not IS_WINDOWS and not info.is_dir():
                    target.chmod(mode | stat.S_IRUSR)
    else:
        with tarfile.open(archive) as tf:
            if hasattr(tarfile, "data_filter"):
                tf.extractall(into, filter="data")
            else:
                tf.extractall(into)
    entries = [p for p in into.iterdir()]
    return entries[0] if len(entries) == 1 and entries[0].is_dir() else into


# --------------------------------------------------------------------------------------------------------------------
# JDK


def jdk_version(home: Path) -> int:
    """Feature version from <home>/release (JAVA_VERSION="21.0.12"); 0 when unknown."""
    try:
        text = (home / "release").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0
    m = re.search(r'JAVA_VERSION="(\d+)(?:\.(\d+))?', text)
    if not m:
        return 0
    major = int(m.group(1))
    return int(m.group(2) or 0) if major == 1 else major  # "1.8" -> 8


def _is_jdk(home: Path | None) -> bool:
    return bool(home) and (home / "bin" / f"java{EXE}").is_file() and (home / "bin" / f"keytool{EXE}").is_file() \
        and jdk_version(home) >= JDK_MIN


def _jdk_candidates() -> list[Path]:
    c: list[Path] = []
    if os.environ.get("JAVA_HOME"):
        c.append(Path(os.environ["JAVA_HOME"]))
    c += sorted(DEPS.glob("jdk-*"), reverse=True)
    if IS_WINDOWS:
        pf = [Path(os.environ.get(v, "")) for v in ("ProgramFiles", "ProgramW6432") if os.environ.get(v)]
        for base in pf:
            c.append(base / "Android" / "Android Studio" / "jbr")
            for vendor in ("Microsoft", "Eclipse Adoptium", "Java", "Zulu", "BellSoft", "Amazon Corretto"):
                c += sorted((base / vendor).glob("jdk*"), reverse=True)
        local = os.environ.get("LOCALAPPDATA")
        if local:
            c.append(Path(local) / "Programs" / "Android Studio" / "jbr")
    elif IS_MAC:
        c.append(Path("/Applications/Android Studio.app/Contents/jbr/Contents/Home"))
        c += sorted(Path("/Library/Java/JavaVirtualMachines").glob("*/Contents/Home"), reverse=True)
    else:
        c += [Path("/opt/android-studio/jbr"), Path.home() / "android-studio" / "jbr"]
        c += sorted(Path("/usr/lib/jvm").glob("*"), reverse=True)
    java = shutil.which("java")
    if java:
        c.append(Path(java).resolve().parent.parent)
    return c


def find_jdk() -> Path | None:
    for home in _jdk_candidates():
        if _is_jdk(home):
            return home
    return None


def download_jdk() -> Path:
    os_name = "windows" if IS_WINDOWS else ("mac" if IS_MAC else "linux")
    machine = platform.machine().lower()
    arch = "aarch64" if machine in ("arm64", "aarch64") else "x64"
    url = ADOPTIUM_API.format(feature=JDK_FEATURE, arch=arch, os=os_name)
    print(f"== No JDK {JDK_MIN}+ found: fetching Eclipse Temurin {JDK_FEATURE} ({os_name}/{arch})")
    assets = json.loads(fetch_text(url))
    if not assets:
        raise ToolchainError(f"Adoptium lists no JDK {JDK_FEATURE} for {os_name}/{arch} ({url})")
    pkg = assets[0]["binary"]["package"]
    archive = download(pkg["link"], DEPS / "downloads" / pkg["name"], "sha256", pkg["checksum"])
    top = extract(archive, DEPS / "_jdk_unpack")
    home = top / "Contents" / "Home" if (top / "Contents" / "Home").is_dir() else top
    dest = DEPS / f"jdk-{JDK_FEATURE}"
    _move(home, dest)
    _rmtree(DEPS / "_jdk_unpack")
    archive.unlink(missing_ok=True)
    if not _is_jdk(dest):
        raise ToolchainError(f"the downloaded JDK in {dest} is not usable")
    return dest


# --------------------------------------------------------------------------------------------------------------------
# Kotlin


def kotlin_version(home: Path) -> str:
    try:
        return (home / "build.txt").read_text(encoding="utf-8").strip()
    except OSError:
        return "unknown version"


def _is_kotlin(home: Path | None) -> bool:
    if not home or not (home / "bin" / f"kotlinc{BAT}").is_file() or not (home / "lib" / "kotlin-stdlib.jar").is_file():
        return False
    m = re.match(r"(\d+)\.", kotlin_version(home))
    return not m or int(m.group(1)) >= 2


def _kotlin_candidates() -> list[Path]:
    c: list[Path] = []
    if os.environ.get("KOTLIN_HOME"):
        c.append(Path(os.environ["KOTLIN_HOME"]))
    c.append(DEPS / f"kotlinc-{KOTLIN_VERSION}")
    c += sorted(DEPS.glob("kotlinc-*"), reverse=True)
    if IS_WINDOWS:
        for v in ("ProgramFiles", "ProgramW6432"):
            if os.environ.get(v):
                c.append(Path(os.environ[v]) / "Android" / "Android Studio" / "plugins" / "Kotlin" / "kotlinc")
        if os.environ.get("LOCALAPPDATA"):
            c.append(Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Android Studio" / "plugins" / "Kotlin" / "kotlinc")
    elif IS_MAC:
        c.append(Path("/Applications/Android Studio.app/Contents/plugins/Kotlin/kotlinc"))
    else:
        c += [Path("/opt/android-studio/plugins/Kotlin/kotlinc"), Path.home() / "android-studio/plugins/Kotlin/kotlinc"]
    kotlinc = shutil.which("kotlinc")
    if kotlinc:
        c.append(Path(kotlinc).resolve().parent.parent)
    return c


def find_kotlin() -> Path | None:
    for home in _kotlin_candidates():
        if _is_kotlin(home):
            return home
    return None


def download_kotlin() -> Path:
    print(f"== No Kotlin compiler found: fetching kotlin-compiler {KOTLIN_VERSION}")
    url = KOTLIN_URL.format(v=KOTLIN_VERSION)
    sha256 = fetch_text(url + ".sha256").split()[0]
    archive = download(url, DEPS / "downloads" / f"kotlin-compiler-{KOTLIN_VERSION}.zip", "sha256", sha256)
    top = extract(archive, DEPS / "_kotlin_unpack")
    dest = DEPS / f"kotlinc-{KOTLIN_VERSION}"
    _move(top, dest)
    _rmtree(DEPS / "_kotlin_unpack")
    archive.unlink(missing_ok=True)
    _make_executable_tree(dest / "bin")
    if not _is_kotlin(dest):
        raise ToolchainError(f"the downloaded Kotlin compiler in {dest} is not usable")
    return dest


# --------------------------------------------------------------------------------------------------------------------
# Android SDK


def _sdk_candidates() -> list[Path]:
    c: list[Path] = []
    for var in ("ANDROID_HOME", "ANDROID_SDK_ROOT"):
        if os.environ.get(var):
            c.append(Path(os.environ[var]))
    c.append(DEPS / "android-sdk")
    if IS_WINDOWS and os.environ.get("LOCALAPPDATA"):
        c.append(Path(os.environ["LOCALAPPDATA"]) / "Android" / "Sdk")
    elif IS_MAC:
        c.append(Path.home() / "Library" / "Android" / "sdk")
    else:
        c.append(Path.home() / "Android" / "Sdk")
    return c


def sdk_missing(sdk: Path) -> list[str]:
    """SDK packages (sdkmanager names) the build needs that `sdk` lacks."""
    probe = Toolchain(Path("."), sdk, Path("."))
    checks = {
        "platform-tools": probe.adb,
        f"build-tools;{BUILD_TOOLS_VERSION}": probe.aapt2,
        f"platforms;{PLATFORM}": probe.platform_jar,
        f"ndk;{NDK_VERSION}": probe.ndk_tool("clang++"),
    }
    return [pkg for pkg, path in checks.items() if not path.is_file()]


def find_sdk() -> Path | None:
    """The first SDK that has everything; else the first one that exists (packages get added to it)."""
    existing = [p for p in _sdk_candidates() if p.is_dir()]
    for sdk in existing:
        if not sdk_missing(sdk):
            return sdk
    return existing[0] if existing else None


def _cmdline_bins(sdk: Path) -> list[Path]:
    return [d / "bin" for d in [sdk / "cmdline-tools" / "latest", *sorted((sdk / "cmdline-tools").glob("*"),
                                                                          reverse=True), sdk / "tools"]]


def _android_cli(sdk: Path) -> Path | None:
    """`android` of command-line tools 23+: its `android sdk install` replaces sdkmanager."""
    for b in _cmdline_bins(sdk):
        for name in (f"android{EXE}", "android.bat") if IS_WINDOWS else ("android",):
            if (b / name).is_file() and (b / f"sdkmanager{BAT}").is_file():
                return b / name
    return None


def _sdkmanager(sdk: Path) -> Path | None:
    for b in _cmdline_bins(sdk):
        if (b / f"sdkmanager{BAT}").is_file():
            return b / f"sdkmanager{BAT}"
    return None


def install_cmdline_tools(sdk: Path) -> Path:
    host = "windows" if IS_WINDOWS else ("macosx" if IS_MAC else "linux")
    print("== Android command-line tools (sdkmanager) not found: fetching them from Google")
    root = ET.fromstring(fetch_text(SDK_REPOSITORY))
    pkg = next((p for p in root.iter("remotePackage") if p.get("path") == "cmdline-tools;latest"), None)
    if pkg is None:
        raise ToolchainError(f"cmdline-tools;latest not listed in {SDK_REPOSITORY}")
    want_arm = platform.machine().lower() in ("arm64", "aarch64")
    archives = []
    for arc in pkg.iter("archive"):
        host_os = arc.find("host-os")
        if host_os is None or host_os.text != host:
            continue
        url = arc.find("complete/url").text
        archives.append((url, arc.find("complete/checksum").text))
    if not archives:
        raise ToolchainError(f"no cmdline-tools archive for host {host} in {SDK_REPOSITORY}")
    if IS_MAC:  # mac_arm64 / mac_x86_64 builds
        archives.sort(key=lambda a: ("arm64" in a[0]) != want_arm)
    url, sha1 = archives[0]
    archive = download(SDK_DOWNLOAD_BASE + url, DEPS / "downloads" / url, "sha1", sha1)
    top = extract(archive, DEPS / "_cmdline_unpack")
    dest = sdk / "cmdline-tools" / "latest"
    _move(top, dest)
    _rmtree(DEPS / "_cmdline_unpack")
    archive.unlink(missing_ok=True)
    _make_executable_tree(dest / "bin")
    tool = _sdkmanager(sdk)
    if not tool:
        raise ToolchainError(f"sdkmanager not found in {dest} after unpacking {url}")
    return tool


SDK_TERMS_URL = "https://developer.android.com/studio/terms"


def confirm_sdk_terms(accept_licenses: bool) -> None:
    """Asks the user to accept the Android SDK terms before anything is installed.

    Command-line tools 23+ no longer ask (their `android sdk install` only prints the link), so the question is
    asked here; with older tools the answer is also passed on to sdkmanager's own prompts."""
    print("   These packages are provided by Google under the Android Software Development Kit License Agreement:")
    print(f"   {SDK_TERMS_URL}")
    if accept_licenses:
        print("   Accepted with --accept-licenses.")
        return
    try:
        answer = input("   Have you read and do you accept these terms? [y/N] ")
    except EOFError:  # no console (input redirected): never assume a yes
        answer = ""
    if answer.strip().lower() not in ("y", "yes"):
        raise ToolchainError("The Android SDK terms were not accepted, so nothing was installed. Run the build again "
                             "in a terminal and answer y, or pass --accept-licenses if you accept them.")


def install_sdk_packages(sdk: Path, packages: list[str], java_home: Path, accept_licenses: bool) -> None:
    print(f"== Installing Android SDK packages into {sdk}: {', '.join(packages)} (NDK r26d alone is ~700 MB)")
    confirm_sdk_terms(accept_licenses)
    if not _sdkmanager(sdk):
        install_cmdline_tools(sdk)
    env = os.environ.copy()
    env["JAVA_HOME"] = str(java_home)
    cli = _android_cli(sdk)
    if cli:
        # Google's Android CLI collects usage statistics unless told not to.
        cmd = [str(cli), "--no-metrics", f"--sdk={sdk}", "sdk", "install", *[p.replace(";", "/") for p in packages]]
    else:
        pkg_file = DEPS / "sdk_packages.txt"
        pkg_file.parent.mkdir(parents=True, exist_ok=True)
        pkg_file.write_text("\n".join(packages) + "\n", encoding="utf-8")
        cmd = [str(_sdkmanager(sdk)), f"--sdk_root={sdk}", f"--package_file={pkg_file}"]
    print(">>", " ".join(cmd))
    # The terms were accepted above: answer the licence questions older sdkmanager versions still ask.
    res = subprocess.run(cmd, env=env, input="y\n" * 50, text=True)
    still = sdk_missing(sdk)
    if res.returncode != 0 or still:
        raise ToolchainError(f"The SDK tool did not install {', '.join(still) or ', '.join(packages)} "
                             f"(exit code {res.returncode}).")


# --------------------------------------------------------------------------------------------------------------------


def ensure(download_missing: bool = True, accept_licenses: bool = False, quiet: bool = False) -> Toolchain:
    """Returns a complete toolchain, downloading what is missing (unless download_missing is False)."""

    def missing(what: str, hint: str) -> ToolchainError:
        return ToolchainError(f"{what} not found and downloads are off (--no-download). {hint}")

    java = find_jdk()
    if not java:
        if not download_missing:
            raise missing(f"A JDK {JDK_MIN}+", "Set JAVA_HOME to a JDK 17 or newer.")
        java = download_jdk()

    kotlin = find_kotlin()
    if not kotlin:
        if not download_missing:
            raise missing("The Kotlin compiler", "Set KOTLIN_HOME to an unpacked kotlin-compiler-2.x.")
        kotlin = download_kotlin()

    sdk = find_sdk()
    if sdk is None:
        sdk = DEPS / "android-sdk"
        sdk.mkdir(parents=True, exist_ok=True)
        print(f"== No Android SDK found: creating one in {sdk}")
    need = sdk_missing(sdk)
    if need:
        if not download_missing:
            quoted = " ".join(f'"{p}"' for p in need)
            raise missing(f"Android SDK packages {', '.join(need)} in {sdk}", f"Install them with: sdkmanager {quoted}")
        install_sdk_packages(sdk, need, java, accept_licenses)

    tc = Toolchain(java, sdk, kotlin)
    if not quiet:
        print("== Toolchain")
        print(tc.describe())
    return tc


def find(java: bool = False, kotlin: bool = False) -> Toolchain:
    """Toolchain for the developer scripts (tests, probes): never downloads, fails with a hint instead.

    Only the Android SDK / NDK is required; a script that also runs javac / keytool or kotlinc passes java=True /
    kotlin=True. A part that is not required and not found is left as an empty path. Run tools/toolchain.py (or
    build.bat deps) once to fetch everything."""
    hint = "Run `python tools/toolchain.py` (or `build.bat deps`) to fetch it."
    sdk = find_sdk()
    need = sdk_missing(sdk) if sdk else ["the Android SDK"]
    if need:
        raise ToolchainError(f"{', '.join(need)} not found{f' in {sdk}' if sdk else ''}. {hint}")
    jdk = find_jdk()
    if java and not jdk:
        raise ToolchainError(f"A JDK {JDK_MIN}+ not found (set JAVA_HOME). {hint}")
    kt = find_kotlin()
    if kotlin and not kt:
        raise ToolchainError(f"The Kotlin compiler not found (set KOTLIN_HOME). {hint}")
    return Toolchain(jdk or Path(), sdk, kt or Path())


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)  # keep our lines in order with the tools' own output
    ap = argparse.ArgumentParser(description="Check (and fetch) the CyPort-Android build toolchain")
    ap.add_argument("--no-download", action="store_true", help="only look, never download")
    ap.add_argument("--accept-licenses", action="store_true",
                    help="answer 'y' to sdkmanager's licence questions (only if you accept the Android SDK licence)")
    args = ap.parse_args()
    ensure(download_missing=not args.no_download, accept_licenses=args.accept_licenses)
    print("Toolchain complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
