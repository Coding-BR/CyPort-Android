#!/usr/bin/env python3
"""Writes the list of game files the launcher checks before a start (android-app/src/main/assets/game_files.tsv).

Usage: py -3 tools/game_manifest.py <reference game folder> [output tsv]

The reference folder is a complete, working copy of the supported game: Cyberpunk 2077 2.5.0 for Mac (GOG, build
5814786), the folder that holds Cyberpunk2077.app. Only names and sizes are written, never file contents.

Which files are listed is evidence from good runs (logs 20261201_135620, 20261201_221258, 20261201_133651): every file
the game or the runtime opens, maps or lists at start. Left out are files nothing opens: the app bundle's signature,
icons and Info.plist, the GOG installer metadata in the root Contents/, staticshadermsl.metallib, the Galaxy peer
configs for pc / pc_launcher, the winGDK options.

Columns: group, check, size, path.
  group  base  - must be there.
         ep1   - Phantom Liberty: must be there when archive/mac/ep1 exists; without that folder the base game runs.
         voice - a voice-over pack: at least one per archive folder (content, and ep1 when installed); the others are
                 the player's choice.
  check  size  - the size must match (archives, the executable, libraries, caches: a copy cut short or another game
                 version shows here).
         exists - only present (text configs a player may edit).
  path   relative to the game folder, as the game opens it (archive/mac in lower case: the game asks for that name).
"""

import os
import sys

# Not opened by the game or the runtime in the good runs above.
SKIP_PREFIXES = (
    "Contents/",                                  # GOG installer metadata next to the app bundle
    "Cyberpunk2077.app/Contents/_CodeSignature/",
    "engine/config/galaxy/",                      # the game asks for galaxy/mac, which the install does not have
)
SKIP_FILES = {
    "Cyberpunk2077.app/Contents/CodeResources",
    "Cyberpunk2077.app/Contents/embedded.provisionprofile",
    "Cyberpunk2077.app/Contents/Info.plist",
    "Cyberpunk2077.app/Contents/PkgInfo",
    "Cyberpunk2077.app/Contents/Resources/AppIcon.icns",
    "Cyberpunk2077.app/Contents/Resources/Assets.car",
    "engine/staticshadermsl.metallib",
    "r6/config/settings/platform/winGDK/options.json",
}
TEXT_EXTENSIONS = (".ini", ".json", ".xml")


def classify(rel):
    if rel.startswith(SKIP_PREFIXES) or rel in SKIP_FILES:
        return None
    name = rel.rsplit("/", 1)[-1]
    if name.startswith("lang_") and name.endswith("_voice.archive"):
        group = "voice"
    elif rel.startswith("archive/mac/ep1/") or rel == "r6/cache/tweakdb_ep1.bin":
        group = "ep1"
    else:
        group = "base"
    check = "exists" if name.lower().endswith(TEXT_EXTENSIONS) else "size"
    return group, check


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    root = os.path.abspath(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "android-app", "src", "main", "assets", "game_files.tsv")
    if not os.path.isfile(os.path.join(root, "Cyberpunk2077.app", "Contents", "MacOS", "Cyberpunk2077")):
        sys.exit(f"not a game folder (no Cyberpunk2077.app/Contents/MacOS/Cyberpunk2077): {root}")
    rows = []
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            full = os.path.join(dirpath, f)
            rel = os.path.relpath(full, root).replace(os.sep, "/")
            if rel.lower().startswith("archive/mac/"):
                rel = "archive/mac/" + rel[len("archive/mac/"):]
            kind = classify(rel)
            if kind:
                rows.append((kind[0], kind[1], os.path.getsize(full), rel))
    rows.sort(key=lambda r: r[3].lower())
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# Game files the launcher checks before a start; written by tools/game_manifest.py (see its notes).\n")
        fh.write("# group\tcheck\tsize\tpath\n")
        for r in rows:
            fh.write(f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\n")
    by = {}
    for r in rows:
        by[r[0]] = by.get(r[0], 0) + 1
    print(f"{len(rows)} files ({', '.join(f'{k} {v}' for k, v in sorted(by.items()))}), "
          f"{sum(r[2] for r in rows) / 2**30:.1f} GiB -> {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
