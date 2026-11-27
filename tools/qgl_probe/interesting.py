#!/usr/bin/env python3
"""Interestingness test for spirv-reduce: exit 0 when the driver still crashes on the candidate shader.

    spirv-reduce bad_fs.spv -o reduced.spv -- interesting.bat
where interesting.bat is `py -3 tools\\qgl_probe\\interesting.py --vs good_vs.spv --stage fs %1` (spirv-reduce runs
the command with the candidate's path appended). Options after the stage are passed to the probe (colors=, depth=).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    args = sys.argv[1:]
    other = args[args.index("--other") + 1]
    stage = args[args.index("--stage") + 1]
    extra = [a for a in args if "=" in a]
    candidate = args[-1]
    pair = [other, candidate] if stage == "fs" else [candidate, other]
    cmd = [sys.executable, str(HERE / "run_probe.py"), "comp", candidate] if stage == "cs" else \
        [sys.executable, str(HERE / "run_probe.py"), "gfx", *pair, *extra]
    code = subprocess.run(cmd, capture_output=True, text=True).returncode
    return 0 if code in (139, 134, 135, 136) else 1  # SIGSEGV / SIGABRT / SIGBUS / SIGFPE in the driver


if __name__ == "__main__":
    sys.exit(main())
