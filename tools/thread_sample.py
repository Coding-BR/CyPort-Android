#!/usr/bin/env python3
"""Per-thread CPU picture of the running game, read over adb. Nothing is installed or changed on the phone.

Two snapshots of /proc/<pid>/task/*/{stat,schedstat,status} taken `--secs` apart give, for every thread:

    cpu      share of one core the thread was running (schedstat run time)
    user/sys the same time split into user mode and kernel mode (stat utime/stime, 10 ms ticks: coarse)
    rq-wait  time the thread was runnable but had no core, ms per second
    slices   how many times it was put on a core per second
    vol      voluntary context switches per second (it went to sleep: futex, semaphore, I/O)
    invol    involuntary ones per second (preempted while it still wanted to run; sched_yield lands here too)
    core     the core it ran on last

How to read it for a worker thread:
    high cpu, almost all user, few switches       -> it computes (or spins in user mode: needs a PC sampler to tell)
    high sys share and thousands of switches      -> it burns time going to sleep and waking, or in sched_yield
    large rq-wait                                 -> more runnable threads than cores the scheduler gives the process

Usage:
    py -3 tools/thread_sample.py [--secs 10] [--process NAME] [--top 20]
"""
from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys

ADB = pathlib.Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / "adb.exe"

SNAP = r"""
p=%s
for t in /proc/$p/task/*; do
  echo "T ${t##*/} $(cat $t/comm 2>/dev/null)"
  echo "S $(cat $t/stat 2>/dev/null)"
  echo "H $(cat $t/schedstat 2>/dev/null)"
  grep ctxt $t/status 2>/dev/null
done
echo "E $(cat /proc/uptime)"
"""


def sh(script: str) -> str:
    r = subprocess.run([str(ADB), "shell", "sh"], input=script.encode(), capture_output=True, timeout=120)
    return r.stdout.decode("utf-8", "replace")


def find_pid(name: str | None) -> tuple[str, str]:
    out = sh("ps -A -o PID,NAME\n")
    rows = [ln.split(None, 1) for ln in out.splitlines()[1:] if ln.strip()]
    if name:
        hits = [r for r in rows if len(r) == 2 and r[1].strip() == name]
    else:
        hits = [r for r in rows if len(r) == 2 and r[1].strip().endswith(":game")]
    if not hits:
        sys.exit(f"process not found: {name or '<package>:game'} (is the game running?)")
    return hits[0][0], hits[0][1].strip()


def snapshot(pid: str) -> tuple[dict[int, dict], float]:
    threads: dict[int, dict] = {}
    cur = None
    uptime = 0.0
    for ln in sh(SNAP % pid).splitlines():
        if ln.startswith("T "):
            parts = ln.split(" ", 2)
            cur = threads.setdefault(int(parts[1]), {"name": parts[2] if len(parts) > 2 else "?"})
        elif ln.startswith("S ") and cur is not None:
            rp = ln.rfind(")")
            f = ln[rp + 2:].split()
            if len(f) > 36:
                cur["ut"], cur["st"], cur["core"] = int(f[11]), int(f[12]), int(f[36])
        elif ln.startswith("H ") and cur is not None:
            f = ln[2:].split()
            if len(f) == 3:
                cur["run"], cur["wait"], cur["slices"] = int(f[0]), int(f[1]), int(f[2])
        elif ln.startswith("voluntary_ctxt_switches") and cur is not None:
            cur["vol"] = int(ln.split()[-1])
        elif ln.startswith("nonvoluntary_ctxt_switches") and cur is not None:
            cur["invol"] = int(ln.split()[-1])
        elif ln.startswith("E "):
            uptime = float(ln.split()[1])
    return threads, uptime


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--process", help="exact process name; default: the one that ends with ':game'")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    if not ADB.exists():
        sys.exit(f"adb not found at {ADB}")
    pid, pname = find_pid(a.process)
    hz = int(sh("getconf CLK_TCK\n").strip() or 100)
    s0, u0 = snapshot(pid)
    sh(f"sleep {a.secs}\n")
    s1, u1 = snapshot(pid)
    dt = u1 - u0
    if dt <= 0:
        sys.exit("no time passed between the snapshots (process gone?)")
    keys = ("ut", "st", "run", "wait", "slices", "vol", "invol")
    rows = []
    for tid, b in s1.items():
        a0 = s0.get(tid)
        if not a0 or any(k not in b or k not in a0 for k in keys):
            continue
        d = {k: b[k] - a0[k] for k in keys}
        rows.append((d["run"], tid, b["name"], d, b.get("core", -1)))
    rows.sort(reverse=True)
    total = sum(r[0] for r in rows) / 1e9 / dt
    print(f"{pname} (pid {pid}): {len(s1)} threads, {dt:.1f} s window, {total:.2f} cores in total")
    print(f"{'thread':<18}{'tid':>7}{'cpu%':>7}{'user%':>7}{'sys%':>6}{'rq-wait ms/s':>14}{'slices/s':>10}"
          f"{'vol/s':>9}{'invol/s':>9}{'core':>6}")
    for run, tid, name, d, core in rows[:a.top]:
        print(f"{name:<18}{tid:>7}{run / 1e7 / dt:>7.1f}{d['ut'] * 100.0 / hz / dt:>7.1f}"
              f"{d['st'] * 100.0 / hz / dt:>6.1f}{d['wait'] / 1e6 / dt:>14.1f}{d['slices'] / dt:>10.0f}"
              f"{d['vol'] / dt:>9.0f}{d['invol'] / dt:>9.0f}{core:>6}")


if __name__ == "__main__":
    main()
