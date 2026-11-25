"""Run V15 jobs with a hard cap on concurrent compute processes.

Job file: one job per line, tab-separated ``name  deps  command``; ``deps`` is
``-`` or a comma-separated list of job names that must be done first.  Lines
starting with ``#`` are ignored.  The file is re-read on every poll, so jobs
can be appended or re-ordered while the runner is going (file order is the
priority).  A job is started only while fewer than ``--max-procs`` of this
project's TensorFlow processes are running on the machine (counted from
``ps``, including ones not started by this runner), so the cap also covers
anything else of ours.

Status lines (``start``/``done``/``FAILED`` with timestamps) go to the status
file; a job already marked done there is never re-run.  Each job's output goes
to ``<log-dir>/<name>.log``.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

PY = "/opt/anaconda3/envs/ph_tf213/bin/python"
COMPUTE = re.compile(r"^%s (v15\.py (train|evaluate|diagnose|extract)|repro_variants\.py (train|evaluate)|"
                     r"repro\.py (train-dh|train-ph|evaluate|extract))\b" % re.escape(PY))


def compute_processes() -> int:
    out = subprocess.run(["ps", "-Ao", "command"], capture_output=True, text=True).stdout.splitlines()
    return sum(1 for line in out if COMPUTE.match(line.strip()))


def read_jobs(path: Path):
    jobs = []
    for line in path.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        name, deps, cmd = line.split("\t", 2)
        jobs.append((name.strip(), [d for d in deps.strip().split(",") if d and d != "-"], cmd.strip()))
    return jobs


def read_status(path: Path):
    started, done, failed = set(), set(), set()
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 4:
                {"start": started, "done": done, "FAILED": failed}.get(parts[2], set()).add(parts[3])
    return started, done, failed


def log(status: Path, word: str, name: str, note: str = ""):
    with open(status, "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {word} {name}{(' ' + note) if note else ''}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--status", required=True)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--max-procs", type=int, default=4)
    p.add_argument("--poll", type=float, default=20.0)
    p.add_argument("--nice", type=int, default=10)
    a = p.parse_args()
    jobs_path, status, logs = Path(a.jobs), Path(a.status), Path(a.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    running = {}
    while True:
        for name, proc in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                log(status, "done" if rc == 0 else "FAILED", name)
                del running[name]
        started, done, failed = read_status(status)
        jobs = read_jobs(jobs_path)
        pending = [j for j in jobs if j[0] not in started and j[0] not in running]
        if not pending and not running:
            break
        for name, deps, cmd in pending:
            if any(d in failed for d in deps):
                log(status, "start", name)
                log(status, "FAILED", name, "(a dependency failed)")
                continue
            if not all(d in done for d in deps):
                continue
            if compute_processes() >= a.max_procs:
                break
            log(status, "start", name)
            out = open(logs / f"{name}.log", "w")
            running[name] = subprocess.Popen(["/bin/zsh", "-c", cmd], stdout=out, stderr=subprocess.STDOUT,
                                             preexec_fn=lambda: os.nice(a.nice))
            time.sleep(5)          # let the TensorFlow process appear in ps before counting again
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
