"""Run V16 jobs with a hard cap on concurrent compute processes (V15's runner, with three changes).

Job file: one job per line, ``name<TAB>deps<TAB>command``; deps is ``-`` or comma-separated job names.
The file is re-read every poll, so jobs can be appended while the runner is going; file order is the
priority. A job starts only while fewer than ``--max-procs`` of this project's compute processes are
running on the machine (counted from ``ps``).

Changes from V15:
- ``--stay``: when nothing is pending the runner keeps polling instead of exiting, so the next phase's
  lines can be appended at any time.
- Interrupted jobs: at start-up, a job whose last status word is ``start`` (its process died with the
  machine or the runner) is marked ``interrupted`` and becomes pending again. The start script refuses to
  start while any V16 compute process is alive, so such a job cannot still be running. The job commands
  are idempotent: a training whose directory has no weights is moved aside and restarted from scratch.
- The status words are start / done / FAILED / interrupted; the last word decides a job's state.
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
# one core per job: TensorFlow is set to one thread by the job itself; these stop numpy/scikit-learn
# (MKL, OpenMP, Accelerate) from using every core
ENV = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
           VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
COMPUTE = re.compile(r"^%s (v15\.py (train|evaluate|diagnose|extract)|"
                     r"v16\.py (train|evaluate|bank|snapbank|diagnose|train-dh|faithful|resdiag|delta|select|predict|audit)|"
                     r"e23\.py (move|push|refit|cont|retest|analyze)|"            # E2/E3 (STAGE_LOG 2026-11-23)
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
    last = {}
    if path.exists():
        for line in path.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[2] in ("start", "done", "FAILED", "interrupted"):
                last[parts[3]] = parts[2]
    return last


def log(status: Path, word: str, name: str, note: str = ""):
    with open(status, "a") as f:
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S} {word} {name}{(' ' + note) if note else ''}\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--jobs", required=True)
    p.add_argument("--status", required=True)
    p.add_argument("--log-dir", required=True)
    p.add_argument("--max-procs", type=int, default=3)
    p.add_argument("--poll", type=float, default=20.0)
    p.add_argument("--nice", type=int, default=10)
    p.add_argument("--stay", action="store_true")
    a = p.parse_args()
    jobs_path, status, logs = Path(a.jobs), Path(a.status), Path(a.log_dir)
    logs.mkdir(parents=True, exist_ok=True)
    for name, word in read_status(status).items():              # jobs killed with the last runner
        if word == "start":
            log(status, "interrupted", name, "(process gone at runner start)")
    running = {}
    while True:
        for name, proc in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                log(status, "done" if rc == 0 else "FAILED", name, "" if rc == 0 else f"(exit {rc})")
                del running[name]
        last = read_status(status)
        done = {n for n, w in last.items() if w == "done"}
        failed = {n for n, w in last.items() if w == "FAILED"}
        blocked = {n for n, w in last.items() if w in ("start", "done", "FAILED")}
        jobs = read_jobs(jobs_path)
        pending = [j for j in jobs if j[0] not in blocked and j[0] not in running]
        if not pending and not running and not a.stay:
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
            out = open(logs / f"{name}.log", "a")
            out.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} start ===\n")
            out.flush()
            running[name] = subprocess.Popen(["/bin/zsh", "-c", cmd], stdout=out, stderr=subprocess.STDOUT, env=ENV,
                                             preexec_fn=lambda: os.nice(a.nice))
            time.sleep(5)          # let the process appear in ps before counting again
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
