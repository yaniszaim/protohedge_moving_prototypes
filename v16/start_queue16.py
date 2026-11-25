"""Start the V16 queue runner detached and kept awake, at most one at a time.

    python start_queue16.py            start (refuses if a runner or an orphaned V16 job is alive)
    python start_queue16.py --status   runner alive?, compute processes, job counts
    python start_queue16.py --stop     stop the runner and the jobs it started

The runner runs as a child of ``caffeinate -i`` in its own session: idle sleep is prevented while it
is alive (on battery as on power); closing the lid still sleeps the machine, which pauses everything,
and it carries on after wake. Output: <root>/queue/runner.log; pid (caffeinate): <root>/queue/runner.pid.
"""
from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / ".deephedging_real_runs" / "v16"
PY = "/opt/anaconda3/envs/ph_tf213/bin/python"
V16_JOB = re.compile(r"^%s (v16\.py (train|evaluate|bank|snapbank|diagnose|train-dh|faithful|resdiag|delta|select|predict|audit)|"
                     r"e23\.py (move|push|refit|cont|retest|analyze))\b" % re.escape(PY))       # e23: STAGE_LOG 2026-11-23


def runner_pids() -> list[int]:
    out = subprocess.run(["pgrep", "-f", "queue_runner16.py --jobs"], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def job_processes() -> list[str]:
    out = subprocess.run(["ps", "-Ao", "pid,command"], capture_output=True, text=True).stdout.splitlines()[1:]
    return [l.strip() for l in out if V16_JOB.match(l.strip().split(None, 1)[1] if len(l.split(None, 1)) > 1 else "")]


def counts(q: Path) -> str:
    last = {}
    st = q / "status.txt"
    if st.exists():
        for line in st.read_text().splitlines():
            p = line.split()
            if len(p) >= 4 and p[2] in ("start", "done", "FAILED", "interrupted"):
                last[p[3]] = p[2]
    names = [l.split("\t")[0] for l in (q / "jobs.txt").read_text().splitlines()
             if l.strip() and not l.startswith("#")] if (q / "jobs.txt").exists() else []
    c = {w: sum(1 for n in names if last.get(n) == w) for w in ("done", "FAILED", "start")}
    return "jobs %d: done %d, running %d, FAILED %d, pending %d" % (
        len(names), c["done"], c["start"], c["FAILED"], len(names) - sum(c.values()))


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--status", action="store_true")
    a.add_argument("--stop", action="store_true")
    a.add_argument("--max-procs", type=int, default=3)
    a.add_argument("--root", default=str(ROOT))
    a = a.parse_args()
    q = Path(a.root) / "queue"
    pids = runner_pids()
    if a.status:
        print("runner alive: pid %s" % pids if pids else "no runner alive")
        print("V16 compute processes: %d" % len(job_processes()))
        print(counts(q))
        return
    if a.stop:
        pf = q / "runner.pid"
        if pf.exists():
            try:
                os.killpg(os.getpgid(int(pf.read_text().strip())), signal.SIGTERM)
            except ProcessLookupError:
                pass
        for pid in pids:
            try:
                os.killpg(os.getpgid(pid), signal.SIGTERM)
            except ProcessLookupError:
                pass
        print("stopped" if pids else "no runner alive")
        return
    if pids:
        sys.exit("a V16 queue runner is already alive (pid %s)" % pids)
    orphans = job_processes()
    if orphans:
        sys.exit("V16 job processes are alive without a runner; stop them first:\n" + "\n".join(orphans))
    q.mkdir(parents=True, exist_ok=True)
    (q / "jobs.txt").touch()
    log = open(q / "runner.log", "a")
    log.write("\n=== runner started %s (max %d) ===\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), a.max_procs))
    log.flush()
    proc = subprocess.Popen(
        ["/usr/bin/caffeinate", "-i", PY, "queue_runner16.py", "--jobs", str(q / "jobs.txt"), "--status",
         str(q / "status.txt"), "--log-dir", str(Path(a.root) / "logs"), "--max-procs", str(a.max_procs), "--stay"],
        cwd=HERE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (q / "runner.pid").write_text("%d\n" % proc.pid)
    print("runner started under caffeinate, pid %d; log %s" % (proc.pid, q / "runner.log"))


if __name__ == "__main__":
    main()
