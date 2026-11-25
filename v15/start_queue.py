"""Start the V15 queue runner detached from the launching shell, at most one at a time.

The runner used to be a background task of the assistant session; when that session ended on
2026-11-16 the runner and the four fits it had started were killed with it. This launcher puts the
runner in its own session (setsid), so closing the launching shell or session does not stop it.

    python start_queue.py            start (refuses if a runner is already alive)
    python start_queue.py --status   say whether a runner is alive
    python start_queue.py --stop     stop the runner and the fits it started

Output goes to <root>/queue/runner.log, the process id to <root>/queue/runner.pid. The cap is 4
compute processes (queue_runner.py counts them from ps).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / ".deephedging_real_runs" / "v15"
PY = "/opt/anaconda3/envs/ph_tf213/bin/python"


def alive() -> list[int]:
    out = subprocess.run(["pgrep", "-f", "queue_runner.py --jobs"], capture_output=True, text=True).stdout.split()
    return [int(p) for p in out if int(p) != os.getpid()]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--status", action="store_true")
    a.add_argument("--stop", action="store_true")
    a.add_argument("--max-procs", type=int, default=4)
    a = a.parse_args()
    pids = alive()
    if a.status:
        print("runner alive: pid %s" % pids if pids else "no runner alive")
        return
    if a.stop:
        for pid in pids:
            os.killpg(os.getpgid(pid), signal.SIGTERM)      # the runner's session: the runner and its fits
        print("stopped %s" % pids if pids else "no runner alive")
        return
    if pids:
        sys.exit("a queue runner is already alive (pid %s); not starting another" % pids)
    q = ROOT / "queue"
    log = open(q / "runner.log", "a")
    log.write("\n=== runner started %s ===\n" % time.strftime("%Y-%m-%d %H:%M:%S"))
    log.flush()
    proc = subprocess.Popen(
        [PY, "queue_runner.py", "--jobs", str(q / "jobs.txt"), "--status", str(q / "status.txt"),
         "--log-dir", str(ROOT / "logs"), "--max-procs", str(a.max_procs)],
        cwd=HERE, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
    (q / "runner.pid").write_text("%d\n" % proc.pid)
    print("runner started, pid %d; log %s" % (proc.pid, q / "runner.log"))


if __name__ == "__main__":
    main()
