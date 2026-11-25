"""Reruns of the four BS c6 fits killed when the session ended on 2026-11-16 at about 20:06 (the queue
runner and its fits died with it). A started name never reruns, so each gets a new job name with the
same dependencies and command; the partial caches were moved to _interrupted/20261116-2006/, so the
reruns train from epoch 0 like every other fit."""
from pathlib import Path
J = Path("/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/queue/jobs.txt")
NAMES = ["arm-bs-c6-plain-random-k30-fix", "arm-bs-c6-plain-snap-k50-fix", "arm-bs-c6-plain-snapw-k50-fix",
         "arm-bs-c6-plain-snap-k30-fix"]
lines = {l.split("\t", 1)[0]: l for l in J.read_text().splitlines() if l.strip()}
INSERTS = []
for n in NAMES:
    name, deps, cmd = lines[n].split("\t", 2)
    INSERTS.append((n, ["\t".join([name + "-rerun1", deps, cmd])]))
