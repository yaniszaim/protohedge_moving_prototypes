"""Insert job lines into jobs.txt after anchor jobs, atomically, keeping every existing line verbatim.

usage: python insert_jobs.py <spec.py> [--apply]
spec.py defines INSERTS = [(anchor_name, [line, ...]), ...]; each group goes right after its anchor.
"""
import os
import runpy
import shutil
import sys
from datetime import datetime
from pathlib import Path

Q = Path("/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/queue")
JOBS = Q / "jobs.txt"

spec = runpy.run_path(sys.argv[1])
inserts = spec["INSERTS"]
old = [l for l in JOBS.read_text().splitlines() if l.strip()]
name = lambda l: l.split("\t", 1)[0]
names = [name(l) for l in old]
new_names = [name(l) for _, ls in inserts for l in ls]
assert len(set(new_names)) == len(new_names), "duplicate new names"
assert not set(new_names) & set(names), ("already queued", set(new_names) & set(names))
out = list(old)
for anchor, ls in inserts:
    i = [name(l) for l in out].index(anchor)
    out[i + 1:i + 1] = ls
known = {name(l) for l in out}
for l in out:
    if l.startswith("#"):
        continue
    for d in [d for d in l.split("\t")[1].split(",") if d and d != "-"]:
        assert d in known, (name(l), d)
assert all(l in out for l in old)
for l in out:
    if name(l) in new_names:
        print("+", name(l), "[" + l.split("\t")[1] + "]", "after", out[out.index(l) - 1].split("\t", 1)[0])
print("lines: %d -> %d" % (len(old), len(out)))
if "--apply" in sys.argv:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    shutil.copy2(JOBS, Q / f"jobs.txt.bak-{stamp}")
    tmp = Q / "jobs.txt.tmp"
    tmp.write_text("\n".join(out) + "\n")
    os.replace(tmp, JOBS)
    print("applied; backup jobs.txt.bak-" + stamp)
