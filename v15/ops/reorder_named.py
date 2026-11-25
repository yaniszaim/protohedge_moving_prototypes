"""Move named pending arm lines of jobs.txt to the front of the pending arm lines, in the given order.

usage: python reorder_named.py <spec.py> [--apply]
spec defines PRIO = [job names]. Every line is kept verbatim; only pending lines named in PRIO move; they
are placed, in PRIO order, just before the first pending line whose name starts with "arm-". All other
lines keep their relative order. Without --apply, prints the new pending order and changes nothing.
"""
import runpy
import shutil
import sys
from datetime import datetime
from pathlib import Path

Q = Path("/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/queue")
JOBS, STATUS = Q / "jobs.txt", Q / "status.txt"

spec = runpy.run_path(sys.argv[1])
PRIO = spec["PRIO"]
apply = "--apply" in sys.argv

raw = JOBS.read_text().splitlines()
name_of = lambda l: l.split("\t", 1)[0]
seen = {p.split()[3] for p in STATUS.read_text().splitlines() if len(p.split()) >= 4}
is_job = lambda l: l.strip() and not l.startswith("#")
pending = lambda l: is_job(l) and name_of(l) not in seen

names = [name_of(l) for l in raw if is_job(l)]
assert len(names) == len(set(names)), "duplicate names in jobs.txt"
by_name = {name_of(l): l for l in raw if is_job(l)}
missing = [n for n in PRIO if n not in by_name]
not_pending = [n for n in PRIO if n in by_name and n in seen]
if missing or not_pending:
    raise SystemExit(f"not in jobs.txt: {missing}; already started/done: {not_pending}")

move = set(PRIO)
rest = [l for l in raw if not (is_job(l) and name_of(l) in move)]
first_arm = next(i for i, l in enumerate(rest) if pending(l) and name_of(l).startswith("arm-"))
new = rest[:first_arm] + [by_name[n] for n in PRIO] + rest[first_arm:]

assert sorted(new) == sorted(raw), "line multiset changed"
order = [name_of(l) for l in new if pending(l)]
print("\n".join(f"{i:3d} {n}" for i, n in enumerate(order) if n.startswith("arm-")))
if apply:
    bak = JOBS.with_name("jobs.txt.bak-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))
    shutil.copy2(JOBS, bak)
    tmp = JOBS.with_name("jobs.txt.tmp")
    tmp.write_text("\n".join(new) + "\n")
    tmp.replace(JOBS)
    print("applied; backup", bak)
