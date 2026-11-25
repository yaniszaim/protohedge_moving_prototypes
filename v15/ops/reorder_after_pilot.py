"""Insert the post-pilot jobs (s = 0.1) and re-order the pending part of jobs.txt (STAGE_LOG 2026-11-14 pilot entry).

usage: python reorder_after_pilot.py [--apply]
Started/done lines keep their place; every existing line is kept verbatim; pending lines are re-ordered by
the priority list below, and any pending line not named there keeps its relative order at the end.
"""
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SP = Path(__file__).resolve().parent
HERE = Path("/Users/yaniszaim/deephedging moveable prototypes/v15")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(SP))
import v15  # noqa: E402
import post_pilot_jobs as ppj  # noqa: E402

Q = HERE.parent / ".deephedging_real_runs" / "v15" / "queue"
JOBS, STATUS = Q / "jobs.txt", Q / "status.txt"
S = "0.1"

old_lines = [l for l in JOBS.read_text().splitlines() if l.strip()]
name_of = lambda l: l.split("\t", 1)[0]
started = {p.split()[3] for p in STATUS.read_text().splitlines() if len(p.split()) >= 4 and p.split()[2] == "start"}
existing = {name_of(l): l for l in old_lines if not l.startswith("#")}

new = []
for block in ("bs2b", "bs3", "svw4"):
    out = subprocess.run([v15.PY, str(SP / "post_pilot_jobs.py"), S, block], capture_output=True, text=True,
                         check=True).stdout.splitlines()
    new += [l for l in out if l.strip()]

# readouts already covered by mech-bs-fixed (fixed plain k-means K=10/30/50/100 and random K=30 paper/r1)
covered = {f"mech-bs-{r}-plain-kmeans-k{k}-fix" for r in ("paper", "r1", "r2") for k in (10, 30, 50, 100)}
covered |= {f"mech-bs-{r}-plain-random-k30-fix" for r in ("paper", "r1")}
new = [l for l in new if name_of(l) not in covered]

# readouts for fixed twins that no block covers: MLP K=10/30 (BS), random K=30 r2 (BS), random K=100 (SV)
extra_twins = [ppj.parse_arm(f"arm-bs-{r}-mlp-kmeans-k{k}-fix") for k in (10, 30) for r in ("paper", "r1", "r2")]
extra_twins += [ppj.parse_arm("arm-bs-r2-plain-random-k30-fix")]
extra_twins += [ppj.parse_arm(f"arm-sv-{r}-plain-random-k100-fix") for r in ("paper", "r1", "r2")]
new += [ppj.mech_line(a, f"arm-{a.env}-{a.rep}-{a.arm_id}") for a in extra_twins]

lines = dict(existing)
for l in new:
    if name_of(l) not in lines:
        lines[name_of(l)] = l
added = [name_of(l) for l in new if name_of(l) not in existing]


def arm(env, rep, layer, plc, k, mov):
    return f"arm-{env}-{rep}-{layer}-{plc}-k{k}-" + (f"mov-s{S}" if mov == "mov" else mov)


def with_mech(names):
    out = []
    for n in names:
        out.append(n)
        if "mech-" + n[len("arm-"):] in lines:
            out.append("mech-" + n[len("arm-"):])
    return out


R3 = ("paper", "r1", "r2")
R5 = ("paper", "r1", "r2", "r3", "r4")
prio = ["mech-bs-fixed", "detail-sv-paper",
        "banks-sv-r1", "banks-sv-r2"] + [f"banks2-bs-{r}" for r in R5]
# Gate 1 SV (plain K=50/100) interleaved with the BS primary at K*=50 (n=3 -> 5)
prio += with_mech([arm("sv", "paper", "plain", "kmeans", 50, "fix"), arm("sv", "paper", "plain", "kmeans", 100, "fix"),
                   arm("bs", "r2", "plain", "kmeans", 50, "mov"),
                   arm("sv", "r1", "plain", "kmeans", 50, "fix"), arm("sv", "r1", "plain", "kmeans", 100, "fix"),
                   arm("bs", "r3", "plain", "kmeans", 50, "fix"), arm("bs", "r3", "plain", "kmeans", 50, "mov"),
                   arm("sv", "r2", "plain", "kmeans", 50, "fix"), arm("sv", "r2", "plain", "kmeans", 100, "fix"),
                   arm("bs", "r4", "plain", "kmeans", 50, "fix"), arm("bs", "r4", "plain", "kmeans", 50, "mov")])
# M1/M2 arms (BS plain k-means moving K=10 x3, K=30 r2)
prio += with_mech([arm("bs", r, "plain", "kmeans", 10, "mov") for r in R3] + [arm("bs", "r2", "plain", "kmeans", 30, "mov")])
# W4 BS (random K=30: fixed r2, moving x3)
prio += with_mech([arm("bs", "r2", "plain", "random", 30, "fix")] + [arm("bs", r, "plain", "random", 30, "mov") for r in R3])
# SV random K=100 (Gate 1 SV random check; W4 SV twins), then the W4 SV moving arms
prio += with_mech([arm("sv", r, "plain", "random", 100, "fix") for r in R3] + [arm("sv", r, "plain", "random", 100, "mov") for r in R3])
# rest of Stage 2b BS: 2K* for r3/r4 (Stage 0 fits, evaluation only), MLP K*=50 fixed and moving, seed nulls
prio += with_mech([arm("bs", r, "plain", "kmeans", 100, "fix") for r in ("r3", "r4")]
                  + [arm("bs", r, "mlp", "kmeans", 50, "fix") for r in R5]
                  + [arm("bs", r, "mlp", "kmeans", 50, "mov") for r in R5]
                  + [arm("bs", r, "plain", "kmeans", 50, "fix-null") for r in R5])
# SV plain K=250/500 (Stage 1 frontier)
prio += with_mech([arm("sv", r, "plain", "kmeans", k, "fix") for k in (250, 500) for r in R3])
# rest of Stage 3 BS: K=100 (fresh twins + moving), MLP K=10/30 (fixed twins + moving), MLP K=100 fixed (Stage 0 fit)
prio += with_mech([n for r in R3 for n in (arm("bs", r, "plain", "kmeans", 100, "fix-fresh"), arm("bs", r, "plain", "kmeans", 100, "mov"),
                                         arm("bs", r, "mlp", "kmeans", 100, "fix-fresh"), arm("bs", r, "mlp", "kmeans", 100, "mov"))]
                  + [n for k in (30, 10) for r in R3 for n in (arm("bs", r, "mlp", "kmeans", k, "fix"), arm("bs", r, "mlp", "kmeans", k, "mov"))]
                  + [arm("bs", r, "mlp", "kmeans", 100, "fix") for r in R3])
# SV MLP fixed (Stage 1)
prio += with_mech([arm("sv", r, "mlp", "kmeans", k, "fix") for k in (50, 100, 250, 500) for r in R3])

# readouts first: each starts only once its arm is done, takes 2-3 min, and would otherwise wait behind
# every startable fit (the runner starts the first startable job in file order)
running_mech = [n for n in lines if n.startswith("mech-") and n not in started and n not in prio]
prio = running_mech + [n for n in prio if n.startswith("mech-") or n == "detail-sv-paper"] + \
    [n for n in prio if not (n.startswith("mech-") or n == "detail-sv-paper")]

# checks
assert len(prio) == len(set(prio)), [n for n in prio if prio.count(n) > 1]
missing = [n for n in prio if n not in lines]
assert not missing, missing
wrong = [n for n in prio if n in started]
assert not wrong, ("already started", wrong)

head = [l for l in old_lines if l.startswith("#") or name_of(l) in started]
pending = [n for n in lines if n not in started]
tail = [n for n in pending if n not in set(prio)]
order = [lines[n] for n in prio] + [lines[n] for n in tail]
out_lines = head + order
assert {name_of(l) for l in old_lines} <= {name_of(l) for l in out_lines}
for l in out_lines:                                    # every dependency names a job in the file
    if l.startswith("#"):
        continue
    deps = [d for d in l.split("\t")[1].split(",") if d and d != "-"]
    for d in deps:
        assert d in lines, (name_of(l), d)
for l in old_lines:                                    # existing lines kept verbatim
    assert l in out_lines, name_of(l)

print("existing lines %d, added %d, total %d; pending %d (prioritised %d, tail %d)"
      % (len(old_lines), len(added), len(out_lines), len(pending), len(prio), len(tail)))
fits = [n for n in added if n.startswith("arm-")]
print("added arm jobs: %d; added readouts/banks: %d" % (len(fits), len(added) - len(fits)))
for n in [name_of(l) for l in order]:
    dep = lines[n].split("\t")[1]
    print(("+ " if n in added else "  ") + n + "\t[" + dep + "]")
if tail:
    print("TAIL:", tail)

if "--apply" in sys.argv:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    shutil.copy2(JOBS, Q / f"jobs.txt.bak-{stamp}")
    tmp = Q / "jobs.txt.tmp"
    tmp.write_text("\n".join(out_lines) + "\n")
    os.replace(tmp, JOBS)
    print("applied; backup", Q / f"jobs.txt.bak-{stamp}")
