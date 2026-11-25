"""Queue Stage 2b SV and Stage 3 SV for a given K*_SV (STAGE_LOG 2026-11-14 17:49).

usage: python build_sv_queue.py <K*_SV> [--apply]
1. inserts the Stage 2b SV lines (post_pilot_jobs.py 0.1 sv2b K) after the BS K=30 r2 arm and the Stage 3
   SV lines (sv3) after the SV fixed K=500 group, via insert_jobs.py;
2. reorders (reorder_named.py) so the pending Gate 2 inputs come first, in the 17:49 order:
   BS primary r3/r4 and K=30 r2, SV banks, SV primary, SV MLP (fixed then moving), SV nulls, BS MLP K=50,
   BS nulls.
Without --apply it writes the two spec files and runs both helpers in dry-run mode where possible."""
import subprocess
import sys
from pathlib import Path

S = Path("/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad")
Q = Path("/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15/queue")
PY = "/opt/anaconda3/envs/ph_tf213/bin/python"
K = int(sys.argv[1])
apply = "--apply" in sys.argv
R5 = ["paper", "r1", "r2", "r3", "r4"]
T = "mov-s0.1"


def gen(block):
    out = subprocess.run([PY, str(S / "post_pilot_jobs.py"), "0.1", block, str(K)], capture_output=True, text=True, check=True)
    return [l for l in out.stdout.splitlines() if l.strip()]


name = lambda l: l.split("\t", 1)[0]
l2b, l3 = gen("sv2b"), gen("sv3")
by = {name(l): l for l in l2b}
arms_in_order = (
    [f"banks2-sv-{r}" for r in ("r3", "r4", "paper", "r1", "r2")]
    + [f"arm-sv-{r}-plain-kmeans-k{K}-fix" for r in ("r3", "r4")]
    + [f"arm-sv-{r}-plain-kmeans-k{K}-{T}" for r in R5]
    + [f"arm-sv-{r}-plain-kmeans-k{2 * K}-fix" for r in R5]
    + [f"arm-sv-{r}-mlp-kmeans-k{K}-fix" for r in R5]
    + [f"arm-sv-{r}-mlp-kmeans-k{K}-{T}" for r in R5]
    + [f"arm-sv-{r}-plain-kmeans-k{K}-fix-null" for r in R5])
jobs_now = {name(l) for l in (Q / "jobs.txt").read_text().splitlines() if l.strip() and not l.startswith("#")}
ordered, seen = [], set()
for n in arms_in_order:
    if n in by and n not in seen:
        ordered.append(by[n]); seen.add(n)
        m = "mech-" + n[4:] if n.startswith("arm-") else None
        if m in by:
            ordered.append(by[m]); seen.add(m)
rest = [l for l in l2b if name(l) not in seen]
assert not [l for l in rest if not name(l).startswith("mech-")], [name(l) for l in rest]
ordered += rest
print(f"Stage 2b SV, K*={K}: {len(l2b)} new lines; Stage 3 SV: {len(l3)} new lines")
for l in ordered:
    print("  2b", name(l), "[" + l.split("\t")[1] + "]")
for l in l3:
    if not name(l).startswith("mech-"):
        print("  3 ", name(l), "[" + l.split("\t")[1] + "]")
spec_ins = S / f"spec_insert_sv_k{K}.py"
spec_ins.write_text("INSERTS = " + repr([("arm-bs-r2-plain-kmeans-k30-mov-s0.1", ordered),
                                          ("arm-sv-r2-plain-kmeans-k500-fix", l3)]) + "\n")
status = (Q / "status.txt").read_text().splitlines()
started = {p.split()[3] for p in status if len(p.split()) >= 4}
prio = ([f"arm-bs-{r}-plain-kmeans-k50-{x}" for r in ("r3", "r4") for x in ("fix", T)]
        + [f"arm-bs-r2-plain-kmeans-k30-{T}"]
        + [n for n in arms_in_order if n in jobs_now or n in by])
prio += [f"arm-bs-{r}-mlp-kmeans-k50-fix" for r in R5] + [f"arm-bs-{r}-mlp-kmeans-k50-{T}" for r in R5] \
    + [f"arm-bs-{r}-plain-kmeans-k50-fix-null" for r in R5] \
    + [f"arm-sv-{r}-plain-kmeans-k500-fix" for r in ("paper", "r1", "r2")]   # dev counterpart of 20:38
prio = [n for n in dict.fromkeys(prio) if n not in started]
spec_pr = S / f"spec_reorder_sv_k{K}.py"
spec_pr.write_text("PRIO = " + repr(prio) + "\n")
print("PRIO (%d):" % len(prio), ", ".join(prio))
subprocess.run([PY, str(S / "insert_jobs.py"), str(spec_ins)] + (["--apply"] if apply else []), check=True)
if apply:
    subprocess.run([PY, str(S / "reorder_named.py"), str(spec_pr), "--apply"], check=True)
