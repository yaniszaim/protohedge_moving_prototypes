"""Snap-and-refit arm (STAGE_LOG 2026-11-15 00:14): smoke test first (scratch root), then the 13
development snap banks and fixed snap arms after the SV moving K=50 arms, and their readouts."""
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402
from v15 import Arm, arm_job, _cmd  # noqa: E402

R = "/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/v15_confirm_smoke"
P = f'cd "{v15.HERE}" && {v15.PY} v15.py '
T = f" --samples 300 --root '{R}'"
smoke_steps = [
    "extract-snap --env bs --rep c1 --k 10 --step 0.1",
    "diagnose --env bs --rep c1 --placement snap --k 10",
    "train --stage 4 --env bs --rep c1 --layer plain --placement snap --k 10 --epochs 2",
    "evaluate --env bs --rep c1 --layer plain --placement snap --k 10",
    "diagnose-arm --env bs --rep c1 --layer plain --placement snap --k 10",
    "snapfit --set confirm_smoke --step 0.1",
]
smoke = "\t".join(["smoke-snap", "-", " && ".join(P + s + T for s in smoke_steps)])

BLOCKS = [("bs", 50, ["paper", "r1", "r2", "r3", "r4"]), ("bs", 30, ["paper", "r1", "r2"]),
          ("sv", 50, ["paper", "r1", "r2", "r3", "r4"])]
banks, arms, mech = [], [], []
for env, k, reps in BLOCKS:
    for r in reps:
        mv_job = f"arm-{env}-{r}-" + Arm(env, r, "plain", "kmeans", k, True, 0.1).arm_id
        sb = f"snapbank-{env}-{r}-k{k}"
        banks.append("\t".join([sb, f"{mv_job},smoke-snap", " && ".join([
            _cmd("extract-snap", env=env, rep=r, k=k, step="0.1"),
            _cmd("diagnose", env=env, rep=r, placement="snap", k=k)])]))
        a = Arm(env, r, "plain", "snap", k)
        arms.append(arm_job(a, "3", sb))
        mech.append("\t".join([f"mech-{env}-{r}-{a.arm_id}", f"arm-{env}-{r}-{a.arm_id}",
                               _cmd("diagnose-arm", env=env, rep=r, layer="plain", placement="snap", k=k)]))
# banks interleaved before their arms, block by block
body = []
for b, a in zip(banks, arms):
    body += [b, a]
INSERTS = [("arm-bs-r2-plain-kmeans-k30-mov-s0.1", [smoke]),
           ("mech-sv-r2-plain-random-k50-fix", mech),
           ("arm-sv-r4-plain-kmeans-k50-mov-s0.1", body)]
