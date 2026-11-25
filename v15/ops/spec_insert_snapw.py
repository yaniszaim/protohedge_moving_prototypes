"""Warm-start snap-and-refit (STAGE_LOG 2026-11-16 00:29): smoke test on the scratch root, then the 10
development snapw fits (SV paper-r4, then BS paper-r4) ahead of the Stage 4 lines, and their readouts."""
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402
from v15 import Arm, arm_job, _cmd  # noqa: E402

R = "/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/v15_confirm_smoke"
P = f'cd "{v15.HERE}" && {v15.PY} v15.py '
T = f" --samples 300 --root '{R}'"
smoke_steps = [
    "train --stage 4 --env bs --rep c1 --layer plain --placement snapw --k 10 --epochs 2",
    "evaluate --env bs --rep c1 --layer plain --placement snapw --k 10",
    "diagnose-arm --env bs --rep c1 --layer plain --placement snapw --k 10",
    "snapfit --set confirm_smoke --step 0.1",
]
smoke = "\t".join(["smoke-snapw", "-", " && ".join(P + s + T for s in smoke_steps)])
arms, mech = [], []
for env in ("sv", "bs"):
    for r in ["paper", "r1", "r2", "r3", "r4"]:
        a = Arm(env, r, "plain", "snapw", 50)
        arms.append(arm_job(a, "3", f"smoke-snapw,snapbank-{env}-{r}-k50"))
        mech.append("\t".join([f"mech-{env}-{r}-{a.arm_id}", f"arm-{env}-{r}-{a.arm_id}",
                               _cmd("diagnose-arm", env=env, rep=r, layer="plain", placement="snapw", k=50)]))
INSERTS = [("arm-bs-r2-plain-random-k30-fix", [smoke] + arms),
           ("mech-sv-r4-plain-snap-k50-fix", mech)]
