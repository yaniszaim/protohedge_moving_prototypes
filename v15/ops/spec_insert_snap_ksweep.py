"""Snap-and-refit across the K sweep (STAGE_LOG 2026-11-15, registered before any of its moving arms
exist): for every Stage 3 moving plain k-means s=0.1 condition not yet covered (BS K=10, 100;
SV K=100, 250, 500; replicates paper, r1, r2), a snap bank right after its moving arm, then the fixed
snap arm; the diagnose-arm readouts go after the existing snap readouts."""
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402
from v15 import Arm, arm_job, _cmd  # noqa: E402

BLOCKS = [("bs", 10), ("bs", 100), ("sv", 100), ("sv", 250), ("sv", 500)]
REPS = ["paper", "r1", "r2"]
INSERTS, mech = [], []
for env, k in BLOCKS:
    for r in REPS:
        mv_job = f"arm-{env}-{r}-" + Arm(env, r, "plain", "kmeans", k, True, 0.1).arm_id
        sb = f"snapbank-{env}-{r}-k{k}"
        bank = "\t".join([sb, mv_job, " && ".join([
            _cmd("extract-snap", env=env, rep=r, k=k, step="0.1"),
            _cmd("diagnose", env=env, rep=r, placement="snap", k=k)])])
        a = Arm(env, r, "plain", "snap", k)
        INSERTS.append((mv_job, [bank, arm_job(a, "3", sb)]))
        mech.append("\t".join([f"mech-{env}-{r}-{a.arm_id}", f"arm-{env}-{r}-{a.arm_id}",
                               _cmd("diagnose-arm", env=env, rep=r, layer="plain", placement="snap", k=k)]))
INSERTS.append(("mech-sv-r4-plain-snap-k50-fix", mech))
