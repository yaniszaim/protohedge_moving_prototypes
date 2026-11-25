"""Warm-start snap-refit across the K sweep (STAGE_LOG 2026-11-16 03:5x), alongside the cold arms of
2026-11-15 12:01 and the BS K=30 cold arms of 00:14: each snapw arm right after its cold snap arm, on the
same snap bank job; readouts after the K=50 snapw readouts."""
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402
from v15 import Arm, arm_job, _cmd  # noqa: E402

BLOCKS = [("bs", 10), ("bs", 30), ("bs", 100), ("sv", 100), ("sv", 250), ("sv", 500)]
INSERTS, mech = [], []
for env, k in BLOCKS:
    for r in ["paper", "r1", "r2"]:
        a = Arm(env, r, "plain", "snapw", k)
        INSERTS.append((f"arm-{env}-{r}-plain-snap-k{k}-fix", [arm_job(a, "3", f"snapbank-{env}-{r}-k{k}")]))
        mech.append("\t".join([f"mech-{env}-{r}-{a.arm_id}", f"arm-{env}-{r}-{a.arm_id}",
                               _cmd("diagnose-arm", env=env, rep=r, layer="plain", placement="snapw", k=k)]))
INSERTS.append(("mech-bs-r4-plain-snapw-k50-fix", mech))
