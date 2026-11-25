"""Stage 4 snapw blocks (STAGE_LOG 2026-11-16 00:29 rule), to be applied only after SRW is decided:
  SNAPW_WORLDS=sv     -> SV: snapbank4-sv-cN-k50 (new) after the SV moving K=50 arm, then the snapw arm
  SNAPW_WORLDS=sv,bs  -> also BS: the snapw arm after arm-bs-cN-plain-snap-k50-fix (reuses snapbank4-bs-cN-k50)
Lines use the same helpers and format as `v15.py jobs --stage 4 --snap`."""
import os
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402
from v15 import Arm, arm_job, _cmd  # noqa: E402

worlds = [w for w in os.environ.get("SNAPW_WORLDS", "").split(",") if w]
assert set(worlds) <= {"sv", "bs"} and (not worlds or "sv" in worlds), "rule: BS only together with SV"
K, STEP = 50, "0.1"
INSERTS = []
for i in range(1, 9):
    rep = f"c{i}"
    if "sv" in worlds:
        mv_job = f"arm-sv-{rep}-" + Arm("sv", rep, "plain", "kmeans", K, True, 0.1).arm_id
        sb = f"snapbank4-sv-{rep}-k{K}"
        bank = "\t".join([sb, mv_job, " && ".join([
            _cmd("extract-snap", env="sv", rep=rep, k=K, step=STEP),
            _cmd("diagnose", env="sv", rep=rep, placement="snap", k=K)])])
        INSERTS.append((mv_job, [bank, arm_job(Arm("sv", rep, "plain", "snapw", K), "4", sb)]))
    if "bs" in worlds:
        INSERTS.append((f"arm-bs-{rep}-plain-snap-k{K}-fix",
                        [arm_job(Arm("bs", rep, "plain", "snapw", K), "4", f"snapbank4-bs-{rep}-k{K}")]))
