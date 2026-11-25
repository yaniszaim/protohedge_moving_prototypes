"""SV fixed plain random K=50, replicates paper, r1, r2 (STAGE_LOG 2026-11-15, fixed random K* comparator):
bank (extract + diagnose), the fixed arm (train + evaluate) and its diagnose-arm readout."""
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402
from v15 import Arm, arm_job, _cmd  # noqa: E402

REPS = ["paper", "r1", "r2"]
banks = ["\t".join([f"banks3-sv-{r}", "-", " && ".join([
    _cmd("extract", env="sv", rep=r, placement="random", ks="50"),
    _cmd("diagnose", env="sv", rep=r, placement="random", k=50)])]) for r in REPS]
arms = [arm_job(Arm("sv", r, "plain", "random", 50), "3", f"banks3-sv-{r}") for r in REPS]
mech = ["\t".join([f"mech-sv-{r}-plain-random-k50-fix", f"arm-sv-{r}-plain-random-k50-fix",
                   _cmd("diagnose-arm", env="sv", rep=r, layer="plain", placement="random", k=50)]) for r in REPS]
INSERTS = [("mech-sv-r2-plain-random-k100-mov-s0.1", mech),
           ("arm-bs-r2-plain-random-k50-fix", banks + arms)]
