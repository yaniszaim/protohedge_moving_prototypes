"""Re-run the readouts written before the M3 fields existed (STAGE_LOG 2026-11-14 14:20), with --force;
diagnose-arm keeps the previous files as mechanism_prev-<time>.json / prototypes_prev-<time>.npz.
Moving BS arms first (paper/r1, K=30/50, s=0.1/1), then the fixed twins (K=10/30/50 x3, random K=30 paper/r1)."""
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402

arms = [v15.Arm("bs", rep, "plain", "kmeans", k, True, s) for k in (30, 50) for s in (0.1, 1.0) for rep in ("paper", "r1")]
arms += [v15.Arm("bs", rep, "plain", "kmeans", k) for k in (10, 30, 50) for rep in ("paper", "r1", "r2")]
arms += [v15.Arm("bs", rep, "plain", "random", 30) for rep in ("paper", "r1")]

lines = []
for a in arms:
    cmd = v15._cmd("diagnose-arm", env=a.env, rep=a.rep, layer=a.layer, placement=a.placement, k=a.k,
                   moving=a.moving, step=(f"{a.step:g}" if a.moving else None), null=False, fresh=False) + " --force"
    lines.append("\t".join([f"mech3-{a.env}-{a.rep}-{a.arm_id}", "-", cmd]))
INSERTS = [("detail-sv-paper", lines)]
