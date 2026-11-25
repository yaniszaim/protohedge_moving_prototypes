"""Re-run the four pilot readouts with --force so that label_vs_policy comes from the same code as every
other arm (STAGE_LOG 2026-11-14 09:05); the earlier files are kept as mechanism_v1.json / prototypes_v1.npz."""
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402

lines = []
for rep in ("paper", "r1"):
    for s in ("1", "0.1"):
        a = v15.Arm("bs", rep, "plain", "kmeans", 50, True, float(s))
        cmd = v15._cmd("diagnose-arm", env="bs", rep=rep, layer="plain", placement="kmeans", k=50,
                       moving=True, step=s, null=False, fresh=False) + " --force"
        lines.append("\t".join([f"mech2-bs-{rep}-{a.arm_id}", "-", cmd]))
INSERTS = [("detail-sv-paper", lines)]
