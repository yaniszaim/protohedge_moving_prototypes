"""Fixed plain random K=50 (BS; paper, r1, r2): the 'other real states' comparator at K* (STAGE_LOG 2026-11-14 09:05)."""
import sys
from pathlib import Path

sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import v15  # noqa: E402
import post_pilot_jobs as ppj  # noqa: E402

REPS = ("paper", "r1", "r2")
banks = [v15.bank_job("bs", r, [], [50], [("random", 50)]).replace("banks-bs-%s\t" % r, "banks3-bs-%s\t" % r, 1)
         for r in REPS]
arms = [v15.Arm("bs", r, "plain", "random", 50) for r in REPS]
arm_lines = [v15.arm_job(a, "3", "banks3-bs-%s" % a.rep) for a in arms]
mech = [ppj.mech_line(a, "arm-bs-%s-%s" % (a.rep, a.arm_id)) for a in arms]

INSERTS = [
    ("detail-sv-paper", mech),                              # readouts with the other readouts (top)
    ("banks2-bs-r4", banks),                                # with the other bank jobs
    ("arm-bs-r2-plain-random-k30-mov-s0.1", arm_lines),     # right after the W4 BS block
]
