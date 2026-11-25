"""Smoke test of the Stage 4 code path (confirmation replicate c1) on a scratch root: train-dh, extract
(k-means and random), train fixed and moving, evaluate both, gate2 on the confirmation set. 300 paths,
2 epochs; nothing is written under the real results tree."""
import sys
sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v15")
import v15  # noqa: E402

R = "/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/v15_confirm_smoke"
P = f'cd "{v15.HERE}" && {v15.PY} v15.py '
T = f" --samples 300 --root '{R}'"
steps = [
    "train-dh --env bs --rep c1 --epochs 2",
    "extract --env bs --rep c1 --placement kmeans --ks 10,20",
    "extract --env bs --rep c1 --placement random --ks 10",
    "train --stage 4 --env bs --rep c1 --layer plain --placement kmeans --k 10 --epochs 2",
    "train --stage 4 --env bs --rep c1 --layer plain --placement kmeans --k 10 --moving --step 0.1 --epochs 2",
    "evaluate --env bs --rep c1 --layer plain --placement kmeans --k 10",
    "evaluate --env bs --rep c1 --layer plain --placement kmeans --k 10 --moving --step 0.1",
    "gate2 --set confirm_smoke --kstar bs:10 --step 0.1",
]
cmd = " && ".join(P + s + T for s in steps)
INSERTS = [("mech3-bs-r1-plain-random-k30-fix", ["\t".join(["smoke-confirm-c1", "-", cmd])])]
