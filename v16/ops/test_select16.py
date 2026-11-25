"""Unit test of v16 selection rules on fabricated rows in a scratch root (real V15 rows are read where the
rule uses V15 arms). Checks: pak lambda choice, p1 variant rule + tie + gate S, p2static, p4."""
import json
import shutil
import sys
import types
from pathlib import Path

sys.path.insert(0, "/Users/yaniszaim/deephedging moveable prototypes/v16")
import v16  # noqa: E402

T = Path("/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/v16_selecttest")
if T.exists():
    shutil.rmtree(T)
v16.ROOT = T


def fake_eval(arm, rel_gap, dh=-0.0902, set_name="dev"):
    d = T / arm.env / arm.rep / "arms" / arm.arm_id
    d.mkdir(parents=True, exist_ok=True)
    ph = dh + rel_gap * abs(dh)
    s = {"ph": {"mean_utility": ph}, "dh": {"mean_utility": dh}, "rel_gap": rel_gap,
         "ph_minus_dh": {"mean_utility_diff": ph - dh}}
    json.dump({"sets": {set_name: s}}, open(d / "eval.json", "w"))


def run(what, env=None):
    v16.cmd_select(types.SimpleNamespace(what=what, env=env))
    name = f"pak_{env}" if what == "pak" else what
    return json.load(open(T / "summary" / f"select_{name}.json"))


# --- pak: lambda 2 best at bs:10, 0.5 at bs:30, tie 1 vs 2 at bs:50 -> closest to 1
import pickle, numpy as np
for k, reps, g in ((10, v16.COST_BASE, {0.5: -0.10, 1.0: -0.08, 2.0: -0.05}),
                   (30, v16.COST_BASE, {0.5: -0.01, 1.0: -0.02, 2.0: -0.03}),
                   (50, v16.DEV_REPS, {0.5: -0.02, 1.0: -0.01, 2.0: -0.01})):
    for rep in reps:
        for lam, val in g.items():
            p = T / "bs" / rep / "diagnostics" / f"pak{lam:g}_k{k}.json"
            p.parent.mkdir(parents=True, exist_ok=True)
            json.dump({"distill_gap_rel_dev": val}, open(p, "w"))
            v16.save_pickle(v16.bank_file("bs", rep, f"pak{lam:g}", k), {"prototypes": np.zeros((k, 3)), "lambda": lam})
s = run("pak", "bs")
assert s["choice"]["bs:10"]["lambda"] == 2.0 and s["choice"]["bs:30"]["lambda"] == 0.5 and s["choice"]["bs:50"]["lambda"] == 1.0, s
assert pickle.load(open(v16.bank_file("bs", "paper", "pak", 10), "rb"))["lambda"] == 2.0
print("pak ok")

# --- p1: V15 (std,unw) rows are real; fabricate ls/fw variants
gaps = {("ls", "unw"): (-0.020, -0.012), ("std", "fw"): (-0.030, -0.009), ("ls", "fw"): (-0.030, -0.0091)}
for (init, metric), (gfix, gmov) in gaps.items():
    for i, rep in enumerate(v16.DEV_REPS):
        fake_eval(v16.Arm("sv", rep, "plain", "kmeans", 50, False, 1.0, init, metric), gfix + 0.001 * i)
        fake_eval(v16.Arm("sv", rep, "plain", "kmeans", 50, True, 0.1, init, metric), gmov + 0.0005 * i)
s = run("p1")
print({c: (v["primary_met"], round(v["moving_mean_rel_gap_dev"], 5)) for c, v in s["candidates"].items()}, s["init"], s["metric"], s["gate_s"])
assert (s["init"], s["metric"]) == ("std", "fw"), "tie within 0.1 m between std,fw and ls,fw -> simpler std,fw"
assert s["gate_s"] is True
print("p1 ok")

# --- p2static (uses p1 = std,fw for SV)
for key, reps in {"bs:30": v16.COST_BASE, "bs:50": v16.DEV_REPS, "sv:50": v16.DEV_REPS, "bs:10": v16.COST_BASE,
                  "sv:100": v16.COST_BASE}.items():
    env, k = key.split(":")
    v = ("std", "fw") if env == "sv" else ("std", "unw")
    for rep in reps:
        fake_eval(v16.Arm(env, rep, "plain", "pak", int(k), False, 1.0, *v), -0.010)
        fake_eval(v16.Arm(env, rep, "plain", "kcenter", int(k), False, 1.0, *v), -0.005 if key == "bs:30" else -0.010)
s = run("p2static")
assert s["choice"]["bs:30"] == "kcenter" and s["choice"]["bs:50"] == "pak", s["choice"]
print("p2static ok")

# --- p4: own non-inferior to snapw (V15 rows real) -> fabricate own = snapw value; tfown much worse
for k, reps in ((30, v16.COST_BASE), (50, v16.DEV_REPS)):
    for rep in reps:
        sw = v16.arm_row(v16.Arm("bs", rep, "plain", "snapw", k), "dev")
        fake_eval(v16.Arm("bs", rep, "plain", "own", k), sw["rel_gap"], dh=sw["dh"])
        fake_eval(v16.Arm("bs", rep, "plain", "tfown", k), sw["rel_gap"] - 0.05, dh=sw["dh"])
s = run("p4")
assert s["own_pass"] is True and s["teacher_free_pass"] is False and s["final"]["bs"] == "own", s
print("p4 ok")

# --- resolve()
a, note = v16.resolve(v16.Arm("sv", "c1", "plain", "kmeans", 50, True, 0.1, "auto", "auto"))
assert (a.init, a.metric) == ("std", "fw"), a
a, note = v16.resolve(v16.Arm("bs", "c9", "plain", "final", 30))
assert a.placement == "own"
a, note = v16.resolve(v16.Arm("bs", "c9", "plain", "tfown", 30))
assert a is None
a, note = v16.resolve(v16.Arm("bs", "paper", "plain", "beststatic", 30, True, 0.1))
assert a.placement == "kcenter" and a.moving
print("resolve ok")
print("ALL SELECTION TESTS PASSED")
