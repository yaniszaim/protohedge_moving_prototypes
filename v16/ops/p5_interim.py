"""Interim DESCRIPTIVE look at Phase 5 (BS seeds finished so far), at the user's request.
Read only: writes nothing to the V16 summary directory. Uses the same arm resolution, set (confirm2),
readout and m unit as analysis16.cmd_p5; the registered tests need all 8 seeds and are NOT applied here."""
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

V16 = Path("/Users/yaniszaim/deephedging moveable prototypes/v16")
sys.path.insert(0, str(V16))
import v16  # noqa: E402

A, S, M = v16.Arm, "confirm2", v16.M_REL
R = lambda a: v16.resolve(a)[0]
p4 = v16.read_selection("p4")
arms = {"fixed10": A("bs", "x", "plain", "kmeans", 10), "fixed30": A("bs", "x", "plain", "kmeans", 30),
        "fixed100": A("bs", "x", "plain", "kmeans", 100), "moving10": A("bs", "x", "plain", "kmeans", 10, True, 0.1),
        "moving30": A("bs", "x", "plain", "kmeans", 30, True, 0.1), "final10": R(A("bs", "x", "plain", "final", 10)),
        "final30": R(A("bs", "x", "plain", "final", 30)), "beststatic30": R(A("bs", "x", "plain", "beststatic", 30))}
if p4["teacher_free_pass"]:
    arms.update(tfmoving30=A("bs", "x", "plain", "tfk", 30, True, 0.1), tfown30=A("bs", "x", "plain", "tfown", 30))
reps = list(v16.C2)
print("teacher_free_pass:", p4["teacher_free_pass"], "| reps:", reps)

print("\n-- within 0.4% of DH on confirm2 (seeds available) --")
for t, a in arms.items():
    g = {r: x["rel_gap"] for r in reps if (x := v16.arm_row(replace(a, rep=r), S)) is not None}
    if g:
        print("  %-13s %-26s n=%d  mean %+.3f%%  within: %d/%d  by seed %s" % (
            t, a.arm_id, len(g), 100 * np.mean(list(g.values())), sum(v >= -M for v in g.values()), len(g),
            " ".join("%s:%+.2f%%" % (r, 100 * v) for r, v in g.items())))


def diff(a, b, readout="sets"):
    d, dh = {}, []
    for r in reps:
        ra, rb = v16.arm_row(replace(arms[a], rep=r), S, readout), v16.arm_row(replace(arms[b], rep=r), S, readout)
        if ra is None or rb is None:
            continue
        d[r] = ra["ph"] - rb["ph"]
        dh.append(abs(ra["dh"]))
    if len(d) < 2:
        return None
    m_abs = M * float(np.mean(dh))
    st = v16.stats(d, m_abs)
    st["by_seed_m"] = {r: v / m_abs for r, v in d.items()}
    st["n"] = len(d)
    st["m_abs"] = m_abs
    return st


print("\n-- paired differences, in m (= 0.4% of |U_DH|) --")
cmp = [("PRIMARY", "final30", "fixed30"), ("S2", "final30", "beststatic30"), ("S3", "final30", "fixed100"),
       ("S4", "moving10", "fixed100"), ("S5", "final10", "fixed10"), ("NI", "final10", "fixed100"),
       ("desc", "moving30", "fixed30"), ("desc", "moving10", "fixed10"), ("desc", "final30", "moving30"),
       ("desc", "moving30", "fixed100")]
if p4["teacher_free_pass"]:
    cmp += [("NI", "tfown30", "final30"), ("desc", "tfmoving30", "fixed30"), ("desc", "tfown30", "fixed30")]
for lab, a, b in cmp:
    st = diff(a, b)
    if st is None:
        print("  %-7s %s-%s: not enough seeds" % (lab, a, b))
        continue
    bv = diff(a, b, "sets_bestval")
    print("  %-7s %-24s n=%d  %+.2f m (lo90 %+.2f)  positive %d/%d  NI(lo90>-m): %s  | bestval %s  | by seed %s" % (
        lab, f"{a}-{b}", st["n"], st["over_m"], st["lower90_over_m"], st["n_positive"], st["n"],
        st["lower90_over_m"] > -1, "%+.2f m" % bv["over_m"] if bv else "n/a",
        " ".join("%s:%+.2f" % (r, v) for r, v in st["by_seed_m"].items())))

print("\n-- faithfulness (i)-(iii): final30 vs fixed100, random-subsample files --")
fa, fb = arms["final30"].arm_id, arms["fixed100"].arm_id
for tag, metric in (("i", "x1c_self_err_over_s"), ("ii", "frac_labels_outside_dh_range"), ("iii", "x1a_top3_err_over_s")):
    va, vb, rr = [], [], []
    for r in reps:
        pa = v16.ROOT / "bs" / r / "faithful" / f"{fa}_rand.json"
        pb = v16.ROOT / "bs" / r / "faithful" / f"{fb}_rand.json"
        if pa.exists() and pb.exists():
            va.append(json.load(open(pa))[metric]); vb.append(json.load(open(pb))[metric]); rr.append(r)
    if va:
        print("  (%s) %-30s final30 lower in %d/%d  means %.4f vs %.4f  seeds %s" % (
            tag, metric, sum(x < y for x, y in zip(va, vb)), len(va), np.mean(va), np.mean(vb), rr))
