"""Data behind Figs. 1 and 2 of paper/moving_protohedge_draft.tex (read-only; nothing is trained).

    /opt/anaconda3/envs/ph_tf213/bin/python paper/figdata/make_figdata.py

Writes paper/figdata/figdata.json and prints the pgfplots coordinates pasted into the .tex.

Fig. 1 (mechanism): Confirmation II replicate c9, Black-Scholes, K = 30.
  start     = k-means bank          bs/c9/faithful/plain-kmeans-k30-fix_rand.npz
  moved     = after joint training  bs/c9/faithful/plain-kmeans-k30-mov-s0.1_rand.npz
  projected = final model           bs/c9/faithful/plain-own-k30-fix_rand.npz (own-state pool, warm refit)
  All three files hold the prototypes in the same order, in standardized units, with the scaler used to
  map them back. State coordinates: [holding before the trade, spot, time to maturity in years]; the
  simulator uses 0.02 years per weekly step, so weeks = 50 * years.
  The gray lines are the 20 trading dates; each spans the 1st-99th percentile of the visited spot at
  that date on the replicate's 10,000 training paths (rebuilt from its seed with v16.make_worlds).
  Highlighted: A = the prototype whose projection distance is closest to the median; B = the prototype
  with the largest projection distance.

Fig. 2 (results): per-replicate gap to DH on the Confirmation II test paths, from each arm's eval.json
  (sets.confirm2.rel_gap), for the arms named in summary/p5_confirm.json, plus one registered budget
  control from v16/e23.py (STAGE_LOG 2026-11-23 08:42): fixed K=100 trained for 1,600 epochs
  (plain-kmcont-k100-fix), on the same replicates and test paths.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
RUNS = REPO / ".deephedging_real_runs" / "v16"
OUT = Path(__file__).resolve().parent / "figdata.json"
REP = "c9"
ARMS_FIG1 = {"start": "plain-kmeans-k30-fix", "moved": "plain-kmeans-k30-mov-s0.1", "projected": "plain-own-k30-fix"}
FIG2 = {"bs": ["fixed30", "beststatic30", "fixed100", "moving30", "final30"],
        "sv": ["fixed50", "beststatic50", "fixed500", "moving50", "final50", "mlp100"]}
FIG2_CONTROLS = {"bs": {"fixed100_1600ep": "plain-kmcont-k100-fix"}}   # e23.py budget control (cont)


def load_bank(arm: str):
    z = np.load(RUNS / "bs" / REP / "faithful" / f"{arm}_rand.npz")
    P = z["prototypes"].astype(float)
    return P, P * z["scaler_scale"] + z["scaler_mean"], z["labels"][:, 0].astype(float)


def own_trade(P, b):
    """The policy's trade at each prototype's own state: Eq. (1) evaluated at x = p_k."""
    d2 = ((P[:, None, :] - P[None, :, :]) ** 2).sum(2)
    w = np.exp(-d2)
    return (w / w.sum(1, keepdims=True)) @ b


def visited_spot_bands():
    sys.path[:0] = [str(REPO), str(REPO / "v16"), str(REPO / "v15"), str(REPO / "protohedge_repro")]
    import v16
    v16.register_rep(REP)
    world, *_ = v16.make_worlds("bs", REP, None)
    f = world.data.features.per_step
    spot, tl = np.asarray(f.price).reshape(-1), np.asarray(f.time_left).reshape(-1)
    weeks = np.rint(50 * tl).astype(int)
    return {int(w): [float(np.quantile(spot[weeks == w], 0.01)), float(np.quantile(spot[weeks == w], 0.99))]
            for w in sorted(set(weeks))}


def main():
    std, nat, lab = {}, {}, {}
    for k, arm in ARMS_FIG1.items():
        std[k], nat[k], lab[k] = load_bank(arm)
    move = np.linalg.norm(std["moved"] - std["start"], axis=1)
    proj = np.linalg.norm(std["projected"] - std["moved"], axis=1)
    a = int(np.argmin(np.abs(proj - np.median(proj))))
    b = int(np.argmax(proj))
    trade = own_trade(std["projected"], lab["projected"])
    fig1 = {"replicate": REP, "K": 30, "coords": "holding, spot, weeks to maturity",
            "move_median": float(np.median(move)), "proj_median": float(np.median(proj)),
            "proj_max": float(proj.max()), "n_unique_projected": int(len(np.unique(std["projected"], axis=0))),
            "A": a, "B": b, "A_proj": float(proj[a]),
            "A_attached_trade": float(lab["projected"][a]), "A_policy_trade": float(trade[a]),
            "stages": {k: [[float(v[0]), float(v[1]), float(50 * v[2])] for v in nat[k]] for k in nat}}
    try:
        fig1["visited_spot_by_week"] = visited_spot_bands()
    except Exception as e:                      # the figure falls back to a fixed spot range
        fig1["visited_spot_by_week"] = None
        print("visited states not rebuilt:", e)

    summ = json.load(open(RUNS / "summary" / "p5_confirm.json"))
    fig2 = {}
    for env, tags in FIG2.items():
        fig2[env] = {}
        for t in tags:
            arm = summ["arms"][env][t]
            g = [json.load(open(RUNS / env / r / "arms" / arm / "eval.json"))["sets"]["confirm2"]["rel_gap"]
                 for r in summ["reps"]]
            fig2[env][t] = {"arm": arm, "by_rep_pct": [100 * x for x in g], "mean_pct": 100 * float(np.mean(g)),
                            "within_0.4pct": int(sum(x >= -0.004 for x in g))}
        for t, arm in FIG2_CONTROLS.get(env, {}).items():
            g = [json.load(open(RUNS / env / r / "arms" / arm / "eval.json"))["sets"]["confirm2"]["rel_gap"]
                 for r in summ["reps"]]
            fig2[env][t] = {"arm": arm, "by_rep_pct": [100 * x for x in g], "mean_pct": 100 * float(np.mean(g)),
                            "within_0.4pct": int(sum(x >= -0.004 for x in g))}
    json.dump({"fig1": fig1, "fig2": fig2, "reps": summ["reps"]}, open(OUT, "w"), indent=1)

    # pgfplots coordinates
    for k in ("start", "moved", "projected"):
        s = fig1["stages"][k]
        print(f"% Fig1 {k} (spot, weeks):", " ".join("(%.4f,%.3f)" % (v[1], v[2]) for v in s))
        print(f"% Fig1 {k} (spot, holding):", " ".join("(%.4f,%.4f)" % (v[1], v[0]) for v in s))
    print("%% Fig1 A=%d (proj %.3f, median %.3f) B=%d (proj %.3f); A trade %.3f, policy %.3f; move median %.2f; unique %d"
          % (a, proj[a], np.median(proj), b, proj[b], lab["projected"][a], trade[a], np.median(move),
             fig1["n_unique_projected"]))
    if fig1["visited_spot_by_week"]:
        print("% Fig1 bands:", " ".join("%d:[%.3f,%.3f]" % (w, *v) for w, v in fig1["visited_spot_by_week"].items()))
    for env, d in fig2.items():
        for t, v in d.items():
            print(f"% Fig2 {env} {t} mean {v['mean_pct']:+.2f} within {v['within_0.4pct']}/8:",
                  " ".join("%.3f" % x for x in v["by_rep_pct"]))


if __name__ == "__main__":
    main()
