"""Summarize the ProtoHedge reproduction and check the PROTOCOL.md criteria.

Reads every ``evaluation/evaluation*.json`` under the profile and writes
``summary/reproduction_rows.csv``, ``summary/reproduction_summary.json`` and a
plain-text table to stdout.  Missing replicates are listed, never imputed.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import repro  # noqa: E402

ARMS = {"ph": "evaluation.json", "ph_weighted": "evaluation_ph_weighted.json",
        "ph_plain": "evaluation_ph_plain.json"}
ARM_ENVS = {"ph_plain": ("bs",)}      # the plain-distance layer is the paper's BS layer only
NOTEBOOK_UNHEDGED = {"bs": -0.10387, "sv": -0.12462}


def t_interval(x, conf=0.95):
    from scipy import stats
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return (float("nan"), float("nan"))
    m, se = x.mean(), x.std(ddof=1) / np.sqrt(n)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * se
    return (float(m - h), float(m + h))


def load_rows(root: Path):
    rows, missing = [], []
    for env in ("bs", "sv"):
        for rep in repro.REPLICATES:
            for arm, fname in ARMS.items():
                if env not in ARM_ENVS.get(arm, ("bs", "sv")):
                    continue
                p = root / env / rep / "evaluation" / fname
                if not p.exists():
                    missing.append(f"{env}/{rep}/{arm}")
                    continue
                ev = json.load(open(p))
                meta_path = root / env / rep / arm / "metadata.json"
                meta = json.load(open(meta_path)) if meta_path.exists() else {}
                dh_meta = json.load(open(root / env / rep / "dh" / "metadata.json"))
                for name, s in ev["sets"].items():
                    dh, ph, pair = s["dh"], s["ph"], s["ph_minus_dh"]
                    rows.append(dict(
                        env=env, rep=rep, arm=arm, set=name, n=s["samples"],
                        unhedged_cvar50=s["unhedged_cvar50"],
                        dh_utility0=dh["mean_utility0"], ph_utility0=ph["mean_utility0"],
                        dh=dh["mean_utility"], ph=ph["mean_utility"],
                        dh_vs_unhedged=dh["mean_utility"] - dh["mean_utility0"],
                        ph_vs_unhedged=ph["mean_utility"] - ph["mean_utility0"],
                        gap=pair["mean_utility_diff"], gap_se=pair["mean_utility_diff_se"],
                        rel_gap=pair["mean_utility_diff"] / abs(dh["mean_utility"]),
                        cvar50_dh=dh["cvar50_gains"], cvar50_ph=ph["cvar50_gains"],
                        cvar50_gap=pair["cvar50_diff"], cvar50_gap_se=pair["cvar50_diff_se"],
                        cvar05_dh=dh["cvar05_gains"], cvar05_ph=ph["cvar05_gains"],
                        cost_dh=dh["mean_cost"], cost_ph=ph["mean_cost"],
                        dh_best_epoch=dh_meta.get("best_epoch"), ph_best_epoch=meta.get("best_epoch"),
                        dh_minutes=dh_meta.get("train_seconds", float("nan")) / 60,
                        ph_minutes=meta.get("train_seconds", float("nan")) / 60,
                        bs_delta_cvar50=s.get("bs_delta_cvar50"),
                        authors_bs_bar_on_payoff=s.get("authors_bs_bar_on_payoff"),
                    ))
    return rows, missing


def criteria(rows, root: Path):
    out = {}
    for env in ("bs", "sv"):
        paper = repro.PAPER_TABLE2[env]
        for arm in ARMS:
            sub_p = [r for r in rows if r["env"] == env and r["arm"] == arm and r["set"] == "paper_test"]
            sub_l = [r for r in rows if r["env"] == env and r["arm"] == arm and r["set"] == "large_test"]
            if not sub_p:
                continue
            key = f"{env}/{arm}"
            res = {"replicates": [r["rep"] for r in sub_p]}
            paper_rep = [r for r in sub_p if r["rep"] == "paper"]
            # R0
            res["R0_unhedged_paper_test"] = [round(r["unhedged_cvar50"], 6) for r in sub_p[:1]]
            res["R0_pass"] = bool(abs(sub_p[0]["unhedged_cvar50"] - NOTEBOOK_UNHEDGED[env]) < 1e-4)
            # R1
            dvu = np.array([r["dh_vs_unhedged"] for r in sub_p])
            res["R1_dh_vs_unhedged_paper_rep"] = paper_rep[0]["dh_vs_unhedged"] if paper_rep else None
            res["R1_dh_vs_unhedged_mean"] = float(dvu.mean())
            res["R1_paper_value"] = paper["dh_vs_unhedged"]
            ok_rep = paper_rep and abs(paper_rep[0]["dh_vs_unhedged"] / paper["dh_vs_unhedged"] - 1) <= 0.05
            ok_mean = abs(dvu.mean() / paper["dh_vs_unhedged"] - 1) <= 0.05
            res["R1_pass"] = bool(ok_rep and ok_mean)
            # R2
            if sub_l:
                rel = np.array([r["rel_gap"] for r in sub_l])
                gaps_l = np.array([r["gap"] for r in sub_l])
                res["R2_large_rel_gap_mean"] = float(rel.mean())
                res["R2_large_gap_mean"] = float(gaps_l.mean())
                res["R2_large_gap_ci95"] = t_interval(gaps_l)
                res["R2_large_gap_by_rep"] = {r["rep"]: r["gap"] for r in sub_l}
            if paper_rep:
                g, se = paper_rep[0]["gap"], paper_rep[0]["gap_se"]
                res["R2_paper_rep_gap"] = g
                res["R2_paper_rep_gap_se"] = se
                res["R2_paper_rep_within_2se_of_paper"] = bool(abs(g - paper["ph_vs_dh"]) <= 2 * se)
            res["R2_paper_value"] = paper["ph_vs_dh"]
            c1 = sub_l and res["R2_large_rel_gap_mean"] >= -0.005
            c2 = res.get("R2_paper_rep_within_2se_of_paper", False)
            if sub_l and res["R2_large_rel_gap_mean"] < -0.01:
                verdict = "not confirmed"
            elif c1 and c2:
                verdict = "confirmed"
            else:
                verdict = "partially confirmed"
            res["R2_verdict"] = verdict
            # R3
            if len(sub_l) > 1:
                res["R3_sd_dh_large"] = float(np.std([r["dh"] for r in sub_l], ddof=1))
                res["R3_sd_ph_large"] = float(np.std([r["ph"] for r in sub_l], ddof=1))
                res["R3_sd_gap_large"] = float(np.std([r["gap"] for r in sub_l], ddof=1))
            out[key] = res
    # R4 (BS row)
    p = root / "bs" / "paper" / "evaluation" / "evaluation.json"
    if p.exists():
        ev = json.load(open(p))
        out["R4_bs_row"] = {
            "paper_BS_value_implied": -0.0516349,
            "authors_bar_recomputed_training_world": ev.get("authors_bs_bar_training_world"),
            "bs_delta_hedge_cvar50_training_world": ev.get("bs_delta_cvar50_training_world"),
            "bs_delta_hedge_cvar50_paper_test": ev["sets"]["paper_test"].get("bs_delta_cvar50"),
            "authors_bar_paper_test": ev["sets"]["paper_test"].get("authors_bs_bar_on_payoff"),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="paper800")
    args = p.parse_args(argv)
    root = repro.profile_root(args.profile)
    rows, missing = load_rows(root)
    outdir = root / "summary"
    outdir.mkdir(parents=True, exist_ok=True)
    if rows:
        with open(outdir / "reproduction_rows.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    crit = criteria(rows, root)
    repro.write_json(outdir / "reproduction_summary.json", {"criteria": crit, "missing": missing})
    print("missing:", missing)
    for r in rows:
        print("%s %-11s %-5s %-10s unh %.5f DH %.5f PH %.5f gap %+.5f (se %.5f, %+.2f%%) CVaR50 gap %+.5f  ep %s/%s" % (
            r["env"], r["arm"], r["rep"], r["set"], r["dh_utility0"], r["dh"], r["ph"], r["gap"], r["gap_se"],
            100 * r["rel_gap"], r["cvar50_gap"], r["dh_best_epoch"], r["ph_best_epoch"]))
    print(json.dumps(crit, indent=1, default=float))


if __name__ == "__main__":
    main()
