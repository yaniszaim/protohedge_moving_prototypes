"""V16 audits and registered analyses (read only; writes summary/ JSON and prints tables).

    python analysis16.py audit          queue failures, NaNs, seed separation, warm-start/LS checks, stalls,
                                        overfitting (train - test against DH's), best-validation readout
    python analysis16.py p0             Phase 0.3: faithfulness on c1-c8 (registered predictions i-v)
    python analysis16.py p1|p2|p3|p4    phase readouts (registered rules are applied by v16.py select)
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v16  # noqa: E402

ROOT = v16.ROOT
Q = ROOT / "queue"
M_REL = v16.M_REL


def last_status():
    last, times = {}, {}
    for line in (Q / "status.txt").read_text().splitlines() if (Q / "status.txt").exists() else []:
        p = line.split()
        if len(p) >= 4 and p[2] in ("start", "done", "FAILED", "interrupted"):
            last[p[3]] = p[2]
            times.setdefault(p[3], []).append((p[0] + " " + p[1], p[2]))
    return last, times


def v16_arms():
    for ev in sorted(ROOT.glob("*/*/arms/*/eval.json")):
        d = ev.parent
        md = d / "metadata.json"
        if md.exists():
            yield d, json.load(open(ev)), json.load(open(md))


def group(rep):
    return "c1" if rep in v16.C1 else "c2" if rep in v16.C2 else rep.split("-")[0] if v16.is_cost(rep) else "dev"


def cmd_audit():
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "issues": [], "notes": []}
    last, times = last_status()
    failed = [n for n, w in last.items() if w == "FAILED"]
    out["queue"] = {"done": sum(w == "done" for w in last.values()), "FAILED": failed,
                    "running": [n for n, w in last.items() if w == "start"],
                    "interrupted_events": sum(1 for n in times for _, w in times[n] if w == "interrupted")}
    for n in failed:
        log = ROOT / "logs" / f"{n}.log"
        tail = log.read_text().splitlines()[-6:] if log.exists() else []
        out["issues"].append({"kind": "FAILED job", "job": n, "log_tail": tail})
    rows = []
    for d, ev, md in v16_arms():
        env, rep, arm_id = d.parts[-4], d.parts[-3], d.name
        rec = {"env": env, "rep": rep, "arm_id": arm_id, "group": group(rep)}
        sets = ev.get("sets", {})
        for name, s in sets.items():
            for key in ("mean_utility", "cvar50_gains"):
                if not np.isfinite(s["ph"][key]):
                    out["issues"].append({"kind": "non-finite metric", "arm": f"{env}/{rep}/{arm_id}", "set": name})
        eval_name = [k for k in sets if k not in ("train", "val")]
        if not eval_name:
            continue
        tn = eval_name[-1]                                  # test / confirm / confirm2
        seeds = {sets[k]["seed"] for k in eval_name}
        if md.get("val_seed") in seeds or md.get("world_seed") in seeds:
            out["issues"].append({"kind": "LEAKAGE: evaluation seed equals a training seed", "arm": f"{env}/{rep}/{arm_id}"})
        ws = md.get("warm_start")
        if ws and ws.get("max_abs_diff", 0) != 0:
            out["issues"].append({"kind": "warm start not exact", "arm": f"{env}/{rep}/{arm_id}"})
        ls = md.get("ls_init")
        if ls and ls.get("check", 0) > 1e-4:
            out["issues"].append({"kind": "LS labels not loaded", "arm": f"{env}/{rep}/{arm_id}", "check": ls["check"]})
        dh_abs = abs(sets[tn]["dh"]["mean_utility"])
        m = M_REL * dh_abs
        tr, te = sets.get("train"), sets[tn]
        over = None
        if tr is not None:                                   # (train - test) of PH minus that of DH, in m
            over = ((tr["ph"]["mean_utility"] - te["ph"]["mean_utility"]) -
                    (tr["dh"]["mean_utility"] - te["dh"]["mean_utility"])) / m
        bv = ev.get("sets_bestval", {}).get(tn)
        dhl = md.get("dh_best_training_loss")
        rec.update(gap_rel=te["rel_gap"], best_loss=md.get("best_training_loss"), m=m, overfit_m=over,
                   loss_minus_dh=(md["best_training_loss"] - dhl) if (dhl is not None and md.get("best_training_loss") is not None) else None,
                   bestval_minus_best_m=(bv["ph"]["mean_utility"] - te["ph"]["mean_utility"]) / m if bv else None,
                   best_epoch=md.get("best_epoch"), best_val_epoch=md.get("best_val_epoch"),
                   disp=md.get("displacement", {}).get("median_over_spacing"))
        rows.append(rec)
    by = defaultdict(list)
    for r in rows:
        by[(r["env"], r["group"], r["arm_id"])].append(r)
    flagged = []
    for key, rs in by.items():
        losses = np.array([r["best_loss"] for r in rs if r["best_loss"] is not None], float)
        if len(losses) >= 3:
            med = float(np.median(losses))
            for r in rs:
                if r["best_loss"] is not None and r["best_loss"] > med + 5 * r["m"]:
                    flagged.append(f"{r['env']}/{r['rep']}/{r['arm_id']}")
    out["stalls_flagged_raw"] = flagged          # V15's rule: best loss > condition median + 5 m (across seeds)
    flagged = []                                 # against each seed's own DH training loss (same training paths)
    for key, rs in by.items():
        x = np.array([r["loss_minus_dh"] for r in rs if r["loss_minus_dh"] is not None], float)
        if len(x) >= 3:
            med = float(np.median(x))
            flagged += [f"{r['env']}/{r['rep']}/{r['arm_id']}" for r in rs
                        if r["loss_minus_dh"] is not None and r["loss_minus_dh"] > med + 5 * r["m"]]
    out["stalls_flagged"] = flagged
    big = [f"{r['env']}/{r['rep']}/{r['arm_id']}: {r['overfit_m']:+.1f} m" for r in rows
           if r["overfit_m"] is not None and r["overfit_m"] > 2.0]
    out["overfit_over_2m"] = big
    out["n_arms_evaluated"] = len(rows)
    out["rows"] = rows
    p = ROOT / "summary" / f"audit_{time.strftime('%Y%m%d-%H%M%S')}.json"
    v16.repro.write_json(p, out)
    print("audit:", p)
    print("queue:", {k: (len(v) if isinstance(v, list) else v) for k, v in out["queue"].items()})
    print("issues: %d" % len(out["issues"]))
    for i in out["issues"][:20]:
        print("  ", {k: v for k, v in i.items() if k != "log_tail"})
        for t in i.get("log_tail", []):
            print("      |", t[:160])
    print("stalls flagged vs own DH loss (%d):" % len(flagged), flagged[:20])
    print("  (V15 raw rule, across seeds: %d)" % len(out["stalls_flagged_raw"]))
    print("overfit > 2 m beyond DH (%d):" % len(big), big[:20])
    print("arms evaluated: %d" % len(rows))


SUFFIX = ""


def _faith(env, rep, arm_id):
    p = v16.ROOT / env / rep / "faithful" / f"{arm_id}{SUFFIX}.json"
    return json.load(open(p)) if p.exists() else None


def cmd_p0():
    """Phase 0.3 registered predictions (STAGE_LOG 2026-11-19 12:50), c1-c8."""
    reps = list(v16.C1)
    preds = [("i", "x1c_self_err_over_s", "plain-snap-k30-fix", "plain-kmeans-k100-fix"),
             ("ii", "frac_labels_outside_dh_range", "plain-snap-k30-fix", "plain-kmeans-k100-fix"),
             ("iii", "x1a_top3_err_over_s", "plain-snap-k30-fix", "plain-kmeans-k100-fix"),
             ("iv", "x1c_self_err_over_s", "plain-snap-k50-fix", "plain-kmeans-k50-fix"),
             ("v", "frac_labels_outside_dh_range", "plain-snap-k50-fix", "plain-kmeans-k50-fix")]
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "predictions": {}, "tables": {}}
    for tag, metric, a, b in preds:
        va, vb = [], []
        for rep in reps:
            fa, fb = _faith("bs", rep, a), _faith("bs", rep, b)
            if fa is None or fb is None:
                raise SystemExit("missing faithfulness readout for %s / %s at %s" % (a, b, rep))
            va.append(fa[metric])
            vb.append(fb[metric])
        wins = int(sum(x < y for x, y in zip(va, vb)))
        out["predictions"][tag] = {"metric": metric, "a": a, "b": b, "a_values": va, "b_values": vb,
                                   "a_lower_in": wins, "n": len(reps), "holds": wins >= 6}
        print("(%s) %s: %s < %s in %d/8 -> %s   [means %.4f vs %.4f]" % (tag, metric, a, b, wins,
              "HOLDS" if wins >= 6 else "fails", float(np.mean(va)), float(np.mean(vb))))
    keys = ["U", "U_dh", "x1a_top1_weight", "x1a_top3_weight", "x1a_top3_err_over_s", "x1a_top3_rollout_rel_change",
            "effective_prototypes", "x1b_top1_is_nearest", "x1b_weight_distance_spearman", "x1c_self_err_over_s",
            "x1c_self_weight", "x1d_drop_heaviest3_change", "x1d_drop_lightest3_change", "x1d_usage_harm_spearman",
            "x1d_most_used_hurts_more", "x1e_top1_unchanged", "x1e_weight_tv", "x1e_output_change_over_s",
            "dist_to_real_median", "frac_labels_outside_dh_range", "label_abs_max"]
    for env in ("bs", "sv"):
        arms = sorted({p.stem[:-len(SUFFIX)] if SUFFIX else p.stem for rep in reps
                       for p in (v16.ROOT / env / rep / "faithful").glob(f"*{SUFFIX}.json") if SUFFIX or not p.stem.endswith("_rand")})
        for arm_id in arms:
            vals = [_faith(env, rep, arm_id) for rep in reps]
            vals = [v for v in vals if v is not None]
            out["tables"][f"{env}/{arm_id}"] = {k: float(np.mean([float(v[k]) for v in vals])) for k in keys if k in vals[0]}
            out["tables"][f"{env}/{arm_id}"]["n"] = len(vals)
    name = "p0_faithful_c1c8%s.json" % SUFFIX
    out["subsample"] = "random (seed 20261119)" if SUFFIX else "first 20,000 paths (as registered)"
    v16.repro.write_json(v16.ROOT / "summary" / name, out)
    print("written:", v16.ROOT / "summary" / name)


def cmd_p2():
    """Phase 2 registered comparisons (STAGE_LOG 2026-11-19 12:50), dev and test:
    (a) snap-refit (warm, k-means start; cold where it exists) minus the best static fixed bank:
        superior if lower90 > 0, non-inferior if lower90 > -m;
    (b) moving from the best static bank minus the same bank fixed: V15 Gate 2 primary rule.
    Descriptive: moving (k-means start) minus best static; within-0.4% counts."""
    from dataclasses import replace
    A = v16.Arm
    sel = json.load(open(v16.ROOT / "summary" / "select_p2static.json"))["choice"]
    conds = {("bs", 10): v16.COST_BASE, ("bs", 30): v16.COST_BASE, ("bs", 50): v16.DEV_REPS,
             ("sv", 50): v16.DEV_REPS, ("sv", 100): v16.COST_BASE}
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "choice": sel, "conditions": {}}
    for (env, k), reps in conds.items():
        st_bank = sel[f"{env}:{k}"]
        static = A(env, "paper", "plain", st_bank, k)
        rec = {"static": st_bank, "reps": reps}
        for set_name in ("dev", "test"):
            r = {}
            for tag, a in (("snapw_minus_static", A(env, "paper", "plain", "snapw", k)),
                           ("snap_cold_minus_static", A(env, "paper", "plain", "snap", k)),
                           ("moving_kmeans_minus_static", A(env, "paper", "plain", "kmeans", k, True, 0.1))):
                try:
                    d, m_abs = v16.paired(a, static, reps, set_name)
                except SystemExit as e:
                    r[tag] = str(e)
                    continue
                st = v16.stats(d, m_abs)
                st.update(superior=bool(st["lower90"] > 0), non_inferior=bool(st["lower90"] > -m_abs))
                r[tag] = st
            if (env, k) in (("bs", 30), ("bs", 50), ("sv", 50)):
                mv = A(env, "paper", "plain", st_bank, k, True, 0.1)
                try:
                    d, m_abs = v16.paired(mv, static, reps, set_name)
                    st = v16.stats(d, m_abs)
                    G = -float(np.mean([v16.arm_row(replace(static, rep=x), set_name)["gap"] for x in reps]))
                    st["G_over_m"] = G / m_abs
                    st["primary_met"] = v16.primary_met(st, G, m_abs)
                    r["moving_static_minus_static"] = st
                except SystemExit as e:
                    r["moving_static_minus_static"] = str(e)
            within = {}
            for tag, a in (("static", static), ("snapw", A(env, "paper", "plain", "snapw", k)),
                           ("moving_kmeans", A(env, "paper", "plain", "kmeans", k, True, 0.1)),
                           ("moving_static", A(env, "paper", "plain", st_bank, k, True, 0.1))):
                rows = [v16.arm_row(replace(a, rep=x), set_name) for x in reps]
                if all(x is not None for x in rows):
                    g = [x["rel_gap"] for x in rows]
                    within[tag] = {"mean_rel_gap": float(np.mean(g)), "within_0.4pct": int(sum(x >= -M_REL for x in g)), "n": len(g)}
            r["within"] = within
            rec[set_name] = r
        out["conditions"][f"{env}:{k}"] = rec
        t = rec["test"]
        def fmt(x):
            return x if isinstance(x, str) else "%+.2f m (lo90 %+.2f, %d/%d)%s" % (
                x["over_m"], x["lower90_over_m"], x["n_positive"], x["n"],
                " SUP" if x.get("superior") else " NI" if x.get("non_inferior") else "")
        print("%s:%d static=%s | snapw-static %s | movStatic-static %s" % (env, k, st_bank, fmt(t["snapw_minus_static"]),
              fmt(t["moving_static_minus_static"]) if "moving_static_minus_static" in t else "-"))
        print("      within0.4 (test): " + ", ".join("%s %d/%d (%+.2f%%)" % (n, w["within_0.4pct"], w["n"], 100 * w["mean_rel_gap"])
                                               for n, w in t["within"].items()))
    v16.repro.write_json(v16.ROOT / "summary" / "p2_static.json", out)
    print("written:", v16.ROOT / "summary" / "p2_static.json")


def cmd_p3():
    """Phase 3 registered predictions (STAGE_LOG 2026-11-19 13:00; predictions in summary/p3_predictions.json),
    on the test set of each cost world (the Stage 0 test seed with that world's cost).
    Cells (cost k0 = 0, k20 = 0.002) x (K 10, 30). B is moving minus its fixed k-means twin, relative to each
    replicate's |U_DH| (V15's unit for the "when" analyses), mean over paper, r1 and r2.
      P1  B(K=10) > B(K=30) in each cost world
      P2  Spearman(cell means of R_norm, cell means of B) >= 0.8 (at most one adjacent swap); rivals: -log K
          and the distillation shortfall (-distill_gap_rel_dev), V15 W3's orientation
      P3  mean frac_sens_market_increased of the moving K=10 arms > 0.5 in each cost world (v16.py mech)
      P4  sign(B(k20,30) - B(k0,30)) == sign(R_norm(k20,30) - R_norm(k0,30))
    Also reported: B in m with lower90; the snap-refit K=30 and fixed K=100 arms; within-0.4% counts; the delta
    hedge against DH. Exploratory (not registered): the same Spearman over 6 cells, adding the default-cost
    world (V15 arms of paper, r1, r2 on their own test set)."""
    A = v16.Arm
    pred = json.load(open(v16.summary_dir() / "p3_predictions.json"))
    reps = v16.COST_BASE
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "predictions_made": pred["made"], "set": "test",
           "reps": reps, "cells": {}, "worlds": {}, "missing": []}

    def cell(rep_of, k):
        units = {}
        for b in reps:
            rep = rep_of(b)
            mv = v16.arm_row(A("bs", rep, "plain", "kmeans", k, True, 0.1), "test")
            fx = v16.arm_row(A("bs", rep, "plain", "kmeans", k), "test")
            if mv is None or fx is None:
                out["missing"].append(f"bs/{rep}/K{k}")
                continue
            units[b] = {"B_rel": (mv["ph"] - fx["ph"]) / abs(mv["dh"]), "moving_gap_rel": mv["rel_gap"],
                        "fixed_gap_rel": fx["rel_gap"]}
        return units

    worlds = [(c, lambda b, c=c: f"{c}-{b}") for c in v16.COST] + [("base", lambda b: b)]
    for c, rep_of in worlds:
        for k in (10, 30):
            units = cell(rep_of, k)
            rec = {"units": units, "complete": len(units) == len(reps)}
            if units:
                b = np.array([u["B_rel"] for u in units.values()])
                rec.update(B_rel_mean=float(b.mean()), B_rel_lower90=v16.v15.lower90(b) if len(b) > 1 else float("nan"),
                           n_positive=int((b > 0).sum()))
            rd, dg = [], []
            for x in reps:
                rp = ROOT / "bs" / rep_of(x) / "resdiag" / f"kmeans_k{k}.json"
                dp = (ROOT if c != "base" else v16.V15_ROOT) / "bs" / rep_of(x) / "diagnostics" / f"kmeans_k{k}.json"
                if rp.exists():
                    rd.append(json.load(open(rp))["R_norm"])
                if dp.exists():
                    dg.append(json.load(open(dp))["distill_gap_rel_dev"])
            rec.update(R_norm=float(np.mean(rd)) if len(rd) == len(reps) else None,
                       distill_shortfall=float(-np.mean(dg)) if len(dg) == len(reps) else None,
                       minus_logK=float(-np.log(k)))
            if c != "base":     # B in m and the snap-refit / fixed K=100 readout (registered worlds only)
                try:
                    d, m_abs = v16.paired(A("bs", "x", "plain", "kmeans", k, True, 0.1), A("bs", "x", "plain", "kmeans", k),
                                          [rep_of(x) for x in reps], "test")
                    st = v16.stats(d, m_abs)
                    rec["B_m"] = {"mean": st["over_m"], "lower90": st["lower90_over_m"], "n_positive": st["n_positive"]}
                except SystemExit as e:
                    rec["B_m"] = str(e)
            out["cells"][f"{c}:{k}"] = rec
        if c == "base":
            continue
        wrec = {"arms": {}}
        for tag, a in (("fixed10", A("bs", "x", "plain", "kmeans", 10)), ("moving10", A("bs", "x", "plain", "kmeans", 10, True, 0.1)),
                       ("fixed30", A("bs", "x", "plain", "kmeans", 30)), ("moving30", A("bs", "x", "plain", "kmeans", 30, True, 0.1)),
                       ("snapw30", A("bs", "x", "plain", "snapw", 30)), ("fixed100", A("bs", "x", "plain", "kmeans", 100))):
            rows = [v16.arm_row(v16.replace(a, rep=rep_of(x)), "test") for x in reps]
            if all(r is not None for r in rows):
                g = [r["rel_gap"] for r in rows]
                wrec["arms"][tag] = {"mean_rel_gap": float(np.mean(g)), "within_0.4pct": int(sum(x >= -M_REL for x in g)), "n": len(g)}
        eff = {}
        for tag, a in (("snapw30_minus_fixed100", A("bs", "x", "plain", "snapw", 30)),
                       ("moving30_minus_fixed100", A("bs", "x", "plain", "kmeans", 30, True, 0.1)),
                       ("moving10_minus_fixed100", A("bs", "x", "plain", "kmeans", 10, True, 0.1))):
            try:
                d, m_abs = v16.paired(a, A("bs", "x", "plain", "kmeans", 100), [rep_of(x) for x in reps], "test")
                st = v16.stats(d, m_abs)
                eff[tag] = {"mean_m": st["over_m"], "lower90_m": st["lower90_over_m"], "n_positive": st["n_positive"],
                            "non_inferior": bool(st["lower90"] > -m_abs)}
            except SystemExit as e:
                eff[tag] = str(e)
        wrec["efficiency"] = eff
        mech = []
        for x in reps:
            p = ROOT / "bs" / rep_of(x) / "mech" / "plain-kmeans-k10-mov-s0.1.json"
            if p.exists():
                mech.append(json.load(open(p)))
        wrec["mech_k10"] = {"n": len(mech),
                            "frac_sens_market_increased": [m["frac_sens_market_increased"] for m in mech],
                            "sens_pct_initial": [m["sens_market_percentile_initial"] for m in mech],
                            "sens_pct_trained": [m["sens_market_percentile_trained"] for m in mech]}
        dl = []
        for x in reps:
            p = ROOT / "bs" / rep_of(x) / "delta_hedge.json"
            if p.exists():
                dl.append(json.load(open(p))["sets"]["test"]["delta_minus_dh_rel"])
        wrec["delta_minus_dh_rel_test"] = dl
        out["worlds"][c] = wrec

    C = out["cells"]
    reg = [f"{c}:{k}" for c in v16.COST for k in (10, 30)]
    ok = all(C[x]["complete"] for x in reg) and all(C[x]["R_norm"] is not None for x in reg)
    res = {"complete": ok}
    if ok:
        B = {x: C[x]["B_rel_mean"] for x in reg}
        res["P1"] = {c: {"B10": B[f"{c}:10"], "B30": B[f"{c}:30"], "holds": bool(B[f"{c}:10"] > B[f"{c}:30"])} for c in v16.COST}
        res["P1"]["holds"] = all(res["P1"][c]["holds"] for c in v16.COST)
        sp = lambda key: v16.v15._spearman([C[x][key] for x in reg], [B[x] for x in reg])
        res["P2"] = {"rho_R_norm": sp("R_norm"), "rivals": {"rho_minus_logK": sp("minus_logK"),
                                                             "rho_distill_shortfall": sp("distill_shortfall")}}
        # "at least 0.8 (at most one adjacent swap)": one adjacent swap of 4 is exactly 1 - 6*2/60 = 0.8, which
        # scipy returns as 0.7999999999999999 (Pearson on ranks); compare on the exact rank arithmetic instead
        from scipy.stats import rankdata
        rr = rankdata([C[x]["R_norm"] for x in reg])
        rb = rankdata([B[x] for x in reg])
        d2 = float(((rr - rb) ** 2).sum())
        n4 = len(reg)
        res["P2"]["sum_sq_rank_diff"] = d2
        res["P2"]["rho_R_norm_exact"] = 1.0 - 6.0 * d2 / (n4 * (n4 ** 2 - 1))
        res["P2"]["holds"] = bool(res["P2"]["rho_R_norm"] >= 0.8 - 1e-9)
        res["P2"]["observed_order_high_to_low"] = sorted(reg, key=lambda x: -B[x])
        res["P2"]["predicted_order_high_to_low"] = pred["P2_predicted_order_high_to_low"]
        p3 = {}
        for c in v16.COST:
            f = out["worlds"][c]["mech_k10"]["frac_sens_market_increased"]
            p3[c] = {"n": len(f), "mean": float(np.mean(f)) if f else None,
                     "holds": bool(len(f) == len(reps) and np.mean(f) > 0.5)}
        p3["holds"] = all(p3[c]["holds"] for c in v16.COST)
        res["P3"] = p3
        dB = B["k20:30"] - B["k0:30"]
        res["P4"] = {"B_k20_minus_k0_K30": dB, "predicted_sign": pred["P4_predicted_sign_B_k20_minus_k0_at_K30"],
                     "holds": bool(int(np.sign(dB)) == pred["P4_predicted_sign_B_k20_minus_k0_at_K30"])}
        six = reg + ["base:10", "base:30"]
        if all(C[x]["complete"] and C[x]["R_norm"] is not None for x in six):
            sp6 = lambda key: v16.v15._spearman([C[x][key] for x in six], [C[x]["B_rel_mean"] for x in six])
            res["exploratory_6cells"] = {"rho_R_norm": sp6("R_norm"), "rho_minus_logK": sp6("minus_logK"),
                                         "rho_distill_shortfall": sp6("distill_shortfall") if all(C[x]["distill_shortfall"] is not None for x in six) else None}
    out["results"] = res
    v16.repro.write_json(v16.summary_dir() / "p3_when.json", out)

    print("cell      | B_rel mean (lo90, pos) | B m (lo90) | R_norm | distill shortfall | fixed gap | moving gap")
    for x, r in C.items():
        if "B_rel_mean" not in r:
            print(x, "incomplete")
            continue
        bm = r.get("B_m")
        bm_s = "%+.2f (%+.2f)" % (bm["mean"], bm["lower90"]) if isinstance(bm, dict) else "-"
        fg = np.mean([u["fixed_gap_rel"] for u in r["units"].values()]) * 100
        mg = np.mean([u["moving_gap_rel"] for u in r["units"].values()]) * 100
        print("%-9s | %+.3f%% (%+.3f%%, %d/%d) | %s | %s | %s | %+.2f%% | %+.2f%%" % (
            x, 100 * r["B_rel_mean"], 100 * r["B_rel_lower90"], r["n_positive"], len(r["units"]), bm_s,
            "%.3f" % r["R_norm"] if r["R_norm"] is not None else "-",
            "%.4f" % r["distill_shortfall"] if r["distill_shortfall"] is not None else "-", fg, mg))
    for c, w in out["worlds"].items():
        print(c, "arms:", ", ".join("%s %d/%d (%+.2f%%)" % (t, v["within_0.4pct"], v["n"], 100 * v["mean_rel_gap"]) for t, v in w["arms"].items()))
        print(c, "efficiency:", json.dumps(w["efficiency"]))
        print(c, "mech K=10:", json.dumps(w["mech_k10"]), "| delta-DH (test):", ["%+.3f%%" % (100 * v) for v in w["delta_minus_dh_rel_test"]])
    print("results:", json.dumps(res, indent=1))
    if out["missing"]:
        print("missing:", out["missing"])
    print("written:", v16.summary_dir() / "p3_when.json")


def _holm(p):
    p = np.asarray(p, float)
    order, run, out = np.argsort(p), 0.0, np.empty(len(p))
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def cmd_p5():
    """Phase 5 registered analysis (STAGE_LOG 2026-11-19 12:50 and 13:03), c9-c16 on the confirm2 set.
    Primary per world: the final real-state model minus its fixed k-means twin (BS K=30, SV K=50), V15 Gate 2
    primary rule with 6 of 8. Superiority family: one-sided paired t over the 8 seeds, Holm within each world.
    Non-inferiority: lower90 > -m. Also: within-0.4% counts, faithfulness (i)-(iii) on the random-subsample
    files (final K=30 against fixed K=100, at least 6 of 8), best-validation readouts."""
    from dataclasses import replace
    from scipy import stats as ss
    A = v16.Arm
    reps, S = list(v16.C2), "confirm2"
    R = lambda a: v16.resolve(a)[0]
    p4 = v16.read_selection("p4")
    arms = {"bs": {"fixed10": A("bs", "x", "plain", "kmeans", 10), "fixed30": A("bs", "x", "plain", "kmeans", 30),
                   "fixed100": A("bs", "x", "plain", "kmeans", 100), "moving10": A("bs", "x", "plain", "kmeans", 10, True, 0.1),
                   "moving30": A("bs", "x", "plain", "kmeans", 30, True, 0.1), "final10": R(A("bs", "x", "plain", "final", 10)),
                   "final30": R(A("bs", "x", "plain", "final", 30)), "beststatic30": R(A("bs", "x", "plain", "beststatic", 30))},
            "sv": {"fixed50": R(A("sv", "x", "plain", "kmeans", 50, init="auto", metric="auto")),
                   "moving50": R(A("sv", "x", "plain", "kmeans", 50, True, 0.1, init="auto", metric="auto")),
                   "final50": R(A("sv", "x", "plain", "final", 50, init="auto", metric="auto")),
                   "beststatic50": R(A("sv", "x", "plain", "beststatic", 50, init="auto", metric="auto")),
                   "fixed500": A("sv", "x", "plain", "kmeans", 500), "mlp100": A("sv", "x", "mlp", "kmeans", 100)}}
    if p4["teacher_free_pass"]:
        arms["bs"].update(tfmoving30=A("bs", "x", "plain", "tfk", 30, True, 0.1), tfown30=A("bs", "x", "plain", "tfown", 30))
    primary = {"bs": ("final30", "fixed30"), "sv": ("final50", "fixed50")}
    family = {"bs": [("S1", "final30", "fixed30"), ("S2", "final30", "beststatic30"), ("S3", "final30", "fixed100"),
                     ("S4", "moving10", "fixed100"), ("S5", "final10", "fixed10")],
              "sv": [("S1", "final50", "fixed50"), ("S2", "final50", "beststatic50"), ("S3", "final50", "fixed500")]}
    noninf = {"bs": [("final30", "fixed100"), ("final10", "fixed100")] + ([("tfown30", "final30")] if p4["teacher_free_pass"] else []),
              "sv": [("final50", "mlp100")]}
    descriptive = {"bs": [("moving30", "fixed30"), ("moving10", "fixed10"), ("final30", "moving30"), ("moving30", "fixed100"),
                          ("final10", "moving10")] + ([("tfmoving30", "fixed30"), ("tfown30", "fixed30")] if p4["teacher_free_pass"] else []),
                   "sv": [("moving50", "fixed50"), ("final50", "moving50"), ("beststatic50", "fixed50"), ("mlp100", "fixed50")]}
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "set": S, "reps": reps,
           "arms": {e: {t: a.arm_id for t, a in d.items()} for e, d in arms.items()}, "worlds": {}, "missing": []}

    def diff(e, a, b, readout="sets"):
        da, db = arms[e][a], arms[e][b]
        d, dh = {}, []
        for r in reps:
            ra, rb = v16.arm_row(replace(da, rep=r), S, readout), v16.arm_row(replace(db, rep=r), S, readout)
            if ra is None or rb is None:
                out["missing"].append(f"{e}/{r}/{a if ra is None else b}/{readout}")
                return None
            d[r] = ra["ph"] - rb["ph"]
            dh.append(abs(ra["dh"]))
        m_abs = M_REL * float(np.mean(dh))
        st = v16.stats(d, m_abs)
        x = np.array(list(d.values()))
        st["t_p"] = float(ss.ttest_1samp(x, 0.0, alternative="greater").pvalue)
        st["sign_p"] = float(ss.binomtest(int((x > 0).sum()), len(x), 0.5, alternative="greater").pvalue)
        st["wilcoxon_p"] = float(ss.wilcoxon(x, alternative="greater").pvalue) if np.any(x != 0) else float("nan")
        st["non_inferior"] = bool(st["lower90"] > -m_abs)
        st["m_abs"] = m_abs
        return st

    for e in ("bs", "sv"):
        w = {"within": {}, "family": {}, "noninferiority": {}, "descriptive": {}, "bestval": {}}
        for tag, a in arms[e].items():
            rows = [v16.arm_row(replace(a, rep=r), S) for r in reps]
            if all(x is not None for x in rows):
                g = [x["rel_gap"] for x in rows]
                w["within"][tag] = {"arm": a.arm_id, "mean_rel_gap": float(np.mean(g)), "median_rel_gap": float(np.median(g)),
                                    "within_0.4pct": int(sum(x >= -M_REL for x in g)), "n": len(g), "by_rep": dict(zip(reps, g))}
            else:
                w["within"][tag] = {"arm": a.arm_id, "missing": [r for r, x in zip(reps, rows) if x is None]}
        a, b = primary[e]
        st = diff(e, a, b)
        if st is not None:
            G = -float(np.mean([v16.arm_row(replace(arms[e][b], rep=r), S)["gap"] for r in reps]))
            st["G_over_m"] = G / st["m_abs"]
            st["primary_met"] = v16.primary_met(st, G, st["m_abs"])
        w["primary"] = {"a": a, "b": b, **(st or {"missing": True})}
        fam = [(lab, a, b, diff(e, a, b)) for lab, a, b in family[e]]
        if all(x[3] is not None for x in fam):
            hp = _holm([x[3]["t_p"] for x in fam])
            for (lab, a, b, st), h in zip(fam, hp):
                w["family"][lab] = {"a": a, "b": b, **st, "holm_p": float(h), "holm_significant_05": bool(h < 0.05)}
        else:
            w["family"] = {"missing": True}
        for a, b in noninf[e]:
            w["noninferiority"][f"{a}-{b}"] = diff(e, a, b) or {"missing": True}
        for a, b in descriptive[e]:
            w["descriptive"][f"{a}-{b}"] = diff(e, a, b) or {"missing": True}
        for lab, a, b in [("primary", *primary[e])] + family[e]:
            st = diff(e, a, b, readout="sets_bestval")
            w["bestval"][f"{lab}:{a}-{b}"] = {"over_m": st["over_m"], "lower90_over_m": st["lower90_over_m"],
                                              "n_positive": st["n_positive"]} if st else {"missing": True}
        out["worlds"][e] = w

    # faithfulness predictions (i)-(iii) re-tested on c9-c16 (random-subsample files)
    fa, fb = arms["bs"]["final30"].arm_id, arms["bs"]["fixed100"].arm_id
    faith = {}
    for tag, metric in (("i", "x1c_self_err_over_s"), ("ii", "frac_labels_outside_dh_range"), ("iii", "x1a_top3_err_over_s")):
        va, vb = [], []
        for r in reps:
            pa = ROOT / "bs" / r / "faithful" / f"{fa}_rand.json"
            pb = ROOT / "bs" / r / "faithful" / f"{fb}_rand.json"
            if pa.exists() and pb.exists():
                va.append(json.load(open(pa))[metric])
                vb.append(json.load(open(pb))[metric])
        wins = int(sum(x < y for x, y in zip(va, vb)))
        faith[tag] = {"metric": metric, "a": fa, "b": fb, "n": len(va), "a_lower_in": wins,
                      "a_mean": float(np.mean(va)) if va else None, "b_mean": float(np.mean(vb)) if vb else None,
                      "holds": bool(len(va) == len(reps) and wins >= 6)}
    out["faithfulness"] = faith
    keys = ["U", "U_dh", "x1a_top1_weight", "x1a_top3_weight", "x1a_top3_err_over_s", "x1a_top3_rollout_rel_change",
            "effective_prototypes", "x1b_top1_is_nearest", "x1b_weight_distance_spearman", "x1c_self_err_over_s",
            "x1d_drop_heaviest3_change", "x1d_usage_harm_spearman", "x1e_top1_unchanged", "x1e_output_change_over_s",
            "dist_to_real_median", "frac_labels_outside_dh_range"]
    tables = {}
    for e in ("bs", "sv"):
        ids = sorted({p.name[:-len("_rand.json")] for r in reps for p in (ROOT / e / r / "faithful").glob("*_rand.json")})
        for arm_id in ids:
            vals = [json.load(open(ROOT / e / r / "faithful" / f"{arm_id}_rand.json")) for r in reps
                    if (ROOT / e / r / "faithful" / f"{arm_id}_rand.json").exists()]
            tables[f"{e}/{arm_id}"] = {"n": len(vals), **{k: float(np.mean([v[k] for v in vals])) for k in keys if k in vals[0]}}
    out["faithfulness_tables"] = tables
    v16.repro.write_json(v16.summary_dir() / "p5_confirm.json", out)

    for e, w in out["worlds"].items():
        print(f"== {e.upper()} (c9-c16, {S}) ==")
        for tag, v in w["within"].items():
            print("  %-13s %-28s %s" % (tag, v["arm"], "missing %s" % v["missing"] if "missing" in v else
                  "mean %+.2f%%  median %+.2f%%  within 0.4%%: %d/%d" % (100 * v["mean_rel_gap"], 100 * v["median_rel_gap"], v["within_0.4pct"], v["n"])))
        p = w["primary"]
        if "missing" not in p:
            print("  PRIMARY %s-%s: %+.2f m (lo90 %+.2f, %d/8), G %.2f m -> %s" % (p["a"], p["b"], p["over_m"], p["lower90_over_m"],
                  p["n_positive"], p["G_over_m"], "MET" if p["primary_met"] else "not met"))
        for lab, v in w["family"].items():
            if isinstance(v, dict):
                print("  %s %s-%s: %+.2f m (lo90 %+.2f, %d/8) t p=%.2g Holm p=%.2g sign p=%.3g" % (
                      lab, v["a"], v["b"], v["over_m"], v["lower90_over_m"], v["n_positive"], v["t_p"], v["holm_p"], v["sign_p"]))
        for lab, v in list(w["noninferiority"].items()) + list(w["descriptive"].items()):
            if "over_m" in v:
                print("  %-26s %+.2f m (lo90 %+.2f, %d/8)%s" % (lab, v["over_m"], v["lower90_over_m"], v["n_positive"],
                      " NI" if v["non_inferior"] else ""))
    for tag, v in faith.items():
        print("faithfulness (%s) %s: %s < %s in %d/%d -> %s [means %s vs %s]" % (tag, v["metric"], v["a"], v["b"], v["a_lower_in"], v["n"],
              "HOLDS" if v["holds"] else "fails/incomplete", v["a_mean"], v["b_mean"]))
    if out["missing"]:
        print("missing:", sorted(set(out["missing"]))[:20], "...")
    print("written:", v16.summary_dir() / "p5_confirm.json")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "rand":
        SUFFIX = "_rand"
    {"audit": cmd_audit, "p0": cmd_p0, "p2": cmd_p2, "p3": cmd_p3, "p5": cmd_p5}[sys.argv[1]]()
