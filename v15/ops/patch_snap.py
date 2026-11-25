"""Add the snap-and-refit arm to v15.py (STAGE_LOG 2026-11-15): `extract-snap`, `--placement snap`,
`snapfit`, and `jobs --stage 4 --snap`. Patch a copy, compile it, then os.replace atomically."""
import os
import py_compile
import shutil
import sys
from datetime import datetime
from pathlib import Path

V = Path("/Users/yaniszaim/deephedging moveable prototypes/v15/v15.py")
S = Path("/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad")
src = V.read_text()

EXTRACT_SNAP = '''def cmd_extract_snap(args):
    """Bank of the snapped readout (STAGE_LOG 2026-11-15, snap-and-refit arm): the final prototypes of
    the moving plain k-means K arm at --step, each replaced by its nearest DH-visited state of the
    training world, exactly as the snapped readout of `evaluate` (duplicates kept). Written as
    banks/snap_k{K}.pkl with the k-means bank's scaler. A fixed arm with --placement snap then trains
    its labels from the standard initialisation, like every fixed arm."""
    k = int(args.k)
    path = bank_path(args.env, args.rep, "snap", k)
    if path.exists() and not args.force:
        print("exists:", path)
        return
    src = Arm(args.env, args.rep, "plain", "kmeans", k, True, float(args.step))
    ev_p = arm_dir(src) / "eval.json"
    if not ev_p.exists():
        raise SystemExit("the moving arm is not evaluated: %s" % arm_dir(src))
    mvst = json.load(open(ev_p))["movement"]
    repro.setup(args.threads)
    world, _ = repro.build_worlds(args.env, args.rep, args.samples)
    dh = repro.load_trained("dh", dh_profile(args.rep), args.env, args.rep, world)
    gym = load_arm(src, world)
    layer = gym.agent.proto_layer
    bank = pickle.load(open(bank_path(args.env, args.rep, "kmeans", k), "rb"))
    X, _, _, _ = dh_states(args.env, dh, world)
    pool = np.unique(bank["scaler"].transform(X), axis=0)
    p = layer.current_prototypes().numpy().astype(np.float64)
    j, dist = nearest_rows(p, pool)
    n_unique = int(len(np.unique(j)))
    if n_unique != mvst["n_unique_snapped"] or not np.isclose(float(np.median(dist)), mvst["dist_to_real_median"],
                                                              rtol=1e-4, atol=1e-8):
        raise SystemExit("snapped positions differ from the evaluated readout: %d vs %d unique, median %g vs %g" % (
            n_unique, mvst["n_unique_snapped"], float(np.median(dist)), mvst["dist_to_real_median"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"prototypes": pool[j], "scaler": bank["scaler"], "source_arm": src.arm_id,
                     "n_unique": n_unique}, f)
    print("snap k=%d from %s: %d prototypes (%d unique), median distance to real %.4f, spacing %.3f" % (
        k, src.arm_id, len(j), n_unique, float(np.median(dist)), nn_spacing(pool[j])))


'''

SNAPFIT = '''def cmd_snapfit(args):
    """Snap-and-refit readouts (STAGE_LOG 2026-11-15), per world and K, over the replicates where the
    fixed snap arm, the moving plain k-means arm at --step and its fixed twin all exist:
      R = U_snap-refit - U_twin; B = U_moving - U_twin; B_snapped (actions unchanged, as in gate2);
      refit retention = mean R / mean B;
      primary_met: the Gate 2 primary rule applied to R (mean R >= max(m, 0.25G), one-sided 90% lower
      bound > 0, positive in 3 of 3, 4 of 5 or 6 of 8);
      snap-refit minus the standard fixed plain arm of random K and of every k-means K' > K, and minus
      the raw moving arm: non-inferior if the lower bound > -m, superior if > 0."""
    s = float(args.step)
    rows = load_rows(args.set)
    ix = _index(rows)
    reps = list(CONFIRM_REPLICATES) if args.set.startswith("confirm") else list(repro.REPLICATES)
    need_pos = {5: 4, 8: 6}
    out = {"set": args.set, "step": s, "conditions": {}}
    conds = sorted({(r["env"], r["k"]) for r in rows if r["placement"] == "snap" and r["layer"] == "plain"
                    and not r["moving"] and not r["null"]})
    for env, K in conds:
        m_abs = M_REL * abs(float(np.mean([r["dh"] for r in rows if r["env"] == env])))
        trip = {}
        for rep in reps:
            sf, tw = _standard(ix, env, rep, "plain", K, "snap"), _twin(ix, env, rep, "plain", K)
            mv = ix.get((env, rep, "plain", "kmeans", K, True, s, False, False))
            if sf is not None and mv is not None and tw is not None:
                trip[rep] = (sf, mv, tw)
        if not trip:
            continue
        R = {rep: sf["ph"] - tw["ph"] for rep, (sf, mv, tw) in trip.items()}
        B = {rep: mv["ph"] - tw["ph"] for rep, (sf, mv, tw) in trip.items()}
        Bs = {rep: mv.get("snapped_gap", np.nan) - tw["gap"] for rep, (sf, mv, tw) in trip.items()}
        G = float(np.mean([-tw["gap"] for _, _, tw in trip.values()]))
        st, sb, ss = _stats(R, m_abs), _stats(B, m_abs), _stats(Bs, m_abs)
        n = st["n"]
        rec = {"m": m_abs, "fixed_gap_mean": G, "R": st, "B": sb, "B_snapped": ss,
               "refit_retention": float(st["mean"] / sb["mean"]) if sb["mean"] else float("nan"),
               "snapped_retention": float(ss["mean"] / sb["mean"]) if sb["mean"] else float("nan"),
               "primary_met": bool(n >= 2 and st["mean"] >= max(m_abs, 0.25 * G) and st["lower90"] > 0
                                   and st["n_positive"] >= need_pos.get(n, int(np.ceil(0.8 * n))))}
        cmp_ = [("random", K)] + [("kmeans", k2) for k2 in sorted({
            r["k"] for r in rows if r["env"] == env and r["layer"] == "plain" and r["placement"] == "kmeans"
            and not r["moving"] and not r["null"] and r["k"] > K})]
        for plc2, k2 in cmp_:
            D = {}
            for rep, (sf, mv, tw) in trip.items():
                fx = _standard(ix, env, rep, "plain", k2, plc2)
                if fx is not None:
                    D[rep] = sf["ph"] - fx["ph"]
            if D:
                st_ = _stats(D, m_abs)
                st_.update(non_inferior=bool(st_["n"] >= 2 and st_["lower90"] > -m_abs),
                           superior=bool(st_["n"] >= 2 and st_["lower90"] > 0))
                rec[f"vs_fixed_{plc2}_k{k2}"] = st_
        st_ = _stats({rep: sf["ph"] - mv["ph"] for rep, (sf, mv, tw) in trip.items()}, m_abs)
        st_.update(non_inferior=bool(st_["n"] >= 2 and st_["lower90"] > -m_abs),
                   superior=bool(st_["n"] >= 2 and st_["lower90"] > 0))
        rec["vs_moving_raw"] = st_
        out["conditions"][f"{env} K={K}"] = rec
        print("%s K=%d: n=%d  R %+.1f m (lower90 %+.1f m, %d/%d positive)  B %+.1f m  refit retention %.2f  "
              "snapped retention %.2f  primary %s" % (env, K, n, st["over_m"], st["lower90"] / m_abs if n > 1 else np.nan,
                                                      st["n_positive"], n, sb["over_m"], rec["refit_retention"],
                                                      rec["snapped_retention"], rec["primary_met"]))
    repro.write_json(ROOT / "summary" / f"snapfit_{args.set}.json", out)


'''

STAGE4_SNAP = '''                    lines += [arm_job(a, "4", f"banks4-{env}-{rep}") for a in arms]
                    # --snap (STAGE_LOG 2026-11-15, snap-and-refit arm): per listed block that runs here, the
                    # snapped bank of this replicate's moving plain k-means arm, then a fixed arm on it
                    for k_ in snap.get(env, []):
                        if (k_ == K and block30 != "only") or (k_ == 30 and add30):
                            mv_job = f"arm-{env}-{rep}-" + Arm(env, rep, "plain", "kmeans", k_, True, s).arm_id
                            sb_job = f"snapbank4-{env}-{rep}-k{k_}"
                            lines.append("\\t".join([sb_job, mv_job, " && ".join([
                                _cmd("extract-snap", env=env, rep=rep, k=k_, step=f"{s:g}"),
                                _cmd("diagnose", env=env, rep=rep, placement="snap", k=k_)])]))
                            lines.append(arm_job(Arm(env, rep, "plain", "snap", k_), "4", sb_job))
'''

R = [
    ("    --placement kmeans|random   k-means medoids (paper) or random real states\n",
     "    --placement kmeans|random   k-means medoids (paper) or random real states\n"
     "    --placement snap            the real states of a moving plain k-means arm's snapped readout\n"
     "                                (extract-snap); the fixed arm refits the labels from scratch\n"),
    ("    extract    banks at new K for a replicate (kmeans and/or random)\n",
     "    extract    banks at new K for a replicate (kmeans and/or random)\n"
     "    extract-snap  bank of the snapped readout of a moving plain k-means arm\n"),
    ("    when       Stage 3 tests W1-W4, efficiency table, mechanism summary\n\"\"\"",
     "    when       Stage 3 tests W1-W4, efficiency table, mechanism summary\n"
     "    snapfit    snap-and-refit readouts: gain over the fixed twin, refit retention, comparisons\n\"\"\""),
    ("def cmd_diagnose(args):\n", EXTRACT_SNAP + "def cmd_diagnose(args):\n"),
    ("\n\n# ---------------------------------------------------------------------------\n"
     "# Stage 3 'when' tests (written 2026-11-14, before any moving-arm result existed)\n",
     "\n\n" + SNAPFIT.rstrip("\n") + "\n\n\n# ---------------------------------------------------------------------------\n"
     "# Stage 3 'when' tests (written 2026-11-14, before any moving-arm result existed)\n"),
    ('            randk = bool(getattr(args, "random_kstar", False))\n',
     '            randk = bool(getattr(args, "random_kstar", False))\n'
     '            snap = {}\n'
     '            for item in (getattr(args, "snap", None) or "").split(","):\n'
     '                if item:\n'
     '                    snap.setdefault(item.split(":")[0], []).append(int(item.split(":")[1]))\n'),
    ('                    lines += [arm_job(a, "4", f"banks4-{env}-{rep}") for a in arms]\n', STAGE4_SNAP),
    ('                                        "pilot", "gate2", "diagnose-arm", "diagnose-detail", "when", "train-dh"])\n',
     '                                        "pilot", "gate2", "diagnose-arm", "diagnose-detail", "when", "train-dh",\n'
     '                                        "extract-snap", "snapfit"])\n'),
    ('    p.add_argument("--placement", choices=["kmeans", "random"], default="kmeans")\n',
     '    p.add_argument("--placement", choices=["kmeans", "random", "snap"], default="kmeans")\n'),
    ('                   help="jobs --stage 4: add fixed plain random K* to every world run at K*")\n',
     '                   help="jobs --stage 4: add fixed plain random K* to every world run at K*")\n'
     '    p.add_argument("--snap", default=None, help="jobs --stage 4: snap-and-refit blocks, e.g. bs:50,sv:50,bs:30")\n'),
    ('        if args.command not in ("train-dh", "extract", "diagnose", "train", "evaluate", "diagnose-arm"):\n',
     '        if args.command not in ("train-dh", "extract", "diagnose", "train", "evaluate", "diagnose-arm",\n'
     '                                "extract-snap"):\n'),
    ('     "when": cmd_when, "train-dh": cmd_train_dh}[args.command](args)\n',
     '     "when": cmd_when, "train-dh": cmd_train_dh, "extract-snap": cmd_extract_snap,\n'
     '     "snapfit": cmd_snapfit}[args.command](args)\n'),
]
out = src
for old, new in R:
    assert out.count(old) == 1, ("anchor count", out.count(old), old[:80])
    out = out.replace(old, new)
if "--apply" not in sys.argv:
    tmp = S / "v15_snap_candidate.py"
    tmp.write_text(out)
    py_compile.compile(str(tmp), cfile=str(S / "v15_snap_candidate.pyc"), doraise=True)
    print("dry run ok; %d replacements; candidate compiles: %s" % (len(R), tmp))
    sys.exit(0)
stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
shutil.copy2(V, S / f"v15.py.bak-{stamp}")
tmp = V.with_name("v15.py.new")
tmp.write_text(out)
py_compile.compile(str(tmp), cfile=str(S / "v15_new.pyc"), doraise=True)
os.replace(tmp, V)
print("applied; backup", S / f"v15.py.bak-{stamp}")
