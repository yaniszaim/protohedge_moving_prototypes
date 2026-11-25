"""Patch v15.py into a candidate: --placement snapw (warm-start snap-and-refit, STAGE_LOG 2026-11-16).

Edits (each old string must occur exactly once):
  1. docstring: describe snapw
  2. bank_path: snapw trains on the snap bank file itself
  3. _warm_start(): copy the moving source arm's labels and the gym's two scalar weights into the
     built fixed gym (prototype offsets dropped), with layout and load checks
  4. cmd_train: apply it for snapw before training; record it in metadata.json
  5. argparse: placement choice snapw
  6. cmd_snapfit: snapw conditions under '<env> K=<K> warm', plus snapw minus cold snap
The candidate goes to scratchpad/v15_snapw_candidate.py; nothing in v15/ is touched here.
"""
from pathlib import Path

SRC = Path("/Users/yaniszaim/deephedging moveable prototypes/v15/v15.py")
OUT = Path("/private/tmp/claude-502/-Users-yaniszaim-deephedging-moveable-prototypes/"
           "50b106e6-2be6-4a4d-a75d-db6636ae1feb/scratchpad/v15_snapw_candidate.py")
s = SRC.read_text()


def rep(old, new):
    global s
    n = s.count(old)
    assert n == 1, (n, old[:80])
    s = s.replace(old, new)


# 1. docstring
rep('''    --placement snap            the real states of a moving plain k-means arm's snapped readout
                                (extract-snap); the fixed arm refits the labels from scratch
''', '''    --placement snap            the real states of a moving plain k-means arm's snapped readout
                                (extract-snap); the fixed arm refits the labels from scratch
    --placement snapw           the same snap bank; the fixed arm starts from the moving arm's trained
                                labels and scalar weights (warm start; ProtoPNet's last-layer step
                                after projection) and is then trained like every fixed arm
''')

# 2. bank_path
rep('''def bank_path(env: str, rep: str, placement: str, k: int) -> Path:
    if placement == "kmeans" and k == repro.PAPER_K[env] and not is_confirm(rep):
        return repro.prototype_path(STAGE0, env, rep, k)
    return ROOT / env / rep / "banks" / f"{placement}_k{k}.pkl"
''', '''def bank_path(env: str, rep: str, placement: str, k: int) -> Path:
    if placement == "kmeans" and k == repro.PAPER_K[env] and not is_confirm(rep):
        return repro.prototype_path(STAGE0, env, rep, k)
    if placement == "snapw":                    # the warm-start refit trains on the snap bank itself
        placement = "snap"
    return ROOT / env / rep / "banks" / f"{placement}_k{k}.pkl"
''')

# 3 + 4. warm start in cmd_train
rep('''def cmd_train(args):
    arm = arm_from_args(args)
''', '''def _warm_start(arm: Arm, gym, world) -> dict:
    """--placement snapw (STAGE_LOG 2026-11-16): the fixed arm on the snap bank starts from the trained
    weights of the moving arm whose snapped readout the bank is: its labels and the gym's two scalar
    weights. Only the prototype offsets are dropped, since the positions are now the snapped ones.
    Training then runs exactly as for every fixed arm."""
    bank = pickle.load(open(bank_path(arm.env, arm.rep, "snap", arm.k), "rb"))
    src_dir = ROOT / arm.env / arm.rep / "arms" / bank["source_arm"]
    with open(src_dir / "best_weights.pkl", "rb") as f:
        wm = [np.asarray(w) for w in pickle.load(f)]
    gym(repro.slice_tree(world.tf_data, 0, 64))         # build the variables, as load_arm does
    wf = [np.asarray(w) for w in gym.get_weights()]
    P = np.asarray(bank["prototypes"])
    if not (len(wf) == 3 and len(wm) == 4 and wm[0].shape == wf[0].shape and wf[0].shape[0] == arm.k
            and wm[1].shape == P.shape and wm[2].shape == wf[1].shape and wm[3].shape == wf[2].shape):
        raise SystemExit("warm start: unexpected weight layout, fixed %s, moving %s"
                         % ([w.shape for w in wf], [w.shape for w in wm]))
    gym.set_weights([wm[0], wm[2], wm[3]])
    layer = gym.agent.proto_layer
    d_lab = float(np.abs(layer.prototype_actions_unbounded.numpy() - wm[0]).max())
    d_sc = float(max(np.abs(a - b).max() for a, b in zip(gym.get_weights()[1:], wm[2:])))
    d_pos = float(np.abs(layer.current_prototypes().numpy() - P.astype(np.float32)).max())
    if d_lab != 0.0 or d_sc != 0.0:
        raise SystemExit("warm start: weights not loaded (labels %g, scalars %g)" % (d_lab, d_sc))
    print("warm start from %s: labels and scalar weights loaded; positions vs bank max diff %.2g"
          % (bank["source_arm"], d_pos))
    return {"source_arm": bank["source_arm"], "labels_max_abs_diff": d_lab, "scalars_max_abs_diff": d_sc,
            "positions_vs_bank_max_abs_diff": d_pos}


def cmd_train(args):
    arm = arm_from_args(args)
''')
rep('''    gym = VanillaDeepHedgingGym(config.gym)
    t0 = time.time()
    train(gym=gym, world=world, val_world=val_world, config=config.trainer)
''', '''    gym = VanillaDeepHedgingGym(config.gym)
    warm = _warm_start(arm, gym, world) if arm.placement == "snapw" else None
    t0 = time.time()
    train(gym=gym, world=world, val_world=val_world, config=config.trainer)
''')
rep('''    rec["dh_best_training_loss"] = dh_meta.get("best_training_loss")
''', '''    rec["dh_best_training_loss"] = dh_meta.get("best_training_loss")
    if warm is not None:
        rec["warm_start"] = warm
''')

# 5. argparse
rep('''p.add_argument("--placement", choices=["kmeans", "random", "snap"], default="kmeans")''',
    '''p.add_argument("--placement", choices=["kmeans", "random", "snap", "snapw"], default="kmeans")''')

# 6. snapfit
rep('''      snap-refit minus the standard fixed plain arm of random K and of every k-means K' > K, and minus
      the raw moving arm: non-inferior if the lower bound > -m, superior if > 0."""''',
    '''      snap-refit minus the standard fixed plain arm of random K and of every k-means K' > K, and minus
      the raw moving arm: non-inferior if the lower bound > -m, superior if > 0.
    The warm-start refit (--placement snapw, STAGE_LOG 2026-11-16) gets the same record under
    '<env> K=<K> warm', plus snapw minus the cold snap refit of the same replicate (vs_snap_cold)."""''')
rep('''    conds = sorted({(r["env"], r["k"]) for r in rows if r["placement"] == "snap" and r["layer"] == "plain"
                    and not r["moving"] and not r["null"]})
    for env, K in conds:
''', '''    conds = sorted({(r["placement"], r["env"], r["k"]) for r in rows if r["placement"] in ("snap", "snapw")
                    and r["layer"] == "plain" and not r["moving"] and not r["null"]})
    for plc, env, K in conds:
        tag = "" if plc == "snap" else " warm"
''')
rep('''            sf, tw = _standard(ix, env, rep, "plain", K, "snap"), _twin(ix, env, rep, "plain", K)
''', '''            sf, tw = _standard(ix, env, rep, "plain", K, plc), _twin(ix, env, rep, "plain", K)
''')
rep('''        rec["vs_moving_raw"] = st_
        out["conditions"][f"{env} K={K}"] = rec
        print("%s K=%d: n=%d  R %+.1f m (lower90 %+.1f m, %d/%d positive)  B %+.1f m  refit retention %.2f  "
              "snapped retention %.2f  primary %s" % (env, K, n, st["over_m"], st["lower90"] / m_abs if n > 1 else np.nan,
''', '''        rec["vs_moving_raw"] = st_
        if plc == "snapw":
            C = {}
            for rep, (sf, mv, tw) in trip.items():
                cold = _standard(ix, env, rep, "plain", K, "snap")
                if cold is not None:
                    C[rep] = sf["ph"] - cold["ph"]
            if C:
                st_ = _stats(C, m_abs)
                st_.update(non_inferior=bool(st_["n"] >= 2 and st_["lower90"] > -m_abs),
                           superior=bool(st_["n"] >= 2 and st_["lower90"] > 0))
                rec["vs_snap_cold"] = st_
        out["conditions"][f"{env} K={K}{tag}"] = rec
        print("%s K=%d%s: n=%d  R %+.1f m (lower90 %+.1f m, %d/%d positive)  B %+.1f m  refit retention %.2f  "
              "snapped retention %.2f  primary %s" % (env, K, tag, n, st["over_m"], st["lower90"] / m_abs if n > 1 else np.nan,
''')

OUT.write_text(s)
print("candidate written:", OUT, len(s.splitlines()), "lines")
