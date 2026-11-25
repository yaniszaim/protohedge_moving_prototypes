"""E2, E3, the training-budget controls and the fresh-path retest of V16 (STAGE_LOG 2026-11-23, registered
before any of these fits). V16 and V15 are imported unchanged. Artifacts go under the V16 root, next to the
Phase 5 arms of c9-c16; evaluation and faithfulness use the unchanged ``v16.py evaluate`` / ``faithful``.

Why: the Phase 5 real-state models train twice (moving 800 epochs, then a warm refit of 800 epochs on the
snapped bank: 1,600 epochs). Fixed ProtoHedge trains once (800).

    E2      one-stage real-state ProtoHedge on the fixed arms' budget (800 epochs): move 600 epochs from the
            k-means bank (s = 0.1); push (snap to the pool of that world's final model: BS the policy's own
            visited training states, SV DH-visited training states); refit labels and the two scalars for
            200 epochs with the positions fixed. BS K=30, SV K=50.
    E3      automatic explanation budget (BS): as E2, from the K=100 k-means bank (fixed K=100's own bank).
            At the push, prototypes snapped to the same state are merged (label = mean of their labels);
            then prototypes are removed in increasing order of their drop-one training-loss cost, re-measuring
            the training loss after each removal, while the cumulative cost stays within 0.5 m (m = 0.4% of
            |U_DH| on the training paths). At least 4 are kept.
    cont    the fixed k-means arm warm-started from its own best weights and trained 800 more epochs
            (1,600 in total, the real-state models' budget): BS K=30 and K=100, SV K=50.
    retest  the trained Phase 5 models (no retraining) on a fresh 100,000-path test set per world.

    python e23.py move    --env bs --rep c9 --tag e2 --k 30
    python e23.py push    --env bs --rep c9 --tag e2 --k 30
    python e23.py refit   --env bs --rep c9 --tag e2 --k 30
    python e23.py cont    --env bs --rep c9 --k 30
    python e23.py retest  --env bs --rep c9
    python e23.py analyze
    python e23.py jobs
Weights: the paper's rule (lowest training loss) within each run, as everywhere in V16.
"""
from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v16  # noqa: E402  (V16 unchanged; it imports V15 unchanged)

v15 = v16.v15
repro = v16.repro
Arm = v16.Arm
PY = v16.PY

MOVE_EPOCHS = 600
REFIT_EPOCHS = 200
CONT_EPOCHS = 800
STEP = 0.1
PRUNE_BUDGET_M = 0.5
MIN_KEEP = 4                       # every faithfulness measure (top-3 tests, drop-3 tests) needs K > 3
RETEST = {"bs": (20261151, 100_000), "sv": (20261152, 100_000)}
USED_SEEDS = {20261111, 20261112, 20261121, 20261122, 20261131, 20261132, 20261141, 20261142}
E2_K = {"bs": 30, "sv": 50}
E3_K = 100
CONT_K = {"bs": (30, 100), "sv": (50,)}
PUSHED = {("e2", "bs"): "e2own", ("e2", "sv"): "e2snapw", ("e3", "bs"): "e3own"}


def pool_kind(env: str) -> str:
    return "own" if env == "bs" else "dh"          # as each world's final Phase 5 model (select_p4)


def move_arm(env, rep, tag, k) -> Arm:
    return Arm(env, rep, "plain", f"{tag}kmeans", int(k), True, STEP)


def refit_arm(env, rep, tag, k) -> Arm:
    return Arm(env, rep, "plain", PUSHED[(tag, env)], int(k))


def cont_arm(env, rep, k) -> Arm:
    return Arm(env, rep, "plain", "kmcont", int(k))


def init_path(arm: Arm) -> Path:
    b = v16.arm_bank(arm)
    return b.with_name(b.stem + "_init.pkl")


def push_record_path(arm: Arm) -> Path:
    b = v16.arm_bank(arm)
    return b.with_name(b.stem + "_push.json")


def copy_bank(env, rep, k, placement) -> Path:
    """A named copy of the replicate's k-means bank (same prototypes and scaler), so the new arm has its own path."""
    src = v16.bank_file(env, rep, "kmeans", int(k))
    dst = v16.bank_file(env, rep, placement, int(k))
    if not dst.exists():
        if not src.exists():
            raise SystemExit("missing k-means bank %s" % src)
        b = pickle.load(open(src, "rb"))
        b["source"] = str(src)
        v16.save_pickle(dst, b)
    return dst


# ---------------------------------------------------------------------------
# Training (v16.cmd_train's procedure, with the epoch count and the warm start as arguments)
# ---------------------------------------------------------------------------

def _load_init(gym, world, weights, arm: Arm) -> dict:
    """Set the fixed-layout weights [labels, s1, s2] exactly; check the positions equal the arm's bank."""
    gym(repro.slice_tree(world.tf_data, 0, 64))
    wf = [np.asarray(w) for w in gym.get_weights()]
    new = [np.asarray(w) for w in weights]
    if len(new) != len(wf) or any(a.shape != b.shape for a, b in zip(new, wf)):
        raise SystemExit("init: layout mismatch %s / %s" % ([w.shape for w in new], [w.shape for w in wf]))
    gym.set_weights(new)
    d = float(max(np.abs(a - b).max() for a, b in zip(gym.get_weights(), new)))
    if d != 0.0:
        raise SystemExit("init: weights not loaded exactly (%g)" % d)
    P = np.asarray(pickle.load(open(v16.arm_bank(arm), "rb"))["prototypes"], dtype=np.float32)
    d_pos = float(np.abs(gym.agent.proto_layer.current_prototypes().numpy() - P).max())
    if d_pos != 0.0:
        raise SystemExit("init: positions differ from the bank (%g)" % d_pos)
    return {"max_abs_diff": d, "positions_vs_bank_max_abs_diff": d_pos}


def _train(arm: Arm, epochs: int, stage: str, args, init_weights=None, extra=None):
    v16.register_rep(arm.rep)
    d = v16.ROOT / arm.env / arm.rep / "arms" / arm.arm_id
    if (d / "best_weights.pkl").exists() and not args.force:
        print("already trained:", d)
        return
    if d.exists():
        v16._move_aside(d)                                  # a killed run: retrain from scratch, same seeds
    bank = v16.arm_bank(arm)
    if not bank.exists():
        raise SystemExit("missing bank %s" % bank)
    repro.setup(args.threads)
    v16.install_layer(arm.layer, arm.moving, arm.metric)
    import deephedging.trainer as T
    from deephedging.gym import VanillaDeepHedgingGym
    best_val = {"loss": np.inf, "weights": None, "epoch": -1}
    _orig = T.TrainingProgressData.on_epoch_end

    def _on_epoch_end(self, **kw):
        _orig(self, **kw)
        v = float(self.losses.val[-1])
        if v < best_val["loss"]:
            best_val.update(loss=v, weights=kw["gym"].get_weights(), epoch=int(self.epoch) + 1)
    T.TrainingProgressData.on_epoch_end = _on_epoch_end
    d.mkdir(parents=True, exist_ok=True)
    world, val_world, val_seed, config = v16.make_worlds(arm.env, arm.rep, args.samples)
    v16.gym_config(config, arm, bank)
    repro.trainer_config(config, arm.env, "ph", epochs, d / "cache")
    gym = VanillaDeepHedgingGym(config.gym)
    init_rec = {}
    if init_weights is not None:
        init_rec = {"warm_start": {**init_weights[1], **_load_init(gym, world, init_weights[0], arm)}}
    t0 = time.time()
    T.train(gym=gym, world=world, val_world=val_world, config=config.trainer)
    seconds = time.time() - t0
    usage = config.usage_report()
    config.done()
    v16.save_pickle(d / "best_weights.pkl", gym.get_weights())
    if best_val["weights"] is not None:
        v16.save_pickle(d / "best_val_weights.pkl", best_val["weights"])
    progress = repro.read_progress(d / "cache")
    layer = gym.agent.proto_layer
    rec = {"arm": arm.__dict__, "arm_id": arm.arm_id, "phase": stage, "bank": str(bank), "epochs": int(epochs),
           "samples": world.nSamples, "val_samples": val_world.nSamples, "val_seed": val_seed,
           "world_seed": repro.REPLICATES[arm.rep]["world_seed"], "train_seconds": seconds, "threads": args.threads,
           "trainable_weights": int(gym.num_trainable_weights), "weight_layout": v16.weight_layout(arm.moving, arm.metric),
           "tf_seed": v15.tf_seed(arm.rep), "layer_class": type(layer).__name__, "best_val_epoch": best_val["epoch"],
           "best_val_loss": best_val["loss"], "environment": repro.environment_record(), "e23": extra or {}, **init_rec}
    if progress is not None:
        rec["best_epoch"] = int(progress.best_epoch) + 1
        rec["best_training_loss"] = float(progress.best_loss)
        repro.write_json(d / "curves.json", {"training_loss": [float(x) for x in progress.losses.training],
                                             "val_loss": [float(x) for x in progress.losses.val]})
    dhm = repro.rep_dir(v16.dh_profile(arm.rep), arm.env, arm.rep) / "dh" / "metadata.json"
    rec["dh_best_training_loss"] = json.load(open(dhm)).get("best_training_loss") if dhm.exists() else None
    if arm.moving:
        p0 = layer.prototypes.numpy()
        disp = np.linalg.norm(layer.current_prototypes().numpy() - p0, axis=1)
        sp = v15.nn_spacing(p0)
        rec["displacement"] = {"spacing": sp, "median": float(np.median(disp)), "max": float(disp.max()),
                               "median_over_spacing": float(np.median(disp) / sp)}
    repro.write_json(d / "metadata.json", rec)
    (d / "config_usage.txt").write_text(usage)
    print(json.dumps({k: v for k, v in rec.items() if k != "environment"}, indent=1, default=float))


def cmd_move(args):
    arm = move_arm(args.env, args.rep, args.tag, args.k)
    copy_bank(args.env, args.rep, args.k, arm.placement)
    _train(arm, args.epochs or MOVE_EPOCHS, args.tag.upper() + "-move", args,
           extra={"budget": "move part of an 800-epoch run", "move_epochs": args.epochs or MOVE_EPOCHS})


def cmd_refit(args):
    arm = refit_arm(args.env, args.rep, args.tag, args.k)
    ip = init_path(arm)
    if not ip.exists():
        raise SystemExit("missing push output %s" % ip)
    w = pickle.load(open(ip, "rb"))
    _train(arm, args.epochs or REFIT_EPOCHS, args.tag.upper() + "-refit", args,
           init_weights=(w, {"source": str(ip), "source_arm": move_arm(args.env, args.rep, args.tag, args.k).arm_id}),
           extra={"budget": "refit part of an 800-epoch run", "refit_epochs": args.epochs or REFIT_EPOCHS,
                  "push_record": str(push_record_path(arm))})


def cmd_cont(args):
    arm = cont_arm(args.env, args.rep, args.k)
    copy_bank(args.env, args.rep, args.k, arm.placement)
    src = Arm(args.env, args.rep, "plain", "kmeans", int(args.k))
    wp = v16.weights_path(src)
    if not wp.exists():
        raise SystemExit("missing fixed arm weights %s" % wp)
    w = [np.asarray(x) for x in pickle.load(open(wp, "rb"))]
    _train(arm, args.epochs or CONT_EPOCHS, "cont", args,
           init_weights=(w, {"source": str(wp), "source_arm": src.arm_id}),
           extra={"budget": "fixed arm continued: 800 + %d epochs" % (args.epochs or CONT_EPOCHS)})


# ---------------------------------------------------------------------------
# Push: snap (E2, E3), merge and necessity pruning (E3)
# ---------------------------------------------------------------------------

def _inverse_labels(layer, A):
    """Unbounded label values whose soft clip equals A (v16.assign_labels' inverse, returned instead of set)."""
    bij = layer.softclip.softclip
    rel = (np.asarray(A, np.float64) - (-5.0)) / 10.0
    return (-5.0 + 10.0 * np.asarray(bij.inverse(rel.astype(np.float32)))).astype(np.float32)


def _fixed_gym(env, rep, bank_path, world, weights, editable):
    v16.install_layer("plain", False, "unw", editable)
    gym = v16.build_gym(Arm(env, rep, "plain", "push", 0), bank_path)
    gym(repro.slice_tree(world.tf_data, 0, 64))
    gym.set_weights([np.asarray(w) for w in weights])
    return gym


def _U(gym, world) -> float:
    return float(repro.run_gym(gym, world)["utility"].astype(np.float64).mean())


def _merge_prune(env, rep, world, P, scaler, labels_u, s1, s2, work: Path, samples):
    """E3 at the push, on the training paths only."""
    rec = {"K_snapped": int(len(P))}
    tmp = work / "_dup.pkl"
    v16.save_pickle(tmp, {"prototypes": P, "scaler": scaler})
    g = _fixed_gym(env, rep, tmp, world, [labels_u, s1, s2], editable=False)
    A = g.agent.proto_layer.prototype_actions.numpy().astype(np.float64)
    rec["U_snapped_train"] = _U(g, world)
    uniq, inv = np.unique(P, axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    Am = np.stack([A[inv == gi].mean(0) for gi in range(len(uniq))])
    rec["K_unique"] = int(len(uniq))
    tmp2 = work / "_merged.pkl"
    v16.save_pickle(tmp2, {"prototypes": uniq, "scaler": scaler})
    um = _inverse_labels(g.agent.proto_layer, Am)
    gm = _fixed_gym(env, rep, tmp2, world, [um, s1, s2], editable=True)
    layer = gm.agent.proto_layer
    rec["merged_label_check"] = float(np.abs(layer.prototype_actions.numpy() - Am).max())
    U0 = _U(gm, world)
    rec["U_merged_train"] = U0
    dh = v16.load_dh(env, rep, world)
    m = v16.M_REL * abs(_U(dh, world))
    budget = PRUNE_BUDGET_M * m
    rec.update(m_train=m, budget=budget)
    K = len(uniq)
    cost = np.zeros(K)
    for k in range(K):
        v16.set_edit(layer, drop=[k])
        cost[k] = U0 - _U(gm, world)                       # > 0: removing prototype k lowers utility
    order = [int(i) for i in np.lexsort((np.arange(K), cost))]
    dropped, trace = [], []
    for k in order:
        if K - len(dropped) - 1 < MIN_KEEP:
            break
        v16.set_edit(layer, drop=dropped + [k])
        c = U0 - _U(gm, world)
        if c > budget:
            trace.append({"k": k, "cum_cost_m": c / m, "stopped": True})
            break
        dropped.append(k)
        trace.append({"k": k, "cum_cost_m": c / m})
    v16.set_edit(layer)
    keep = [i for i in range(K) if i not in set(dropped)]
    Pf, Af = uniq[keep], Am[keep]
    v16.set_edit(layer, drop=dropped)
    U_masked = _U(gm, world)
    v16.set_edit(layer)
    tmp3 = work / "_pruned.pkl"
    v16.save_pickle(tmp3, {"prototypes": Pf, "scaler": scaler})
    uf = _inverse_labels(layer, Af)
    gf = _fixed_gym(env, rep, tmp3, world, [uf, s1, s2], editable=False)
    U_final = _U(gf, world)
    rec.update(K_final=int(len(Pf)), dropped=dropped, drop_one_cost_over_m=[float(c / m) for c in cost],
               trace=trace, U_pruned_masked_train=U_masked, U_pruned_rebuilt_train=U_final,
               rebuilt_minus_masked=float(U_final - U_masked), cum_cost_over_m=float((U0 - U_final) / m))
    if abs(U_final - U_masked) > 1e-6 * max(1.0, abs(U_masked)) and not samples:
        raise SystemExit("pruned bank does not reproduce the masked policy (%g)" % (U_final - U_masked))
    for t in (tmp, tmp2, tmp3):
        t.unlink(missing_ok=True)
    return Pf, uf, rec


def cmd_push(args):
    v16.register_rep(args.rep)
    env, rep, tag, k = args.env, args.rep, args.tag, int(args.k)
    src, tgt = move_arm(env, rep, tag, k), refit_arm(env, rep, tag, k)
    bp, ip, rp = v16.arm_bank(tgt), init_path(tgt), push_record_path(tgt)
    if bp.exists() and ip.exists() and not args.force:
        print("exists:", bp)
        return
    if not (v16.arm_dir(src) / "metadata.json").exists():
        raise SystemExit("the moving arm is not trained: %s" % v16.arm_dir(src))
    repro.setup(args.threads)
    world, _, _, _ = v16.make_worlds(env, rep, args.samples)
    gym = v16.load_arm(src, world)                        # the moving arm, its best training-loss weights
    layer = gym.agent.proto_layer
    scaler = pickle.load(open(v16.arm_bank(src), "rb"))["scaler"]
    if pool_kind(env) == "own":
        X = v15.dh_states(env, gym, world)[0]             # states this moving policy visits on its training paths
    else:
        X = v15.dh_states(env, v16.load_dh(env, rep, world), world)[0]
    pool = np.unique(scaler.transform(X), axis=0)
    p = layer.current_prototypes().numpy().astype(np.float64)
    j, dist = v15.nearest_rows(p, pool)
    P = pool[j]
    W = [np.asarray(w) for w in pickle.load(open(v16.weights_path(src), "rb"))]
    lm = v16.weight_layout(True, "unw")
    labels_u, s1, s2 = W[lm.index("labels")], W[lm.index("s1")], W[lm.index("s2")]
    rec = {"source_arm": src.arm_id, "source_dir": str(v16.arm_dir(src)), "pool": pool_kind(env), "pool_states": int(len(pool)),
           "K": k, "n_unique_snapped": int(len(np.unique(j))), "dist_median": float(np.median(dist)), "dist_max": float(dist.max()),
           "made": time.strftime("%Y-%m-%d %H:%M:%S")}
    if tag == "e3":
        P, labels_u, prec = _merge_prune(env, rep, world, P, scaler, labels_u, s1, s2, bp.parent, args.samples)
        rec["prune"] = prec
    v16.save_pickle(bp, {"prototypes": P, "scaler": scaler, "source_arm": src.arm_id, "source_dir": str(v16.arm_dir(src)),
                         "pool": pool_kind(env), "n_unique": int(len(np.unique(P, axis=0))), "tag": tag})
    v16.save_pickle(ip, [labels_u, s1, s2])
    repro.write_json(rp, rec)
    print(json.dumps({x: y for x, y in rec.items() if x != "prune"}, indent=1))
    if "prune" in rec:
        pr = rec["prune"]
        print("E3: %d snapped -> %d unique -> %d kept; cumulative training cost %.3f m (budget %.2f m)" % (
              pr["K_snapped"], pr["K_unique"], pr["K_final"], pr["cum_cost_over_m"], PRUNE_BUDGET_M))


# ---------------------------------------------------------------------------
# Retest: Phase 5 models on fresh paths
# ---------------------------------------------------------------------------

def p5_arms(env: str) -> dict:
    A = Arm
    R = lambda a: v16.resolve(a)[0]
    if env == "bs":
        return {"fixed10": A("bs", "x", "plain", "kmeans", 10), "fixed30": A("bs", "x", "plain", "kmeans", 30),
                "fixed100": A("bs", "x", "plain", "kmeans", 100), "moving10": A("bs", "x", "plain", "kmeans", 10, True, 0.1),
                "moving30": A("bs", "x", "plain", "kmeans", 30, True, 0.1), "final10": R(A("bs", "x", "plain", "final", 10)),
                "final30": R(A("bs", "x", "plain", "final", 30)), "beststatic30": R(A("bs", "x", "plain", "beststatic", 30)),
                "tfmoving30": A("bs", "x", "plain", "tfk", 30, True, 0.1), "tfown30": A("bs", "x", "plain", "tfown", 30)}
    return {"fixed50": R(A("sv", "x", "plain", "kmeans", 50, init="auto", metric="auto")),
            "moving50": R(A("sv", "x", "plain", "kmeans", 50, True, 0.1, init="auto", metric="auto")),
            "final50": R(A("sv", "x", "plain", "final", 50, init="auto", metric="auto")),
            "beststatic50": R(A("sv", "x", "plain", "beststatic", 50, init="auto", metric="auto")),
            "fixed500": A("sv", "x", "plain", "kmeans", 500), "mlp100": A("sv", "x", "mlp", "kmeans", 100)}


def cmd_retest(args):
    v16.register_rep(args.rep)
    env, rep = args.env, args.rep
    out_dir = v16.ROOT / env / rep / "retest"
    done = out_dir / "retest.json"
    if done.exists() and not args.force:
        print("exists:", done)
        return
    repro.setup(args.threads)
    world, _, val_seed, _ = v16.make_worlds(env, rep, args.samples)
    seed, n = RETEST[env]
    if seed in USED_SEEDS or seed in (repro.REPLICATES[rep]["world_seed"], val_seed):
        raise SystemExit("retest seed %d was used before" % seed)
    test = world.clone(seed=int(seed), samples=int(2000 if args.samples else n))
    dh = v16.load_dh(env, rep, world)
    r_dh = repro.run_gym(dh, test)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "dh.npz", utility=r_dh["utility"].astype(np.float32))
    res = {"seed": seed, "samples": int(test.nSamples), "dh": repro.model_metrics(r_dh), "arms": {}}
    tags = args.arms.split(",") if args.arms else list(p5_arms(env))
    for tag in tags:
        arm = replace(p5_arms(env)[tag], rep=rep)
        gym = v16.load_arm(arm, world)
        r = repro.run_gym(gym, test)
        rec = {"arm_id": arm.arm_id, "ph": repro.model_metrics(r), "ph_minus_dh": repro.summarize_pair(r, r_dh)}
        rec["rel_gap"] = rec["ph_minus_dh"]["mean_utility_diff"] / abs(res["dh"]["mean_utility"])
        res["arms"][tag] = rec
        np.savez_compressed(out_dir / f"{arm.arm_id}.npz", utility=r["utility"].astype(np.float32))
        print("%-13s %-28s retest gap %+.2f%%" % (tag, arm.arm_id, 100 * rec["rel_gap"]))
    res["environment"] = repro.environment_record()
    repro.write_json(done, res)


# ---------------------------------------------------------------------------
# Registered analysis (STAGE_LOG 2026-11-23)
# ---------------------------------------------------------------------------

def new_arms(env: str) -> dict:
    if env == "bs":
        return {"e2move30": move_arm("bs", "x", "e2", 30), "e2_30": refit_arm("bs", "x", "e2", 30),
                "e3move100": move_arm("bs", "x", "e3", 100), "e3": refit_arm("bs", "x", "e3", 100),
                "cont30": cont_arm("bs", "x", 30), "cont100": cont_arm("bs", "x", 100)}
    return {"e2move50": move_arm("sv", "x", "e2", 50), "e2_50": refit_arm("sv", "x", "e2", 50), "cont50": cont_arm("sv", "x", 50)}


FAMILY = {"bs": {"E2": [("E2a", "e2_30", "fixed30"), ("E2b", "e2_30", "fixed100")],
                 "B": [("B1", "final30", "cont30"), ("B2", "final30", "cont100")],
                 "E3": [("E3a", "e3", "fixed100")]},
          "sv": {"E2": [("E2a", "e2_50", "fixed50"), ("E2b", "e2_50", "fixed500")],
                 "B": [("B1", "final50", "cont50")]}}
PRIMARY = {"bs": ("e2_30", "fixed30"), "sv": ("e2_50", "fixed50")}
NONINF = {"bs": [("e2_30", "final30"), ("e3", "final30")], "sv": [("e2_50", "final50")]}
DESCRIPTIVE = {"bs": [("cont30", "fixed30"), ("cont100", "fixed100"), ("e2move30", "moving30"), ("e2_30", "e2move30"),
                      ("e3", "final30"), ("e2_30", "final30"), ("final30", "fixed100"), ("e3move100", "fixed100")],
               "sv": [("cont50", "fixed50"), ("e2move50", "moving50"), ("e2_50", "e2move50"), ("e2_50", "final50")]}
FAITH = [("i", "x1c_self_err_over_s"), ("ii", "frac_labels_outside_dh_range"), ("iii", "x1a_top3_err_over_s")]
FAITH_PAIRS = [("e2_30", "fixed100"), ("e3", "fixed100"), ("final30", "cont100")]     # BS, lower is better, >= 6 of 8


def _holm(p):
    p = np.asarray(p, float)
    order, run, out = np.argsort(p), 0.0, np.empty(len(p))
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        out[j] = run
    return out


def cmd_analyze(args):
    from scipy import stats as ss
    reps = list(v16.C2)
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "set": "confirm2", "reps": reps, "worlds": {}, "missing": []}
    for env in ("bs", "sv"):
        arms = {**p5_arms(env), **new_arms(env)}

        def rows(tag, source="confirm2"):
            a = arms[tag]
            vals = []
            for r in reps:
                if source == "confirm2":
                    x = v16.arm_row(replace(a, rep=r), "confirm2")
                else:
                    p = v16.ROOT / env / r / "retest" / "retest.json"
                    x = None
                    if p.exists():
                        z = json.load(open(p))
                        if tag in z["arms"]:
                            x = {"ph": z["arms"][tag]["ph"]["mean_utility"], "dh": z["dh"]["mean_utility"],
                                 "rel_gap": z["arms"][tag]["rel_gap"]}
                if x is None:
                    out["missing"].append(f"{env}/{r}/{tag}/{source}")
                    return None
                vals.append(x)
            return vals

        def diff(a, b, source="confirm2"):
            ra, rb = rows(a, source), rows(b, source)
            if ra is None or rb is None:
                return None
            d = {r: xa["ph"] - xb["ph"] for r, xa, xb in zip(reps, ra, rb)}
            m_abs = v16.M_REL * float(np.mean([abs(x["dh"]) for x in ra]))
            st = v16.stats(d, m_abs)
            x = np.array(list(d.values()))
            st["t_p"] = float(ss.ttest_1samp(x, 0.0, alternative="greater").pvalue)
            st["sign_p"] = float(ss.binomtest(int((x > 0).sum()), len(x), 0.5, alternative="greater").pvalue)
            st["non_inferior"] = bool(st["lower90"] > -m_abs)
            st["m_abs"] = m_abs
            st["mean_pct"] = 100 * st["mean"] / (m_abs / v16.M_REL)
            st["lower90_pct"] = 100 * st["lower90"] / (m_abs / v16.M_REL)
            return st

        w = {"within": {}, "families": {}, "noninferiority": {}, "descriptive": {}, "retest": {}}
        for tag in arms:
            rs = rows(tag)
            if rs is not None:
                g = [x["rel_gap"] for x in rs]
                w["within"][tag] = {"arm": arms[tag].arm_id, "mean_pct": 100 * float(np.mean(g)), "median_pct": 100 * float(np.median(g)),
                                    "within_0.4pct": int(sum(x >= -v16.M_REL for x in g)), "n": len(g), "by_rep_pct": [100 * x for x in g]}
        a, b = PRIMARY[env]
        st = diff(a, b)
        if st is not None:
            G = -float(np.mean([x["ph"] - x["dh"] for x in rows(b)]))
            st["primary_met"] = v16.primary_met(st, G, st["m_abs"])
            st["G_pct"] = 100 * G / (st["m_abs"] / v16.M_REL)
        w["primary"] = {"a": a, "b": b, **(st or {"missing": True})}
        for fam, items in FAMILY[env].items():
            res = [(lab, a, b, diff(a, b)) for lab, a, b in items]
            if all(x[3] is not None for x in res):
                hp = _holm([x[3]["t_p"] for x in res])
                w["families"][fam] = {lab: {"a": a, "b": b, **st, "holm_p": float(h), "paired_rule": bool(st["lower90"] > 0 and st["n_positive"] >= 6)}
                                      for (lab, a, b, st), h in zip(res, hp)}
            else:
                w["families"][fam] = {"missing": True}
        for a, b in NONINF[env]:
            w["noninferiority"][f"{a}-{b}"] = diff(a, b) or {"missing": True}
        for a, b in DESCRIPTIVE[env]:
            w["descriptive"][f"{a}-{b}"] = diff(a, b) or {"missing": True}
        # fresh-path retest of the Phase 5 models: the registered Phase 5 verdicts, recomputed
        p5prim = {"bs": ("final30", "fixed30"), "sv": ("final50", "fixed50")}[env]
        p5fam = {"bs": [("S1", "final30", "fixed30"), ("S2", "final30", "beststatic30"), ("S3", "final30", "fixed100"),
                        ("S4", "moving10", "fixed100"), ("S5", "final10", "fixed10")],
                 "sv": [("S1", "final50", "fixed50"), ("S2", "final50", "beststatic50"), ("S3", "final50", "fixed500")]}[env]
        rt = {"within": {}}
        for tag in p5_arms(env):
            rs = rows(tag, "retest")
            if rs is not None:
                g = [x["rel_gap"] for x in rs]
                rt["within"][tag] = {"mean_pct": 100 * float(np.mean(g)), "within_0.4pct": int(sum(x >= -v16.M_REL for x in g))}
        st = diff(*p5prim, source="retest")
        if st is not None:
            G = -float(np.mean([x["ph"] - x["dh"] for x in rows(p5prim[1], "retest")]))
            st["primary_met"] = v16.primary_met(st, G, st["m_abs"])
        rt["primary"] = st or {"missing": True}
        res = [(lab, a, b, diff(a, b, "retest")) for lab, a, b in p5fam]
        if all(x[3] is not None for x in res):
            hp = _holm([x[3]["t_p"] for x in res])
            rt["family"] = {lab: {"a": a, "b": b, "mean_pct": st["mean_pct"], "lower90_pct": st["lower90_pct"],
                                  "n_positive": st["n_positive"], "holm_p": float(h)} for (lab, a, b, st), h in zip(res, hp)}
        w["retest"] = rt
        # faithfulness (random-subsample readouts on confirm2): new real-state banks against fixed K=100
        faith = {}
        if env == "bs":
            for tag, ref in FAITH_PAIRS:
                fa, fb = arms[tag].arm_id, arms[ref].arm_id
                for lab, metric in FAITH:
                    va, vb = [], []
                    for r in reps:
                        pa, pb = v16.ROOT / env / r / "faithful" / f"{fa}_rand.json", v16.ROOT / env / r / "faithful" / f"{fb}_rand.json"
                        if pa.exists() and pb.exists():
                            va.append(json.load(open(pa))[metric])
                            vb.append(json.load(open(pb))[metric])
                    wins = int(sum(x < y for x, y in zip(va, vb)))
                    faith[f"{tag}-{ref}:{lab}"] = {"metric": metric, "n": len(va), "lower_in": wins, "a_mean": float(np.mean(va)) if va else None,
                                             "b_mean": float(np.mean(vb)) if vb else None, "holds": bool(len(va) == len(reps) and wins >= 6)}
            ks = []
            for r in reps:
                bp = v16.arm_bank(replace(arms["e3"], rep=r))
                ks.append(int(len(pickle.load(open(bp, "rb"))["prototypes"])) if bp.exists() else None)
            w["e3_K_final"] = ks
            within = w["within"].get("e3", {}).get("within_0.4pct")
            if None not in ks and within is not None:
                w["e3_success"] = bool(within >= 6 and sum(k <= 50 for k in ks) >= 6)
        tab = {}
        for tag in arms:
            vals = [json.load(open(p)) for r in reps for p in [v16.ROOT / env / r / "faithful" / f"{arms[tag].arm_id}_rand.json"] if p.exists()]
            if vals:
                tab[tag] = {"n": len(vals), **{k: float(np.mean([v[k] for v in vals])) for k in
                                               ("K", "x1c_self_err_over_s", "frac_labels_outside_dh_range", "x1a_top3_err_over_s",
                                                "effective_prototypes", "x1d_usage_harm_spearman", "x1e_top1_unchanged") if k in vals[0]}}
        w["faithfulness"] = faith
        w["faithfulness_tables"] = tab
        out["worlds"][env] = w
    repro.write_json(v16.summary_dir() / "e23.json", out)
    for env, w in out["worlds"].items():
        print(f"== {env.upper()} (c9-c16, confirm2) ==")
        for tag, v in w["within"].items():
            print("  %-13s %-28s mean %+.2f%%  median %+.2f%%  within 0.4%%: %d/%d" % (tag, v["arm"], v["mean_pct"], v["median_pct"],
                  v["within_0.4pct"], v["n"]))
        p = w["primary"]
        if "missing" not in p:
            print("  PRIMARY %s-%s: %+.3f%% (lo90 %+.3f%%, %d/8) -> %s" % (p["a"], p["b"], p["mean_pct"], p["lower90_pct"], p["n_positive"],
                  "MET" if p["primary_met"] else "not met"))
        for fam, items in w["families"].items():
            for lab, v in items.items():
                if isinstance(v, dict):
                    print("  %s %s-%s: %+.3f%% (lo90 %+.3f%%, %d/8) t p=%.2g Holm p=%.2g" % (lab, v["a"], v["b"], v["mean_pct"],
                          v["lower90_pct"], v["n_positive"], v["t_p"], v["holm_p"]))
        for lab, v in list(w["noninferiority"].items()) + list(w["descriptive"].items()):
            if "mean_pct" in v:
                print("  %-22s %+.3f%% (lo90 %+.3f%%, %d/8)%s" % (lab, v["mean_pct"], v["lower90_pct"], v["n_positive"],
                      " NI" if v["non_inferior"] else ""))
        rt = w["retest"]
        if "mean_pct" in rt.get("primary", {}):
            print("  RETEST primary: %+.3f%% (lo90 %+.3f%%, %d/8) -> %s" % (rt["primary"]["mean_pct"], rt["primary"]["lower90_pct"],
                  rt["primary"]["n_positive"], "MET" if rt["primary"]["primary_met"] else "not met"))
        for lab, v in rt.get("family", {}).items():
            print("  RETEST %s %s-%s: %+.3f%% (lo90 %+.3f%%, %d/8) Holm p=%.2g" % (lab, v["a"], v["b"], v["mean_pct"], v["lower90_pct"],
                  v["n_positive"], v["holm_p"]))
        for tag, v in rt.get("within", {}).items():
            print("  RETEST %-13s mean %+.2f%%  within 0.4%%: %d/8" % (tag, v["mean_pct"], v["within_0.4pct"]))
        for lab, v in w.get("faithfulness", {}).items():
            print("  faithfulness %s %s: lower in %d/%d -> %s [%s vs %s]" % (lab, v["metric"], v["lower_in"], v["n"],
                  "HOLDS" if v["holds"] else "fails/incomplete", v["a_mean"], v["b_mean"]))
        if "e3_K_final" in w:
            print("  E3 K_final:", w["e3_K_final"], "success:", w.get("e3_success"))
    if out["missing"]:
        print("missing (%d):" % len(set(out["missing"])), sorted(set(out["missing"]))[:12], "...")
    print("written:", v16.summary_dir() / "e23.json")


# ---------------------------------------------------------------------------
# Job lines
# ---------------------------------------------------------------------------

def _e(sub, **kw):
    flags = " ".join(f"--{k} {v}" for k, v in kw.items() if v is not None)
    root = f" --root '{v16.ROOT}'" if v16.ROOT != v16.REPO / ".deephedging_real_runs" / "v16" else ""
    return f'cd "{HERE}" && {PY} e23.py {sub} {flags}{root}'


def _v(sub, **kw):
    flags = []
    for k, v in kw.items():
        if v is True:
            flags.append(f"--{k}")
        elif v is not None and v is not False:
            flags.append(f"--{k} {v}")
    root = f" --root '{v16.ROOT}'" if v16.ROOT != v16.REPO / ".deephedging_real_runs" / "v16" else ""
    return f'cd "{HERE}" && {PY} v16.py {sub} ' + " ".join(flags) + root


def jobs() -> list[str]:
    L = []

    def ln(name, deps, *cmds):
        L.append("\t".join([name, ",".join(deps) if deps else "-", " && ".join(cmds)]))

    def chain(env, tag, k):
        mv, rf = move_arm(env, "x", tag, k), refit_arm(env, "x", tag, k)
        for rep in v16.C2:
            ln(f"{tag}-move-{env}-{rep}", [], _e("move", env=env, rep=rep, tag=tag, k=k),
               _v("evaluate", env=env, rep=rep, placement=mv.placement, k=k, moving=True, step=f"{STEP:g}"))
        for rep in v16.C2:
            ln(f"{tag}-push-{env}-{rep}", [f"{tag}-move-{env}-{rep}"], _e("push", env=env, rep=rep, tag=tag, k=k))
            ln(f"{tag}-refit-{env}-{rep}", [f"{tag}-push-{env}-{rep}"], _e("refit", env=env, rep=rep, tag=tag, k=k),
               _v("evaluate", env=env, rep=rep, placement=rf.placement, k=k),
               _v("faithful", env=env, rep=rep, placement=rf.placement, k=k))

    def cont(env, k):
        for rep in v16.C2:
            ln(f"cont-{env}-{rep}-k{k}", [], _e("cont", env=env, rep=rep, k=k), _v("evaluate", env=env, rep=rep, placement="kmcont", k=k),
               _v("faithful", env=env, rep=rep, placement="kmcont", k=k))

    chain("bs", "e2", 30)
    cont("bs", 100)
    chain("sv", "e2", 50)
    cont("sv", 50)
    chain("bs", "e3", 100)
    cont("bs", 30)
    for env in ("bs", "sv"):
        for rep in v16.C2:
            ln(f"retest-{env}-{rep}", [], _e("retest", env=env, rep=rep))
    names = [x.split("\t")[0] for x in L]
    ln("e23-analyze", names, _e("analyze"))
    return L


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["move", "push", "refit", "cont", "retest", "analyze", "jobs"])
    p.add_argument("--env", choices=["bs", "sv"])
    p.add_argument("--rep", default=None)
    p.add_argument("--tag", choices=["e2", "e3"], default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None, help="smoke tests only (defaults: move 600, refit 200, cont 800)")
    p.add_argument("--samples", type=int, default=None, help="smoke tests only")
    p.add_argument("--arms", default=None, help="retest: comma-separated tags (smoke tests)")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--root", default=None)
    a = p.parse_args(argv)
    if a.root:
        v16.ROOT = Path(a.root).resolve()
    if a.command in ("move", "push", "refit") and (a.tag is None or a.k is None or a.env is None or a.rep is None):
        raise SystemExit("--env, --rep, --tag and --k are required")
    if a.command in ("move", "push", "refit") and (a.tag, a.env) not in PUSHED:
        raise SystemExit("no %s arm in %s" % (a.tag, a.env))
    if a.rep is not None and a.rep not in v16.C2:
        raise SystemExit("E2/E3, cont and retest run on c9-c16 only")
    if a.command == "jobs":
        print("\n".join(jobs()))
        return
    {"move": cmd_move, "push": cmd_push, "refit": cmd_refit, "cont": cmd_cont, "retest": cmd_retest,
     "analyze": cmd_analyze}[a.command](a)


if __name__ == "__main__":
    main()
