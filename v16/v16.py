"""V16: compact, faithful and self-contained prototype hedges.

Plan: ``docs/V16_EXPERIMENT_PLAN.md`` (draft v2, approved 2026-11-19). Log:
``docs/reports/v16-2026-11-19/STAGE_LOG.md``.

V15 is imported unchanged. V15 artifacts (DH agents, banks, arms) are read only. Everything new is
written under ``.deephedging_real_runs/v16`` (``--root`` for smoke tests).

Arms (``--layer plain|mlp``, ``--placement``, ``--k``, ``--moving --step``):
    --init std|ls|auto     labels from N(0, 0.05^2) (paper) or the bounded least-squares fit to DH's
                           actions on the bank (Phase 1); auto = the Phase 1 selection
    --metric unw|fw|auto   unweighted distance (paper's plain layer) or learned positive per-feature
                           weights exp(w), w = 0 at the start (Phase 1); auto = the Phase 1 selection
    placements:
      kmeans | random      as V15 (V15 banks where they exist)
      snap | snapw         DH-state snap of the moving k-means arm; cold refit | warm-start refit
      pak | kcenter        Phase 2 static banks (policy-aware k-means, selected lambda; k-center)
      beststatic           the Phase 2 selection between pak and kcenter
      own                  Phase 4a: moving k-means arm snapped to states its own policy visits;
                           warm-start refit
      tfk | tfown          Phase 4b: teacher-free k-means on BS delta-hedge states; own-state
                           snap of the moving tfk arm with warm-start refit
      final                Phase 5: the Phase 4a selection (own or snapw)
Every trained arm also keeps its best-validation weights (a readout; the paper's best-training-loss
weights stay primary).

Replicates: paper, r1-r4 (development); c1-c8 (V15 Stage 4); c9-c16 (Phase 5, new seeds and a new
test seed); k0-<base> and k20-<base> (Phase 3: BS with spot cost 0 and 0.002, base in paper/r1/r2;
same price paths as the base replicate).
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "v15"))
import v15  # noqa: E402  (V15 helpers; V15 itself is not modified)

repro = v15.repro
PY = v15.PY
V15_ROOT = v15.ROOT                                   # read only
ROOT = REPO / ".deephedging_real_runs" / "v16"       # --root overrides (smoke tests)
EPOCHS = 800
M_REL = 0.004

DEV_REPS = ["paper", "r1", "r2", "r3", "r4"]
C1 = dict(v15.CONFIRM_REPLICATES)                                                  # c1-c8 (V15 Stage 4)
C2 = {f"c{i}": dict(world_seed=1200 + i, tf_seed=2200 + i) for i in range(9, 17)}  # c9-c16 (Phase 5)
C2_TEST = {"bs": (20261141, 100_000), "sv": (20261142, 100_000)}
COST = {"k0": 0.0, "k20": 0.002}                       # Phase 3 BS spot-cost variants (default 0.0002)
COST_BASE = ["paper", "r1", "r2"]
SIMPLE = [("std", "unw"), ("ls", "unw"), ("std", "fw"), ("ls", "fw")]     # Phase 1 order of simplicity
WARM = ("snapw", "own", "tfown")                       # refit arms that start from their source arm


# ---------------------------------------------------------------------------
# Replicates and worlds
# ---------------------------------------------------------------------------

def is_cost(rep: str) -> bool:
    return "-" in rep and rep.split("-", 1)[0] in COST and rep.split("-", 1)[1] in COST_BASE


def is_v15_rep(rep: str) -> bool:
    return rep in DEV_REPS or rep in C1


def all_reps():
    return DEV_REPS + list(C1) + list(C2) + [f"{c}-{b}" for c in COST for b in COST_BASE]


def register_rep(rep: str):
    """Make a replicate known to the Stage 0 helpers in this process only (as V15 does for c1-c8)."""
    if rep in C1:
        repro.REPLICATES[rep] = C1[rep]
    elif rep in C2:
        repro.REPLICATES[rep] = C2[rep]
    elif is_cost(rep):
        repro.REPLICATES[rep] = dict(repro.REPLICATES[rep.split("-", 1)[1]])


_world_config0 = repro.world_config


def _world_config(config, env, rep, samples):
    _world_config0(config, env, rep, samples)
    if is_cost(rep):
        if env != "bs":
            raise SystemExit("cost variants are BS worlds")
        config.world.cost_s = float(COST[rep.split("-", 1)[0]])


repro.world_config = _world_config                    # build_worlds and cmd_train look it up at call time


def dh_profile(rep: str) -> str:
    if rep in DEV_REPS:
        return v15.STAGE0
    if rep in C1:
        return str(V15_ROOT / "confirm_dh")
    if rep in C2:
        return str(ROOT / "confirm_dh")
    if is_cost(rep):
        return str(ROOT / "dh_cost")
    raise SystemExit("unknown replicate %s" % rep)


def eval_sets(env: str, rep: str) -> dict:
    if rep in C1:
        return {"confirm": v15.CONFIRM_TEST[env]}
    if rep in C2:
        return {"confirm2": C2_TEST[env]}
    return {"dev": v15.DEV[env], "test": v15.TEST[env]}      # development and cost replicates


def make_worlds(env: str, rep: str, samples):
    """Training world and its validation world, with the validation seed drawn exactly as the authors'
    trainer setup does (world.clone right after the world is built), but recorded."""
    from cdxbasics.config import Config
    from deephedging.world import SimpleWorld_Spot_ATM
    config = Config()
    repro.world_config(config, env, rep, samples)
    world = SimpleWorld_Spot_ATM(config.world)
    val_seed = int(np.random.randint(0, 0x7FFFFFFF))
    val_world = world.clone(seed=val_seed, samples=world.nSamples // 10)
    return world, val_world, val_seed, config


def load_dh(env: str, rep: str, world):
    return repro.load_trained("dh", dh_profile(rep), env, rep, world)


def dh_eval(env: str, rep: str, set_name: str, dh, test) -> dict:
    """Per-path DH results on an evaluation set: V15's cache where it exists, else cached under ROOT."""
    p15 = V15_ROOT / env / rep / f"dh_eval_{set_name}.npz"
    if is_v15_rep(rep) and p15.exists():
        z = np.load(p15)
        return {k: z[k] for k in z.files}
    path = ROOT / env / rep / f"dh_eval_{set_name}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    r = repro.run_gym(dh, test)
    out = {k: r[k] for k in ("utility", "utility0", "gains", "cost")}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)
    return out


# ---------------------------------------------------------------------------
# Arms, banks and selections
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Arm:
    env: str
    rep: str
    layer: str
    placement: str
    k: int
    moving: bool = False
    step: float = 1.0
    init: str = "std"
    metric: str = "unw"

    @property
    def variant(self) -> str:
        return ("" if self.init == "std" else f"-{self.init}") + ("" if self.metric == "unw" else f"-{self.metric}")

    @property
    def arm_id(self) -> str:
        s = f"{self.layer}-{self.placement}-k{self.k}-" + (f"mov-s{self.step:g}" if self.moving else "fix")
        return s + self.variant

    @property
    def job(self) -> str:
        return f"arm-{self.env}-{self.rep}-{self.arm_id}"


def arm_from_args(a) -> Arm:
    return Arm(a.env, a.rep, a.layer, a.placement, int(a.k), bool(a.moving),
               float(a.step) if a.moving else 1.0, a.init, a.metric)


def summary_dir() -> Path:
    return ROOT / "summary"


def read_selection(name: str) -> dict:
    p = summary_dir() / f"select_{name}.json"
    if not p.exists():
        raise SystemExit("selection %s has not been made yet (%s)" % (name, p))
    return json.load(open(p))


def resolve(arm: Arm) -> tuple[Arm | None, str]:
    """Resolve 'auto' variants and alias placements from the registered selections. Returns (arm, note);
    arm is None when a rule says the arm is not run."""
    note = []
    if arm.init == "auto" or arm.metric == "auto":
        s = read_selection("p1")
        arm = replace(arm, init=s["init"] if arm.init == "auto" else arm.init,
                      metric=s["metric"] if arm.metric == "auto" else arm.metric)
        note.append("variant from select_p1")
    if arm.placement == "beststatic":
        s = read_selection("p2static")
        arm = replace(arm, placement=s["choice"][f"{arm.env}:{arm.k}"])
        note.append("static bank from select_p2static")
    if arm.placement == "final":
        s = read_selection("p4")
        arm = replace(arm, placement=s["final"][arm.env])
        note.append("final real-state model from select_p4")
    if arm.placement in ("tfk", "tfown") and arm.rep in C2:
        s = read_selection("p4")
        if not s["teacher_free_pass"]:
            return None, "teacher-free arms not run in Phase 5 (select_p4: teacher_free_pass false)"
    return arm, "; ".join(note)


def v15_arm_dir(arm: Arm) -> Path:
    return V15_ROOT / arm.env / arm.rep / "arms" / arm.arm_id


def v15_existing(arm: Arm) -> bool:
    """A V15 arm with the same definition (paper init, unweighted, V15 placement, V15 replicate)."""
    return (arm.init == "std" and arm.metric == "unw" and is_v15_rep(arm.rep)
            and arm.placement in ("kmeans", "random", "snap", "snapw")
            and (v15_arm_dir(arm) / "eval.json").exists())


def arm_dir(arm: Arm) -> Path:
    return v15_arm_dir(arm) if v15_existing(arm) else ROOT / arm.env / arm.rep / "arms" / arm.arm_id


def weights_path(arm: Arm, which: str = "best") -> Path:
    if v15_existing(arm):
        v = v15.Arm(arm.env, arm.rep, arm.layer, arm.placement, arm.k, arm.moving, arm.step)
        if which != "best":
            raise SystemExit("V15 arms have no best-validation weights")
        return v15.weights_file(v)
    return arm_dir(arm) / ("best_weights.pkl" if which == "best" else "best_val_weights.pkl")


def bank_file(env: str, rep: str, placement: str, k: int, variant: str = "") -> Path:
    """Read path of a bank (V15's where it exists), else the V16 path (also the write path)."""
    if placement == "snapw":
        placement = "snap"
    if placement == "own" or placement == "tfown":
        pass
    if placement in ("final", "beststatic"):
        raise SystemExit("unresolved placement %s" % placement)
    if not variant and placement in ("kmeans", "random", "snap") and is_v15_rep(rep):
        p15 = v15.bank_path(env, rep, placement, k)
        if p15.exists():
            return p15
    return ROOT / env / rep / "banks" / f"{placement}_k{k}{variant}.pkl"


def arm_bank(arm: Arm) -> Path:
    derived = arm.placement in ("snap", "snapw", "own", "tfown")
    return bank_file(arm.env, arm.rep, arm.placement, arm.k, arm.variant if derived else "")


def source_arm(arm: Arm) -> Arm:
    """The moving arm a derived bank (snap/own/tfown) comes from."""
    base = "tfk" if arm.placement == "tfown" else "kmeans"
    return Arm(arm.env, arm.rep, "plain", base, arm.k, True, 0.1, arm.init, arm.metric)


def save_pickle(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# Layer
# ---------------------------------------------------------------------------

_EDITS = {}          # evaluation-only edit variables per layer instance (kept outside Keras tracking, so the
                     # weight layout is unchanged); read inside the gym's compiled graph at run time


def set_edit(layer, drop=None, topk=None):
    """Faithfulness edits (editable layers only): drop prototypes (logit -1e9) and/or keep the top-k weights,
    renormalised; set_edit(layer) restores the unedited layer."""
    e = _EDITS[id(layer)]
    m = np.zeros(int(layer.prototypes.shape[0]), dtype=np.float32)
    if drop is not None:
        m[list(drop)] = -1e9
    e["mask"].assign(m)
    e["topk"].assign(int(topk or 0))


def install_layer(layer: str, moving: bool, metric: str = "unw", editable: bool = False):
    """V15's layer (same initialisation and forward computation), plus: metric 'fw' (learned positive
    per-feature weights exp(w) on the squared differences, w = 0 at the start, so the initial kernel is
    the paper's) and, for evaluation only (editable=True, never in training), the faithfulness edits:
    keep the top-k weights or drop prototypes, both renormalised (rev_faithful.py's Edited)."""
    import tensorflow as tf
    import deephedging.agents as agents
    from deephedging.layers import ClusteredProtoLayer

    class _Layer(ClusteredProtoLayer):
        is_moving = moving

        def __init__(self, nInst, prototypes, config, name=None):
            super().__init__(nInst, prototypes, config, name=name)
            seed = int(config("v15_init_seed", v15.DEFAULT_TF_SEED, int, "V15 seed of the initial weights"))
            P, D = (int(v) for v in self.prototypes.shape)
            rng = np.random.default_rng(seed)
            self.prototype_actions_unbounded.assign(rng.normal(0.0, 0.05, size=(P, self.nInst)).astype(np.float32))
            del self.pre_mlp
            if layer == "mlp":
                glorot = tf.keras.initializers.GlorotUniform
                self.pre_mlp = tf.keras.Sequential([
                    tf.keras.layers.Dense(32, activation="relu", kernel_initializer=glorot(seed=seed % 2**31 + 1)),
                    tf.keras.layers.Dense(D, kernel_initializer=glorot(seed=seed % 2**31 + 2))])
            if moving:
                self.proto_step = float(config("v15_proto_step", 1.0, float, "V15 prototype step scale s"))
                self.proto_offset = self.add_weight(
                    name="proto_offset", shape=(P, D), initializer="zeros", trainable=True, dtype=tf.float32)
            if metric == "fw":
                self.log_feature_weights = self.add_weight(
                    name="log_feature_weights", shape=(D,), initializer="zeros", trainable=True, dtype=tf.float32)
            if editable:
                _EDITS[id(self)] = {"mask": tf.Variable(np.zeros(P, np.float32), trainable=False),
                                    "topk": tf.Variable(0, dtype=tf.int32, trainable=False)}

        def current_prototypes(self):
            if moving:
                return self.prototypes + self.proto_step * self.proto_offset
            return self.prototypes

        def similarity_weights(self, x):
            p = self.current_prototypes()
            if layer == "mlp":
                x = self.pre_mlp(x)
                p = self.pre_mlp(p)
            sq = tf.square(tf.expand_dims(x, axis=1) - tf.expand_dims(p, axis=0))     # [B, P, D]
            if metric == "fw":
                sq = sq * tf.exp(self.log_feature_weights)
            logits = -tf.reduce_sum(sq, axis=2)
            if not editable:
                return tf.nn.softmax(logits, axis=1)
            e = _EDITS[id(self)]
            w = tf.nn.softmax(logits + e["mask"][None, :], axis=1)

            def _topk():
                kk = e["topk"]
                vals, idx = tf.math.top_k(w, k=kk)
                vals = vals / tf.reduce_sum(vals, axis=1, keepdims=True)
                rows = tf.repeat(tf.range(tf.shape(w)[0])[:, None], kk, axis=1)
                return tf.scatter_nd(tf.stack([rows, idx], axis=-1), vals, tf.shape(w, out_type=tf.int32))
            return tf.cond(e["topk"] > 0, _topk, lambda: w)

        def call(self, x):
            w = self.similarity_weights(x)
            bounded = self.softclip(self.prototype_actions_unbounded, self.lbnd, self.ubnd)
            return tf.matmul(w, bounded)

    _Layer.__name__ = f"V16{layer.capitalize()}{'Moving' if moving else 'Fixed'}{metric.upper()}ProtoLayer"
    agents.ClusteredProtoLayer = _Layer
    return _Layer


def gym_config(config, arm: Arm, bank: Path):
    repro.ph_gym_config(config, arm.rep, bank)
    config.gym.user_version = f"v16_{arm.layer}_{'mov' if arm.moving else 'fix'}_{arm.metric}_v1"
    config.gym.agent.v15_init_seed = int(v15.tf_seed(arm.rep))
    if arm.moving:
        config.gym.agent.v15_proto_step = float(arm.step)


def build_gym(arm: Arm, bank: Path):
    from cdxbasics.config import Config
    from deephedging.gym import VanillaDeepHedgingGym
    config = Config()
    gym_config(config, arm, bank)
    return VanillaDeepHedgingGym(config.gym)


def load_arm(arm: Arm, world, which: str = "best", editable: bool = False):
    install_layer(arm.layer, arm.moving, arm.metric, editable)
    gym = build_gym(arm, arm_bank(arm))
    gym(repro.slice_tree(world.tf_data, 0, 64))
    with open(weights_path(arm, which), "rb") as f:
        gym.set_weights(pickle.load(f))
    return gym


def weight_layout(moving: bool, metric: str) -> list[str]:
    return ["labels"] + (["offsets"] if moving else []) + (["logw"] if metric == "fw" else []) + ["s1", "s2"]


# ---------------------------------------------------------------------------
# Least-squares labels (Phase 1 init; also the V15 distillation diagnostic)
# ---------------------------------------------------------------------------

def ls_labels(P, Xs, A, chunk=4096):
    """Bounded least squares of the plain-similarity policy (unweighted kernel) on actions A at states
    Xs, within the layer's action bounds; exactly V15's distillation fit (cmd_diagnose)."""
    from scipy.optimize import minimize
    K = len(P)
    G = np.zeros((K, K))
    b = np.zeros((K, A.shape[1]))

    def sim(q):
        d = ((q[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        d -= d.min(1, keepdims=True)
        e = np.exp(-d)
        return e / e.sum(1, keepdims=True)
    for i in range(0, len(Xs), chunk):
        S = sim(Xs[i:i + chunk])
        G += S.T @ S
        b += S.T @ A[i:i + chunk]
    G /= len(Xs)
    b /= len(Xs)
    lo, hi = -5.0 + 1e-3, 5.0 - 1e-3
    W = np.zeros((K, A.shape[1]))
    for c in range(A.shape[1]):
        r = minimize(lambda w: (0.5 * w @ G @ w - b[:, c] @ w, G @ w - b[:, c]), np.zeros(K), jac=True,
                     method="L-BFGS-B", bounds=[(lo, hi)] * K, options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-12})
        W[:, c] = r.x
    res = np.concatenate([(sim(Xs[i:i + chunk]) @ W - A[i:i + chunk]) for i in range(0, len(Xs), chunk)])
    var = ((A - A.mean(0)) ** 2).sum(1)
    return W, {"r2": float(1 - (res ** 2).sum(1).sum() / var.sum()), "frac_at_bound": float((np.abs(W) > 4.99).mean())}


def assign_labels(layer, W):
    """Set the layer's bounded labels to W through the inverse of its soft clip (as V15 cmd_diagnose)."""
    bij = layer.softclip.softclip
    rel = (W - (-5.0)) / 10.0
    u = -5.0 + 10.0 * np.asarray(bij.inverse(rel.astype(np.float32)))
    layer.prototype_actions_unbounded.assign(u.astype(np.float32))
    return float(np.abs(layer.prototype_actions.numpy() - W).max())


# ---------------------------------------------------------------------------
# Commands: banks
# ---------------------------------------------------------------------------

def dh_pool(env, rep, world, scaler=None):
    dh = load_dh(env, rep, world)
    X, A, path_idx, gains = v15.dh_states(env, dh, world)
    return dh, X, A, path_idx, gains


def _kmeans_medoids(Z, Xs, k, seed=0):
    """V15/paper recipe: k-means, then the member nearest each centroid (in the clustering space)."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    km = KMeans(n_clusters=k, random_state=seed, n_init="auto")
    lab = km.fit_predict(Z)
    out = []
    for c in range(k):
        m = np.where(lab == c)[0]
        if len(m) == 0:
            continue
        i, _ = pairwise_distances_argmin_min(km.cluster_centers_[c].reshape(1, -1), Z[m])
        out.append(Xs[m[i[0]]])
    return np.stack(out)


def _kcenter(U, k):
    """Greedy farthest-point selection over the unique states U (deterministic start: the state nearest
    the mean). Minimises the covering radius greedily (2-approximation)."""
    first = int(np.argmin(((U - U.mean(0)) ** 2).sum(1)))
    chosen = [first]
    d = ((U - U[first]) ** 2).sum(1)
    for _ in range(k - 1):
        j = int(np.argmax(d))
        chosen.append(j)
        d = np.minimum(d, ((U - U[j]) ** 2).sum(1))
    return U[chosen], float(np.sqrt(d.max()))


def delta_hedge_states(world, vol=0.2, strike=1.0):
    """States [holding before the trade, price, time_left] visited by the BS delta hedge (repro's
    bs_delta_hedge) on the world's paths: the teacher-free pool of Phase 4b."""
    from scipy.stats import norm
    spot = world.details.spot_all[:, :-1].astype(np.float64)
    time_left = world.data.features.per_step.time_left.astype(np.float64)
    price = world.data.features.per_step["price"].astype(np.float64)
    d1 = (np.log(spot / strike) + 0.5 * vol * vol * time_left) / (vol * np.sqrt(time_left))
    delta = norm.cdf(d1)
    hold = np.concatenate([np.zeros((delta.shape[0], 1)), delta[:, :-1]], axis=1)
    return np.stack([hold, price, time_left], axis=2).reshape(-1, 3)


def cmd_bank(args):
    """Banks for a replicate: kmeans/random (where V15 has none), pak (lambdas), kcenter, tfk."""
    register_rep(args.rep)
    repro.setup(args.threads)
    from sklearn.preprocessing import StandardScaler
    world, _, _, _ = make_worlds(args.env, args.rep, args.samples)
    ks = [int(v) for v in args.ks.split(",")]
    if args.kind == "tfk":
        if args.env != "bs":
            raise SystemExit("tfk banks are defined for BS worlds (Phase 4b)")
        X = delta_hedge_states(world)
        scaler = StandardScaler().fit(X)
        Xs = scaler.transform(X)
        for k in ks:
            path = bank_file(args.env, args.rep, "tfk", k)
            if path.exists() and not args.force:
                print("exists:", path)
                continue
            protos = _kmeans_medoids(Xs, Xs, k)
            save_pickle(path, {"prototypes": protos, "scaler": scaler, "source": "bs_delta_hedge_states"})
            print("tfk k=%d: %d prototypes, spacing %.3f" % (k, len(protos), v15.nn_spacing(protos)))
        return
    _, X, A, _, _ = dh_pool(args.env, args.rep, world)
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)                                   # the paper's scaler (DH-visited states)
    if is_v15_rep(args.rep) and not args.samples:                  # same scaler as the V15/Stage 0 banks
        ref = pickle.load(open(bank_file(args.env, args.rep, "kmeans", repro.PAPER_K[args.env]), "rb"))["scaler"] \
            if bank_file(args.env, args.rep, "kmeans", repro.PAPER_K[args.env]).exists() else None
        if ref is not None and (np.abs(ref.mean_ - scaler.mean_).max() > 1e-6 or np.abs(ref.scale_ - scaler.scale_).max() > 1e-6):
            raise SystemExit("DH-visited states differ from the V15/Stage 0 extraction")
    for k in ks:
        if args.kind in ("kmeans", "random"):
            path = bank_file(args.env, args.rep, args.kind, k)
            if path.exists() and not args.force:
                print("exists:", path)
                continue
            if args.kind == "kmeans":
                protos = _kmeans_medoids(Xs, Xs, k)
            else:
                unique = np.unique(Xs, axis=0)
                r_ix = all_reps().index(args.rep)
                seed = 60_000 + 1000 * ("bs", "sv").index(args.env) + 100 * r_ix + k
                protos = unique[np.random.default_rng(seed).choice(len(unique), size=k, replace=False)]
            save_pickle(path, {"prototypes": protos, "scaler": scaler})
            print("%s k=%d: %d prototypes, spacing %.3f" % (args.kind, k, len(protos), v15.nn_spacing(protos)))
        elif args.kind == "pak":
            As = (A - A.mean(0)) / A.std(0)
            for lam in [float(v) for v in args.lams.split(",")]:
                path = bank_file(args.env, args.rep, f"pak{lam:g}", k)
                if path.exists() and not args.force:
                    print("exists:", path)
                    continue
                protos = _kmeans_medoids(np.hstack([Xs, lam * As]), Xs, k)
                save_pickle(path, {"prototypes": protos, "scaler": scaler, "lambda": lam})
                print("pak lambda=%g k=%d: %d prototypes, spacing %.3f" % (lam, k, len(protos), v15.nn_spacing(protos)))
        elif args.kind == "kcenter":
            path = bank_file(args.env, args.rep, "kcenter", k)
            if path.exists() and not args.force:
                print("exists:", path)
                continue
            protos, radius = _kcenter(np.unique(Xs, axis=0), k)
            save_pickle(path, {"prototypes": protos, "scaler": scaler, "covering_radius": radius})
            print("kcenter k=%d: covering radius %.3f, spacing %.3f" % (k, radius, v15.nn_spacing(protos)))
        else:
            raise SystemExit("unknown bank kind %s" % args.kind)


def cmd_snapbank(args):
    """Derived bank of a moving arm: snap (DH-visited states), own (states the moving policy itself
    visits on its training paths) or tfown (own states of the moving teacher-free arm)."""
    register_rep(args.rep)
    kind = args.kind
    if kind == "final":                                   # Phase 5: the Phase 4a selection
        kind = {"snapw": "snap", "own": "own"}[read_selection("p4")["final"][args.env]]
    if kind == "tfown" and args.rep in C2 and not read_selection("p4")["teacher_free_pass"]:
        print("skipped: teacher-free arms not run in Phase 5 (select_p4)")
        return
    init, metric = args.init, args.metric
    if "auto" in (init, metric):
        s = read_selection("p1")
        init, metric = (s["init"] if init == "auto" else init), (s["metric"] if metric == "auto" else metric)
    args.kind = kind
    tgt = Arm(args.env, args.rep, "plain", kind, int(args.k), False, 1.0, init, metric)
    path = arm_bank(tgt)
    if path.exists() and not args.force:
        print("exists:", path)
        return
    src = source_arm(tgt)
    if not (arm_dir(src) / "eval.json").exists():
        raise SystemExit("the moving source arm is not evaluated: %s" % arm_dir(src))
    repro.setup(args.threads)
    world, _, _, _ = make_worlds(args.env, args.rep, args.samples)
    gym = load_arm(src, world)
    layer = gym.agent.proto_layer
    bank = pickle.load(open(arm_bank(src), "rb"))
    scaler = bank["scaler"]
    if args.kind == "snap":
        dh = load_dh(args.env, args.rep, world)
        X, _, _, _ = v15.dh_states(args.env, dh, world)
    else:
        X, _, _, _ = v15.dh_states(args.env, gym, world)          # the moving policy's own visited states
    pool = np.unique(scaler.transform(X), axis=0)
    p = layer.current_prototypes().numpy().astype(np.float64)
    j, dist = v15.nearest_rows(p, pool)
    if args.kind == "snap" and not args.samples:                   # same as the evaluated snapped readout
        mv = json.load(open(arm_dir(src) / "eval.json"))["movement"]
        if int(len(np.unique(j))) != mv["n_unique_snapped"] or not np.isclose(
                float(np.median(dist)), mv["dist_to_real_median"], rtol=1e-4, atol=1e-8):
            raise SystemExit("snapped positions differ from the evaluated readout")
    save_pickle(path, {"prototypes": pool[j], "scaler": scaler, "source_arm": src.arm_id,
                       "source_dir": str(arm_dir(src)), "pool": args.kind, "n_unique": int(len(np.unique(j))),
                       "dist_median": float(np.median(dist)), "dist_max": float(dist.max())})
    print("%s k=%s from %s: %d unique, median distance %.4f, max %.4f" % (
        args.kind, args.k, src.arm_id, len(np.unique(j)), float(np.median(dist)), float(dist.max())))


def cmd_diagnose(args):
    """V15's pre-training distillation diagnostic for any bank (written under ROOT)."""
    register_rep(args.rep)
    repro.setup(args.threads)
    out_path = ROOT / args.env / args.rep / "diagnostics" / f"{args.placement}_k{args.k}.json"
    if out_path.exists() and not args.force:
        print("exists:", out_path)
        return
    world, _, _, _ = make_worlds(args.env, args.rep, args.samples)
    dh, X, A, path_idx, gains = dh_pool(args.env, args.rep, world)
    bank = pickle.load(open(bank_file(args.env, args.rep, args.placement, args.k), "rb"))
    P, scaler = np.asarray(bank["prototypes"], dtype=np.float64), bank["scaler"]
    Xs = scaler.transform(X)
    tail = gains[path_idx] <= np.median(gains)
    _, qd = v15.nearest_rows(Xs, P)
    W, st = ls_labels(P, Xs, A)
    install_layer("plain", False)
    arm = Arm(args.env, args.rep, "plain", args.placement, int(args.k))
    gym = build_gym(arm, bank_file(args.env, args.rep, args.placement, args.k))
    gym(repro.slice_tree(world.tf_data, 0, 64))
    check = assign_labels(gym.agent.proto_layer, W)
    seed, n = v15.DEV[args.env]
    dev = world.clone(seed=int(seed), samples=int(args.samples and 2000 or n))
    r = repro.run_gym(gym, dev)
    dh_dev = dh_eval(args.env, args.rep, "dev" if not args.samples else "dev_smoke", dh, dev)
    c_dist, c_dh = repro.cvar_lower(r["gains"]), repro.cvar_lower(dh_dev["gains"])
    rec = {"env": args.env, "rep": args.rep, "placement": args.placement, "k": int(args.k), "n_states": int(len(Xs)),
           "spacing": v15.nn_spacing(P), "quant_err_mean": float((qd ** 2).mean()),
           "quant_err_tail": float((qd[tail] ** 2).mean()), "distill_r2": st["r2"],
           "distill_frac_at_bound": st["frac_at_bound"], "distill_actions_check": check,
           "distill_cvar50_dev": c_dist, "dh_cvar50_dev": c_dh, "distill_gap_dev": c_dist - c_dh,
           "distill_gap_rel_dev": (c_dist - c_dh) / abs(c_dh), "bank_meta": {k: v for k, v in bank.items()
                                                                          if k in ("lambda", "covering_radius", "source", "source_arm")}}
    repro.write_json(out_path, rec)
    print(json.dumps(rec, indent=1))


# ---------------------------------------------------------------------------
# Commands: training and evaluation
# ---------------------------------------------------------------------------

def _warm_start(arm: Arm, gym, world) -> dict:
    """Refit arms (snapw/own/tfown): labels, feature weights (fw) and the gym's two scalar weights start
    from the source moving arm's best weights; only the prototype offsets are dropped."""
    src = source_arm(arm)
    with open(weights_path(src), "rb") as f:
        wm = [np.asarray(w) for w in pickle.load(f)]
    gym(repro.slice_tree(world.tf_data, 0, 64))
    wf = [np.asarray(w) for w in gym.get_weights()]
    lm, lf = weight_layout(True, arm.metric), weight_layout(False, arm.metric)
    if len(wm) != len(lm) or len(wf) != len(lf):
        raise SystemExit("warm start: unexpected layouts %s / %s" % ([w.shape for w in wm], [w.shape for w in wf]))
    new = [wm[lm.index(name)] for name in lf]
    if any(a.shape != b.shape for a, b in zip(new, wf)):
        raise SystemExit("warm start: shape mismatch %s / %s" % ([w.shape for w in new], [w.shape for w in wf]))
    gym.set_weights(new)
    d = float(max(np.abs(a - b).max() for a, b in zip(gym.get_weights(), new)))
    if d != 0.0:
        raise SystemExit("warm start: weights not loaded (%g)" % d)
    P = np.asarray(pickle.load(open(arm_bank(arm), "rb"))["prototypes"], dtype=np.float32)
    d_pos = float(np.abs(gym.agent.proto_layer.current_prototypes().numpy() - P).max())
    print("warm start from %s: %s loaded; positions vs bank %.2g" % (src.arm_id, lf, d_pos))
    return {"source_arm": src.arm_id, "source_dir": str(arm_dir(src)), "loaded": lf, "max_abs_diff": d,
            "positions_vs_bank_max_abs_diff": d_pos}


def _ls_init(arm: Arm, gym, world) -> dict:
    gym(repro.slice_tree(world.tf_data, 0, 64))
    _, X, A, _, _ = dh_pool(arm.env, arm.rep, world)
    bank = pickle.load(open(arm_bank(arm), "rb"))
    P = np.asarray(bank["prototypes"], dtype=np.float64)
    W, st = ls_labels(P, bank["scaler"].transform(X), A)
    check = assign_labels(gym.agent.proto_layer, W)
    print("LS init: R^2 %.4f, at bound %.3f, check %.2g" % (st["r2"], st["frac_at_bound"], check))
    return {**st, "check": check, "states": "DH-visited training states", "n_states": int(len(X))}


def _move_aside(d: Path):
    dest = ROOT / "_interrupted" / time.strftime("%Y%m%d-%H%M%S") / d.relative_to(ROOT)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(d), str(dest))
    print("partial arm directory moved aside:", dest)


def cmd_train(args):
    register_rep(args.rep)
    arm, note = resolve(arm_from_args(args))
    if arm is None:
        print("skipped:", note)
        return
    if v15_existing(arm):
        print("V15 arm exists; not retrained:", v15_arm_dir(arm))
        return
    if arm.layer == "mlp" and (arm.metric != "unw" or arm.init != "std"):
        raise SystemExit("ls/fw are defined for the plain layer")
    d = ROOT / arm.env / arm.rep / "arms" / arm.arm_id
    if (d / "best_weights.pkl").exists() and not args.force:
        print("already trained:", d)
        return
    if d.exists():
        _move_aside(d)                                   # a killed run: retrain from scratch, same seeds
    bank = arm_bank(arm)
    if not bank.exists():
        raise SystemExit("missing bank %s" % bank)
    repro.setup(args.threads)
    install_layer(arm.layer, arm.moving, arm.metric)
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
    world, val_world, val_seed, config = make_worlds(arm.env, arm.rep, args.samples)
    gym_config(config, arm, bank)
    repro.trainer_config(config, arm.env, "ph", args.epochs, d / "cache")
    gym = VanillaDeepHedgingGym(config.gym)
    init_rec = {}
    if arm.placement in WARM:
        init_rec["warm_start"] = _warm_start(arm, gym, world)
    elif arm.init == "ls":
        init_rec["ls_init"] = _ls_init(arm, gym, world)
    t0 = time.time()
    T.train(gym=gym, world=world, val_world=val_world, config=config.trainer)
    seconds = time.time() - t0
    usage = config.usage_report()
    config.done()
    save_pickle(d / "best_weights.pkl", gym.get_weights())
    if best_val["weights"] is not None:
        save_pickle(d / "best_val_weights.pkl", best_val["weights"])
    progress = repro.read_progress(d / "cache")
    layer = gym.agent.proto_layer
    rec = {"arm": arm.__dict__, "arm_id": arm.arm_id, "job_args": {"placement": args.placement, "init": args.init,
                                                                    "metric": args.metric}, "resolved": note,
           "phase": args.stage, "bank": str(bank), "epochs": args.epochs, "samples": world.nSamples,
           "val_samples": val_world.nSamples, "val_seed": val_seed, "world_seed": repro.REPLICATES[arm.rep]["world_seed"],
           "train_seconds": seconds, "threads": args.threads, "trainable_weights": int(gym.num_trainable_weights),
           "weight_layout": weight_layout(arm.moving, arm.metric) if arm.layer == "plain" else None,
           "tf_seed": v15.tf_seed(arm.rep), "layer_class": type(layer).__name__, "best_val_epoch": best_val["epoch"],
           "best_val_loss": best_val["loss"], "environment": repro.environment_record(), **init_rec}
    if progress is not None:
        rec["best_epoch"] = int(progress.best_epoch) + 1
        rec["best_training_loss"] = float(progress.best_loss)
        repro.write_json(d / "curves.json", {"training_loss": [float(x) for x in progress.losses.training],
                                             "val_loss": [float(x) for x in progress.losses.val]})
    dhm = repro.rep_dir(dh_profile(arm.rep), arm.env, arm.rep) / "dh" / "metadata.json"
    rec["dh_best_training_loss"] = json.load(open(dhm)).get("best_training_loss") if dhm.exists() else None
    if arm.metric == "fw":
        rec["feature_weights"] = [float(v) for v in np.exp(layer.log_feature_weights.numpy())]
    if arm.moving:
        p0 = layer.prototypes.numpy()
        disp = np.linalg.norm(layer.current_prototypes().numpy() - p0, axis=1)
        sp = v15.nn_spacing(p0)
        rec["displacement"] = {"spacing": sp, "median": float(np.median(disp)), "max": float(disp.max()),
                               "median_over_spacing": float(np.median(disp) / sp)}
    repro.write_json(d / "metadata.json", rec)
    (d / "config_usage.txt").write_text(usage)
    print(json.dumps({k: v for k, v in rec.items() if k != "environment"}, indent=1, default=float))


def _evaluate(arm, gym, dh, sets, worlds, label=""):
    out = {}
    for name, w in worlds.items():
        r_dh = dh_eval(arm.env, arm.rep, name, dh, w)
        r = repro.run_gym(gym, w)
        rec = {"seed": sets.get(name, (None,))[0], "samples": int(w.nSamples),
               "dh": repro.model_metrics({**r_dh, "payoff": r["payoff"], "pnl": r["pnl"]}),
               "ph": repro.model_metrics(r), "ph_minus_dh": repro.summarize_pair(r, r_dh)}
        rec["rel_gap"] = rec["ph_minus_dh"]["mean_utility_diff"] / abs(rec["dh"]["mean_utility"])
        out[name] = rec
        np.savez_compressed(ROOT / arm.env / arm.rep / "arms" / arm.arm_id / f"paths_{name}{label}.npz",
                            utility=r["utility"].astype(np.float32), gains=r["gains"].astype(np.float32))
        print(arm.arm_id, label or "best", name, "gap %+.5f (se %.5f, %+.2f%%)" % (
            rec["ph_minus_dh"]["mean_utility_diff"], rec["ph_minus_dh"]["mean_utility_diff_se"], 100 * rec["rel_gap"]))
    return out


def cmd_evaluate(args):
    register_rep(args.rep)
    arm, note = resolve(arm_from_args(args))
    if arm is None:
        print("skipped:", note)
        return
    if v15_existing(arm):
        print("V15 arm exists; evaluated in V15:", v15_arm_dir(arm))
        return
    d = ROOT / arm.env / arm.rep / "arms" / arm.arm_id
    if (d / "eval.json").exists() and not args.force:
        print("already evaluated:", d)
        return
    md = json.load(open(d / "metadata.json"))
    repro.setup(args.threads)
    world, val_world, val_seed, _ = make_worlds(arm.env, arm.rep, args.samples)
    if not args.samples and val_seed != md["val_seed"]:
        raise SystemExit("validation seed differs from training (%d vs %d)" % (val_seed, md["val_seed"]))
    dh = load_dh(arm.env, arm.rep, world)
    sets = eval_sets(arm.env, arm.rep)
    if args.samples:
        sets = {f"{list(sets)[0]}_smoke": (list(sets.values())[0][0], 2000)}
    worlds = {name: world.clone(seed=int(s), samples=int(n)) for name, (s, n) in sets.items()}
    worlds["train"], worlds["val"] = world, val_world
    for name, (s, _) in sets.items():                       # leakage guard: evaluation seeds differ from training
        if s in (repro.REPLICATES[arm.rep]["world_seed"], val_seed):
            raise SystemExit("evaluation seed %s equals a training seed" % s)
    gym = load_arm(arm, world)
    out = {"arm": arm.__dict__, "arm_id": arm.arm_id, "resolved": note, "sets": _evaluate(arm, gym, dh, sets, worlds)}
    if (d / "best_val_weights.pkl").exists():
        with open(d / "best_val_weights.pkl", "rb") as f:
            gym.set_weights(pickle.load(f))
        out["sets_bestval"] = _evaluate(arm, gym, dh, sets, worlds, label="_bestval")
        with open(d / "best_weights.pkl", "rb") as f:
            gym.set_weights(pickle.load(f))
    if arm.moving:                                          # V15's snapped readout (DH-visited states)
        layer = gym.agent.proto_layer
        bank = pickle.load(open(arm_bank(arm), "rb"))
        X, _, _, _ = v15.dh_states(arm.env, dh, world)
        pool = np.unique(bank["scaler"].transform(X), axis=0)
        p0 = layer.prototypes.numpy().astype(np.float64)
        theta = layer.proto_offset.numpy()
        p = layer.current_prototypes().numpy().astype(np.float64)
        j, dist = v15.nearest_rows(p, pool)
        sp = v15.nn_spacing(p0)
        disp = np.linalg.norm(p - p0, axis=1)
        out["movement"] = {"spacing": sp, "disp_median": float(np.median(disp)), "disp_max": float(disp.max()),
                           "disp_median_over_spacing": float(np.median(disp) / sp),
                           "dist_to_real_median": float(np.median(dist)), "n_unique_snapped": int(len(np.unique(j)))}
        layer.proto_offset.assign(((pool[j] - p0) / layer.proto_step).astype(np.float32))
        out["snapped"] = _evaluate(arm, gym, dh, sets, {k: v for k, v in worlds.items() if k in sets}, label="_snapped")
        layer.proto_offset.assign(theta)
    out["environment"] = repro.environment_record()
    repro.write_json(d / "eval.json", out)


def cmd_train_dh(args):
    """Vanilla DH for the Phase 5 (c9-c16) and Phase 3 (cost) replicates: repro.cmd_train unchanged
    (the notebooks' DH configuration, 800 epochs) with the replicate's seeds and world."""
    register_rep(args.rep)
    if not (args.rep in C2 or is_cost(args.rep)):
        raise SystemExit("train-dh is for c9-c16 and the cost replicates")
    d = repro.rep_dir(dh_profile(args.rep), args.env, args.rep) / "dh"
    if d.exists() and not (d / "best_weights.pkl").exists():
        _move_aside(d)
    repro.cmd_train(argparse.Namespace(profile=dh_profile(args.rep), env=args.env, rep=args.rep, k=None,
                                       epochs=args.epochs, samples=args.samples, threads=args.threads,
                                       force=args.force), "dh")


# ---------------------------------------------------------------------------
# Phase 0: faithfulness (X1 tests of the empirical-validation paper), resolution diagnostic,
# delta hedge, mechanism readout; Phase 3 predictions
# ---------------------------------------------------------------------------

MARKET_COLS = {"bs": [1, 2], "sv": [2, 3, 4]}          # price(s), time_left; not the holdings
NOISE_STD = 0.10                                        # X1e, as rev_faithful.py
FAITHFUL_PATHS = 20_000                                 # faithfulness: a 20,000-path subsample of the evaluation set
FAITHFUL_SEED = 20261119                                # random subsample (STAGE_LOG 2026-11-19, correction): the
                                                        # simulator sorts paths by terminal spot, so the first 20,000
                                                        # paths (the registered choice) are the lowest 20% of outcomes


def take_tree(tree, idx):
    import tensorflow as tf
    if isinstance(tree, dict):
        return {k: take_tree(v, idx) for k, v in tree.items()}
    return tf.gather(tree, idx) if tf.is_tensor(tree) else np.asarray(tree)[idx]


def _states(env, actions, feats):
    """v15.dh_states for any policy's actions on (sliced) features: [holding before the trade, ...]."""
    price, time_left = feats["price"], feats["time_left"]
    if env == "bs":
        a = actions[:, :, 0]
        hold = np.cumsum(a, axis=1) - a
        return np.stack([hold, price, time_left], axis=2).reshape(-1, 3)
    hold = np.cumsum(actions, axis=1) - actions
    return np.stack([hold[:, :, 0].reshape(-1), hold[:, :, 1].reshape(-1), price[:, :, 0].reshape(-1),
                     price[:, :, 1].reshape(-1), time_left.reshape(-1)], axis=1)


def _run(gym, data, n, chunk=10000):
    U, acts, gains = [], [], []
    for i in range(0, n, chunk):
        r = gym(repro.slice_tree(data, i, min(n, i + chunk)))
        U.append(np.asarray(r["utility"], dtype=np.float64))
        acts.append(np.asarray(r["actions"]))
        gains.append(np.asarray(r["gains"], dtype=np.float64))
    return np.concatenate(U), np.concatenate(acts), np.concatenate(gains)


def _weights(layer, Q, chunk=40000):
    return np.concatenate([np.asarray(layer.similarity_weights(Q[i:i + chunk].astype(np.float32)), dtype=np.float64)
                           for i in range(0, len(Q), chunk)])


def _ranks(a):
    return np.argsort(np.argsort(a, axis=-1), axis=-1).astype(np.float64)


def _rowcorr(a, b):
    a = a - a.mean(-1, keepdims=True)
    b = b - b.mean(-1, keepdims=True)
    den = np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    return np.where(den > 0, (a * b).sum(-1) / np.maximum(den, 1e-300), np.nan)


def _spear(x, y):
    return float(_rowcorr(_ranks(np.asarray(x, float)), _ranks(np.asarray(y, float))))


def faithful_set(env: str, rep: str):
    name = "confirm" if rep in C1 else "confirm2" if rep in C2 else "test"
    return name, eval_sets(env, rep)[name]


def cmd_faithful(args):
    """X1a-X1e of the empirical-validation paper (rev_faithful.py; identical definitions, the outcome
    measure is this paper's mean utility instead of the hedging-error SD), on the policy's own visited
    states of the first 20,000 evaluation paths; plus distance to real states, labels outside DH's
    action range, and the arrays for cross-seed agreement."""
    register_rep(args.rep)
    arm, note = resolve(arm_from_args(args))
    if arm is None:
        print("skipped:", note)
        return
    sub = args.subsample
    out_path = ROOT / arm.env / arm.rep / "faithful" / (f"{arm.arm_id}.json" if sub == "first" else f"{arm.arm_id}_rand.json")
    if out_path.exists() and not args.force:
        print("exists:", out_path)
        return
    repro.setup(args.threads)
    world, _, _, _ = make_worlds(arm.env, arm.rep, args.samples)
    gym = load_arm(arm, world, editable=True)
    layer = gym.agent.proto_layer
    bank = pickle.load(open(arm_bank(arm), "rb"))
    scaler = bank["scaler"]
    set_name, (seed, n_set) = faithful_set(arm.env, arm.rep)
    test = world.clone(seed=int(seed), samples=int(args.samples and 2000 or n_set))
    n = min(FAITHFUL_PATHS, test.nSamples)
    if sub == "first":                                      # as registered on 2026-11-19 12:50 (biased: sorted paths)
        idx = np.arange(n)
    else:                                                   # the registered correction: uniform random, same for every arm
        idx = np.sort(np.random.default_rng(FAITHFUL_SEED).choice(test.nSamples, size=n, replace=False))
    data = take_tree(test.tf_data, idx)
    feats = {k: np.asarray(test.data.features.per_step[k])[idx] for k in ("price", "time_left")}
    U, acts, _ = _run(gym, data, n)
    u0 = float(U.mean())
    dh = load_dh(arm.env, arm.rep, world)
    U_dh = float(_run(dh, data, n)[0].mean())
    X = _states(arm.env, acts, feats)
    Xs = scaler.transform(X)
    W = _weights(layer, Xs)
    A = layer.prototype_actions.numpy().astype(np.float64)
    O = W @ A
    K = A.shape[0]
    res = {"arm_id": arm.arm_id, "set": set_name, "subsample": sub, "n_paths": int(n), "n_states": int(len(Xs)), "K": int(K),
           "U": u0, "U_dh": U_dh, "check_identity_maxdiff": float(np.abs(O - acts.reshape(-1, acts.shape[-1])).max())}
    s = float(O.std())
    res["output_std"] = s
    order = np.argsort(-W, axis=1)
    # X1a sufficiency
    for k in (1, 3, 5):
        idx = order[:, :k]
        w = np.take_along_axis(W, idx, axis=1)
        res[f"x1a_top{k}_weight"] = float(w.sum(1).mean())
        rec = np.einsum("mk,mkd->md", w / w.sum(1, keepdims=True), A[idx])
        res[f"x1a_top{k}_err_over_s"] = float(np.abs(rec - O).mean() / s)
    set_edit(layer, topk=3)
    U3 = float(_run(gym, data, n)[0].mean())
    set_edit(layer)
    res["x1a_top3_rollout_U"] = U3
    res["x1a_top3_rollout_rel_change"] = abs(U3 - u0) / abs(u0)
    ent = -(W * np.log(np.maximum(W, 1e-30))).sum(1)
    res["effective_prototypes"] = float(np.exp(ent).mean())
    # X1b similarity in visible features (standardized, unweighted)
    P = layer.current_prototypes().numpy().astype(np.float64)
    top1 = W.argmax(1)
    hits, rho, rank_top1 = [], [], []
    for i in range(0, len(Xs), 20000):
        d = np.sqrt(((Xs[i:i + 20000, None, :] - P[None, :, :]) ** 2).sum(-1))
        hits.append(top1[i:i + 20000] == d.argmin(1))
        rho.append(_rowcorr(_ranks(W[i:i + 20000]), _ranks(-d)))
        rank_top1.append(_ranks(d)[np.arange(len(d)), top1[i:i + 20000]])
    res["x1b_top1_is_nearest"] = float(np.concatenate(hits).mean())
    res["x1b_chance"] = 1.0 / K
    res["x1b_weight_distance_spearman"] = float(np.nanmean(np.concatenate(rho)))
    res["x1b_top1_median_distance_rank"] = float(np.median(np.concatenate(rank_top1)) + 1)
    # X1c self-consistency of attached actions
    Wp = _weights(layer, P)
    res["x1c_self_err_over_s"] = float(np.abs(Wp @ A - A).mean() / s)
    res["x1c_self_weight"] = float(np.mean(np.diag(Wp)))
    # X1d necessity, local and outcome level
    if K > 3:
        for tag, idx in (("heaviest3", order[:, :3]), ("lightest3", order[:, -3:])):
            lg = np.log(np.maximum(W, 1e-300))
            np.put_along_axis(lg, idx, -np.inf, axis=1)
            lg -= lg.max(1, keepdims=True)
            w = np.exp(lg)
            w /= w.sum(1, keepdims=True)
            res[f"x1d_drop_{tag}_change"] = float(np.abs(w @ A - O).mean() / s)
    usage = W.mean(0)
    harm = np.zeros(K)
    for k in range(K):
        set_edit(layer, drop=[k])
        harm[k] = u0 - float(_run(gym, data, n)[0].mean())          # > 0: dropping prototype k hurts
    set_edit(layer)
    res["x1d_usage_harm_spearman"] = _spear(usage, harm) if np.ptp(harm) > 0 else float("nan")
    res["x1d_most_used_hurts_more"] = bool(harm[int(usage.argmax())] > harm[int(usage.argmin())])
    res["x1d_most_used_harm_rel"] = float(harm[int(usage.argmax())] / abs(u0))
    res["x1d_least_used_harm_rel"] = float(harm[int(usage.argmin())] / abs(u0))
    # X1e stability under 10% noise on the market features
    import hashlib
    rng = np.random.default_rng(int(hashlib.sha256(f"x1e|{arm.env}|{arm.rep}|{arm.arm_id}".encode()).hexdigest()[:8], 16))
    Xn = Xs.copy()
    mk = MARKET_COLS[arm.env]
    Xn[:, mk] += NOISE_STD * rng.standard_normal((len(Xn), len(mk)))
    Wn = _weights(layer, Xn)
    res["x1e_top1_unchanged"] = float((Wn.argmax(1) == top1).mean())
    res["x1e_weight_tv"] = float(0.5 * np.abs(Wn - W).sum(1).mean())
    res["x1e_output_change_over_s"] = float(np.abs(Wn @ A - O).mean() / s)
    # additions owned by this paper
    _, Xd, Ad, _, _ = dh_pool(arm.env, arm.rep, world)
    pool = np.unique(scaler.transform(Xd), axis=0)
    _, dreal = v15.nearest_rows(P, pool)
    res["dist_to_real_median"] = float(np.median(dreal))
    res["dist_to_real_max"] = float(dreal.max())
    res["frac_labels_outside_dh_range"] = float(((A < Ad.min(0)) | (A > Ad.max(0))).any(1).mean())
    res["label_abs_max"] = float(np.abs(A).max())
    res["resolved"] = note
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path.with_suffix(".npz"), prototypes=P, labels=A, usage=usage, harm=harm,
                        scaler_mean=scaler.mean_, scaler_scale=scaler.scale_)
    repro.write_json(out_path, res)
    print(json.dumps(res, indent=1))


def cmd_resdiag(args):
    """Resolution diagnostic (registered 2026-11-19): over 5,000 DH-visited training states (rng 12345), the
    mean of the local DH policy sensitivity (norm of the local linear slope, all features, 256 neighbours;
    V15's _local_field) times the distance to the nearest prototype, over the SD of DH rebalancing trades.
    The market-feature version is reported too."""
    register_rep(args.rep)
    repro.setup(args.threads)
    from sklearn.neighbors import NearestNeighbors
    world, _, _, _ = make_worlds(args.env, args.rep, args.samples)
    _, X, A, path_idx, _ = dh_pool(args.env, args.rep, world)
    banks = [b.split(":") for b in args.banks.split(",")]
    scaler = pickle.load(open(bank_file(args.env, args.rep, banks[0][0], int(banks[0][1])), "rb"))["scaler"]
    Xs = scaler.transform(X)
    nn = NearestNeighbors().fit(Xs)
    q = np.random.default_rng(12345).choice(len(Xs), size=min(5000, len(Xs)), replace=False)
    full, market, _ = v15._local_field(Xs, A, Xs[q], MARKET_COLS[args.env], nn)
    n_paths = int(path_idx.max()) + 1
    late = np.tile(np.arange(len(Xs) // n_paths), n_paths) > 0
    sd_late = float(np.sqrt(((A[late] - A[late].mean(0)) ** 2).sum(1).mean()))
    for plc, k in banks:
        bank = pickle.load(open(bank_file(args.env, args.rep, plc, int(k)), "rb"))
        if np.abs(bank["scaler"].mean_ - scaler.mean_).max() > 1e-9:
            raise SystemExit("banks of one replicate must share the DH-state scaler")
        _, d = v15.nearest_rows(Xs[q], np.asarray(bank["prototypes"], dtype=np.float64))
        rec = {"env": args.env, "rep": args.rep, "placement": plc, "k": int(k), "n_query": int(len(q)),
               "R_norm": float((full * d).mean() / sd_late), "R_market_norm": float((market * d).mean() / sd_late),
               "mean_dist": float(d.mean()), "sd_late": sd_late}
        repro.write_json(ROOT / args.env / args.rep / "resdiag" / f"{plc}_k{k}.json", rec)
        print(json.dumps(rec))


def cmd_delta(args):
    """BS delta hedge (vol 0.2, the world's costs; repro.bs_delta_hedge) on the replicate's evaluation sets,
    next to DH's exact CVaR50 on the same paths. Evaluation only."""
    register_rep(args.rep)
    repro.setup(args.threads)
    if args.env != "bs":
        raise SystemExit("the delta hedge reference is for BS worlds")
    world, _, _, _ = make_worlds(args.env, args.rep, args.samples)
    dh = load_dh(args.env, args.rep, world)
    out = {"env": args.env, "rep": args.rep, "sets": {}}
    for name, (seed, n) in eval_sets(args.env, args.rep).items():
        test = world.clone(seed=int(seed), samples=int(args.samples and 2000 or n))
        g = repro.bs_delta_hedge(test)
        r_dh = dh_eval(args.env, args.rep, name if not args.samples else name + "_smoke", dh, test)
        c_bs, c_dh = repro.cvar_lower(g), repro.cvar_lower(r_dh["gains"])
        out["sets"][name] = {"delta_cvar50": c_bs, "dh_cvar50": c_dh, "delta_minus_dh_rel": (c_bs - c_dh) / abs(c_dh),
                             "delta_cvar05": repro.cvar_lower(g, 0.05), "dh_cvar05": repro.cvar_lower(r_dh["gains"], 0.05)}
    repro.write_json(ROOT / args.env / args.rep / "delta_hedge.json", out)
    print(json.dumps(out, indent=1))


def cmd_mech(args):
    """Mechanism readout of a trained plain arm on DH-visited training states (V15's diagnose-arm subset):
    sensitivity percentile of the prototypes before/after movement, label fidelity, M3."""
    register_rep(args.rep)
    arm, note = resolve(arm_from_args(args))
    if arm is None:
        print("skipped:", note)
        return
    out_path = ROOT / arm.env / arm.rep / "mech" / f"{arm.arm_id}.json"
    if out_path.exists() and not args.force:
        print("exists:", out_path)
        return
    repro.setup(args.threads)
    from sklearn.neighbors import NearestNeighbors
    world, _, _, _ = make_worlds(arm.env, arm.rep, args.samples)
    gym = load_arm(arm, world)
    layer = gym.agent.proto_layer
    bank = pickle.load(open(arm_bank(arm), "rb"))
    _, X, A, path_idx, _ = dh_pool(arm.env, arm.rep, world)
    Xs = bank["scaler"].transform(X)
    nn = NearestNeighbors().fit(Xs)
    ref = np.random.default_rng(12345).choice(len(Xs), size=min(2000, len(Xs)), replace=False)
    _, rm, _ = v15._local_field(Xs, A, Xs[ref], MARKET_COLS[arm.env], nn)
    pct = lambda v: float(np.median([(rm < x).mean() for x in v]))
    acts = layer.prototype_actions.numpy().astype(np.float64)
    p0 = layer.prototypes.numpy().astype(np.float64)
    p = layer.current_prototypes().numpy().astype(np.float64)
    _, m1, _ = v15._local_field(Xs, A, p, MARKET_COLS[arm.env], nn)
    n_paths = int(path_idx.max()) + 1
    late = np.tile(np.arange(len(Xs) // n_paths), n_paths) > 0
    sd_late = float(np.sqrt(((A[late] - A[late].mean(0)) ** 2).sum(1).mean()))
    pol_at_p = _weights(layer, p) @ acts
    j, _ = v15.nearest_rows(p, Xs)
    rec = {"arm_id": arm.arm_id, "sens_market_percentile_trained": pct(m1),
           "label_vs_policy_median_over_sd": float(np.median(np.linalg.norm(acts - pol_at_p, axis=1)) / sd_late),
           "label_err_median_over_sd": float(np.median(np.linalg.norm(acts - A[j], axis=1)) / sd_late),
           "frac_labels_outside_dh_range": float(((acts < A.min(0)) | (acts > A.max(0))).any(1).mean()),
           "label_position_spearman": v15._label_position_rho(acts, p, arm.env)}
    if arm.moving:
        _, m0, _ = v15._local_field(Xs, A, p0, MARKET_COLS[arm.env], nn)
        rec.update(sens_market_percentile_initial=pct(m0), frac_sens_market_increased=float((m1 > m0).mean()),
                   label_position_spearman_at_initial=v15._label_position_rho(acts, p0, arm.env))
    repro.write_json(out_path, rec)
    print(json.dumps(rec, indent=1))


def cmd_predict(args):
    """Phase 3 predictions, written by the procedure registered before any Phase 3 ProtoHedge fit."""
    cells = [(c, k) for c in COST for k in (10, 30)]
    out = {"made": time.strftime("%Y-%m-%d %H:%M:%S"), "cells": {}}
    for c, k in cells:
        vals, dg = [], []
        for b in COST_BASE:
            vals.append(json.load(open(ROOT / "bs" / f"{c}-{b}" / "resdiag" / f"kmeans_k{k}.json"))["R_norm"])
            dg.append(json.load(open(ROOT / "bs" / f"{c}-{b}" / "diagnostics" / f"kmeans_k{k}.json"))["distill_gap_rel_dev"])
        out["cells"][f"{c}:{k}"] = {"R_norm": float(np.mean(vals)), "distill_gap_rel_dev": float(np.mean(dg)), "logK": float(np.log(k))}
    R = {key: v["R_norm"] for key, v in out["cells"].items()}
    out["P2_predicted_order_high_to_low"] = sorted(R, key=lambda key: -R[key])
    out["P4_predicted_sign_B_k20_minus_k0_at_K30"] = int(np.sign(R["k20:30"] - R["k0:30"]))
    out["P1"] = "B(K=10) > B(K=30) in each cost world (mean over paper, r1, r2)"
    out["P3"] = "moving K=10 arms: mean frac_sens_market_increased > 0.5 in each cost world"
    repro.write_json(summary_dir() / "p3_predictions.json", out)
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------
# Rows and the registered selections
# ---------------------------------------------------------------------------

def arm_row(arm: Arm, set_name: str, readout: str = "sets"):
    p = arm_dir(arm) / "eval.json"
    if not p.exists():
        return None
    ev = json.load(open(p))
    s = ev.get(readout, {}).get(set_name)
    if s is None:
        return None
    return {"ph": s["ph"]["mean_utility"], "dh": s["dh"]["mean_utility"], "rel_gap": s["rel_gap"],
            "gap": s["ph_minus_dh"]["mean_utility_diff"]}


def paired(a: Arm, b: Arm, reps, set_name="dev"):
    """Per-replicate U(a) - U(b), and the margin m = 0.4% of mean |U_DH|."""
    diffs, dh = {}, []
    for rep in reps:
        ra, rb = arm_row(replace(a, rep=rep), set_name), arm_row(replace(b, rep=rep), set_name)
        if ra is None or rb is None:
            raise SystemExit("missing rows for %s / %s at %s" % (a.arm_id, b.arm_id, rep))
        diffs[rep] = ra["ph"] - rb["ph"]
        dh.append(abs(ra["dh"]))
    return diffs, M_REL * float(np.mean(dh))


def stats(d: dict, m_abs: float) -> dict:
    x = np.array(list(d.values()), dtype=float)
    n = len(x)
    mean = float(x.mean())
    lo = v15.lower90(x) if n > 1 else float("nan")
    return {"n": n, "mean": mean, "over_m": mean / m_abs, "lower90": lo, "lower90_over_m": lo / m_abs,
            "n_positive": int((x > 0).sum()), "by_rep": d}


def primary_met(st: dict, G: float, m_abs: float) -> bool:
    """V15 Gate 2 primary rule: n >= 2, mean >= max(m, G/4), lower90 > 0, positives 3/3, 4/5 or 6/8."""
    need = {3: 3, 5: 4, 8: 6}.get(st["n"], int(np.ceil(0.75 * st["n"])))
    return bool(st["n"] >= 2 and st["mean"] >= max(m_abs, 0.25 * G) and st["lower90"] > 0 and st["n_positive"] >= need)


def cmd_select(args):
    """Registered selection rules (STAGE_LOG 2026-11-19), applied mechanically; output summary/select_*.json."""
    out = {"what": args.what, "made": time.strftime("%Y-%m-%d %H:%M:%S"), "set": "dev"}
    name = args.what
    if args.what == "pak5":                     # Phase 5: the development lambda, applied to c9-c16 (frozen)
        for env, k in (("bs", 30), ("sv", 50)):
            lam = read_selection(f"pak_{env}")["choice"][f"{env}:{k}"]["lambda"]
            out[f"{env}:{k}"] = lam
            for rep in C2:
                src = bank_file(env, rep, f"pak{lam:g}", k)
                if src.exists():
                    shutil.copy2(src, bank_file(env, rep, "pak", k))
                else:
                    raise SystemExit("missing %s" % src)
    elif args.what == "pak":
        conds = {"bs": {10: COST_BASE, 30: COST_BASE, 50: DEV_REPS}, "sv": {50: DEV_REPS, 100: COST_BASE}}
        conds = {args.env: conds[args.env]}
        name = f"pak_{args.env}"
        lams = [0.5, 1.0, 2.0]
        out["choice"] = {}
        for env, byk in conds.items():
            for k, reps in byk.items():
                score = {}
                for lam in lams:
                    vals = []
                    for rep in reps:
                        p = ROOT / env / rep / "diagnostics" / f"pak{lam:g}_k{k}.json"
                        if not p.exists():
                            raise SystemExit("missing %s" % p)
                        vals.append(json.load(open(p))["distill_gap_rel_dev"])
                    score[lam] = float(np.mean(vals))
                best = max(lams, key=lambda l: (score[l], -abs(l - 1.0)))      # tie -> closest to 1
                out["choice"][f"{env}:{k}"] = {"lambda": best, "mean_distill_gap_rel_dev": score}
                for rep in reps:
                    src = bank_file(env, rep, f"pak{best:g}", k)
                    shutil.copy2(src, bank_file(env, rep, "pak", k))
    elif args.what == "p1":
        reps = DEV_REPS
        cand = {}
        for init, metric in SIMPLE:
            mv = Arm("sv", "paper", "plain", "kmeans", 50, True, 0.1, init, metric)
            fx = Arm("sv", "paper", "plain", "kmeans", 50, False, 1.0, init, metric)
            d, m_abs = paired(mv, fx, reps)
            st = stats(d, m_abs)
            G = -float(np.mean([arm_row(replace(fx, rep=r), "dev")["gap"] for r in reps]))
            gaps = [arm_row(replace(mv, rep=r), "dev")["rel_gap"] for r in reps]
            cand[f"{init},{metric}"] = {"B": st, "G": G, "primary_met": primary_met(st, G, m_abs),
                                       "moving_mean_rel_gap_dev": float(np.mean(gaps)),
                                       "moving_within_1pct": int(sum(g >= -0.01 for g in gaps)), "m": m_abs}
        ok = [c for c in cand if cand[c]["primary_met"]]
        if ok:
            top = max(cand[c]["moving_mean_rel_gap_dev"] for c in ok)
            m_rel = M_REL
            near = [c for c in ok if top - cand[c]["moving_mean_rel_gap_dev"] < 0.1 * m_rel]   # tie: within 0.1 m
            choice = min(near, key=lambda c: SIMPLE.index(tuple(c.split(","))))
        else:
            choice = "std,unw"
        init, metric = choice.split(",")
        out.update(candidates=cand, init=init, metric=metric,
                   gate_s=bool(cand[choice]["moving_within_1pct"] >= 4))
    elif args.what == "p2static":
        conds = {"bs:30": COST_BASE, "bs:50": DEV_REPS, "sv:50": DEV_REPS, "bs:10": COST_BASE, "sv:100": COST_BASE}
        p1 = read_selection("p1")
        out["choice"], out["scores"] = {}, {}
        for key, reps in conds.items():
            env, k = key.split(":")
            init, metric = (p1["init"], p1["metric"]) if env == "sv" else ("std", "unw")
            sc = {}
            for plc in ("pak", "kcenter"):
                gaps = [arm_row(Arm(env, r, "plain", plc, int(k), False, 1.0, init, metric), "dev") for r in reps]
                if any(g is None for g in gaps):
                    raise SystemExit("missing fixed %s rows at %s" % (plc, key))
                sc[plc] = float(np.mean([g["rel_gap"] for g in gaps]))
            out["scores"][key] = sc
            out["choice"][key] = "pak" if sc["pak"] >= sc["kcenter"] else "kcenter"
    elif args.what == "p4":
        p1 = read_selection("p1")
        res = {}
        for test, a_plc, b_plc in (("own_vs_snapw", "own", "snapw"), ("tfown_vs_snapw", "tfown", "snapw")):
            res[test] = {}
            for k, reps in ((30, COST_BASE), (50, DEV_REPS)):
                d, m_abs = paired(Arm("bs", "paper", "plain", a_plc, k), Arm("bs", "paper", "plain", b_plc, k), reps)
                st = stats(d, m_abs)
                st["non_inferior"] = bool(st["lower90"] > -m_abs)
                res[test][k] = st
        own_pass = all(res["own_vs_snapw"][k]["non_inferior"] for k in (30, 50))
        tf_pass = all(res["tfown_vs_snapw"][k]["non_inferior"] for k in (30, 50))
        final_sv = "snapw"
        if p1["gate_s"] and (ROOT / "sv" / "paper" / "arms").exists():
            try:
                d, m_abs = paired(Arm("sv", "paper", "plain", "own", 50, init=p1["init"], metric=p1["metric"]),
                                  Arm("sv", "paper", "plain", "snapw", 50, init=p1["init"], metric=p1["metric"]), DEV_REPS)
                st = stats(d, m_abs)
                res["sv_own_vs_snapw"] = st
                final_sv = "own" if st["lower90"] > -m_abs else "snapw"
            except SystemExit as e:
                res["sv_own_vs_snapw"] = str(e)
        out.update(tests=res, own_pass=own_pass, teacher_free_pass=tf_pass,
                   final={"bs": "own" if own_pass else "snapw", "sv": final_sv})
    else:
        raise SystemExit("unknown selection %s" % args.what)
    repro.write_json(summary_dir() / f"select_{name}.json", out)
    print(json.dumps({k: v for k, v in out.items() if k not in ("candidates", "tests")}, indent=1, default=float))


# ---------------------------------------------------------------------------
# Job lines
# ---------------------------------------------------------------------------

def _cmd(sub, **kw):
    flags = []
    for k, v in kw.items():
        if v is True:
            flags.append(f"--{k.replace('_', '-')}")
        elif v is not None and v is not False:
            flags.append(f"--{k.replace('_', '-')} {v}")
    root = [f"--root '{ROOT}'"] if ROOT != REPO / ".deephedging_real_runs" / "v16" else []
    return f'cd "{HERE}" && {PY} v16.py {sub} ' + " ".join(flags + root)


def arm_line(arm: Arm, phase: str, deps) -> str:
    kw = dict(env=arm.env, rep=arm.rep, layer=arm.layer, placement=arm.placement, k=arm.k, moving=arm.moving,
              step=(f"{arm.step:g}" if arm.moving else None), init=arm.init, metric=arm.metric)
    return "\t".join([arm.job, ",".join(deps) if deps else "-",
                      _cmd("train", stage=phase, **kw) + " && " + _cmd("evaluate", **kw)])


def line(name, deps, *cmds) -> str:
    return "\t".join([name, ",".join(deps) if deps else "-", " && ".join(cmds)])


def jobs_phase(ph: str) -> list[str]:
    L = []
    s = 0.1
    if ph == "2bs":                     # Phase 2, BS: static banks, their diagnostics, lambda selection, fixed arms
        conds = {10: COST_BASE, 30: COST_BASE, 50: DEV_REPS}
        for rep in DEV_REPS:
            ks = sorted(k for k, reps in conds.items() if rep in reps)
            cmds = [_cmd("bank", env="bs", rep=rep, kind="pak", ks=",".join(map(str, ks)), lams="0.5,1,2"),
                    _cmd("bank", env="bs", rep=rep, kind="kcenter", ks=",".join(map(str, ks)))]
            cmds += [_cmd("diagnose", env="bs", rep=rep, placement=f"pak{l:g}", k=k) for k in ks for l in (0.5, 1, 2)]
            cmds += [_cmd("diagnose", env="bs", rep=rep, placement="kcenter", k=k) for k in ks]
            L.append(line(f"p2-banks-bs-{rep}", [], *cmds))
    elif ph == "2sv-banks":
        conds = {50: DEV_REPS, 100: COST_BASE}
        for rep in DEV_REPS:
            ks = sorted(k for k, reps in conds.items() if rep in reps)
            cmds = [_cmd("bank", env="sv", rep=rep, kind="pak", ks=",".join(map(str, ks)), lams="0.5,1,2"),
                    _cmd("bank", env="sv", rep=rep, kind="kcenter", ks=",".join(map(str, ks)))]
            cmds += [_cmd("diagnose", env="sv", rep=rep, placement=f"pak{l:g}", k=k) for k in ks for l in (0.5, 1, 2)]
            cmds += [_cmd("diagnose", env="sv", rep=rep, placement="kcenter", k=k) for k in ks]
            L.append(line(f"p2-banks-sv-{rep}", [], *cmds))
    elif ph == "2select":
        for e in ("bs", "sv"):
            L.append(line(f"p2-select-pak-{e}", [f"p2-banks-{e}-{r}" for r in DEV_REPS], _cmd("select", what="pak", env=e)))
    elif ph == "2fix-bs":
        for k, reps in ((10, COST_BASE), (30, COST_BASE), (50, DEV_REPS)):
            for rep in reps:
                for plc in ("pak", "kcenter"):
                    L.append(arm_line(Arm("bs", rep, "plain", plc, k), "2", ["p2-select-pak-bs"]))
    elif ph == "1":                     # Phase 1: SV K=50, {fixed, moving} x {ls} x {fw}, minus the V15 variant
        for rep in DEV_REPS:
            for init, metric in SIMPLE[1:]:
                for mv in (False, True):
                    L.append(arm_line(Arm("sv", rep, "plain", "kmeans", 50, mv, s if mv else 1.0, init, metric), "1", []))
    elif ph == "1select":
        deps = [Arm("sv", r, "plain", "kmeans", 50, mv, s if mv else 1.0, i, m).job
                for r in DEV_REPS for i, m in SIMPLE[1:] for mv in (False, True)]
        L.append(line("p1-select", deps, _cmd("select", what="p1")))
    elif ph == "1follow":               # the chosen variant: stall check at c1-c8 and the K=100 check
        for rep in C1:
            for mv in (False, True):
                L.append(arm_line(Arm("sv", rep, "plain", "kmeans", 50, mv, s if mv else 1.0, "auto", "auto"), "1", ["p1-select"]))
        for rep in COST_BASE:
            for mv in (False, True):
                L.append(arm_line(Arm("sv", rep, "plain", "kmeans", 100, mv, s if mv else 1.0, "auto", "auto"), "1", ["p1-select"]))
    elif ph == "2fix-sv":
        for k, reps in ((50, DEV_REPS), (100, COST_BASE)):
            for rep in reps:
                for plc in ("pak", "kcenter"):
                    L.append(arm_line(Arm("sv", rep, "plain", plc, k, False, 1.0, "auto", "auto"), "2",
                                      ["p2-select-pak-sv", "p1-select"]))
    elif ph == "2static-select":
        deps = [Arm("bs", r, "plain", p, k).job for k, reps in ((10, COST_BASE), (30, COST_BASE), (50, DEV_REPS))
                for r in reps for p in ("pak", "kcenter")]
        deps += [Arm("sv", r, "plain", p, k, False, 1.0, "auto", "auto").job for k, reps in ((50, DEV_REPS), (100, COST_BASE))
                 for r in reps for p in ("pak", "kcenter")]
        L.append(line("p2-select-static", deps, _cmd("select", what="p2static")))
    elif ph == "2mov":                  # moving from the better static bank
        for env, k, reps in (("bs", 30, COST_BASE), ("bs", 50, DEV_REPS), ("sv", 50, DEV_REPS)):
            v = ("auto", "auto") if env == "sv" else ("std", "unw")
            for rep in reps:
                L.append(arm_line(Arm(env, rep, "plain", "beststatic", k, True, s, *v), "2", ["p2-select-static"]))
    elif ph == "4bs":                   # Phase 4 BS: own-state refits (4a); teacher-free arms (4b)
        for k, reps in ((30, COST_BASE), (50, DEV_REPS)):
            for rep in reps:
                own = Arm("bs", rep, "plain", "own", k)
                L.append(line(f"p4-ownbank-bs-{rep}-k{k}", [], _cmd("snapbank", env="bs", rep=rep, kind="own", k=k)))
                L.append(arm_line(own, "4", [f"p4-ownbank-bs-{rep}-k{k}"]))
        for rep in DEV_REPS:
            ks = [k for k, reps in ((30, COST_BASE), (50, DEV_REPS)) if rep in reps]
            L.append(line(f"p4-tfbank-bs-{rep}", [], _cmd("bank", env="bs", rep=rep, kind="tfk", ks=",".join(map(str, ks)))))
            for k in ks:
                L.append(arm_line(Arm("bs", rep, "plain", "tfk", k), "4", [f"p4-tfbank-bs-{rep}"]))
                mv = Arm("bs", rep, "plain", "tfk", k, True, s)
                L.append(arm_line(mv, "4", [f"p4-tfbank-bs-{rep}"]))
                L.append(line(f"p4-tfownbank-bs-{rep}-k{k}", [mv.job], _cmd("snapbank", env="bs", rep=rep, kind="tfown", k=k)))
                L.append(arm_line(Arm("bs", rep, "plain", "tfown", k), "4", [f"p4-tfownbank-bs-{rep}-k{k}"]))
    elif ph == "4select":
        deps = [Arm("bs", r, "plain", p, k).job for k, reps in ((30, COST_BASE), (50, DEV_REPS)) for r in reps
                for p in ("own", "tfown")]
        L.append(line("p4-select", deps + ["p1-select"], _cmd("select", what="p4")))
    elif ph == "5dh":                   # Phase 5: DH agents and banks of c9-c16 (no gate needed)
        for env in ("bs", "sv"):
            for rep in C2:
                L.append(line(f"p5-dh-{env}-{rep}", [], _cmd("train-dh", env=env, rep=rep)))
                ks = "10,30,100" if env == "bs" else "50,500"
                cmds = [_cmd("bank", env=env, rep=rep, kind="kmeans", ks=ks)]
                if env == "bs":
                    cmds += [_cmd("bank", env=env, rep=rep, kind="pak", ks="30", lams="0.5,1,2"),
                             _cmd("bank", env=env, rep=rep, kind="kcenter", ks="30"),
                             _cmd("bank", env=env, rep=rep, kind="tfk", ks="30")]
                else:
                    cmds += [_cmd("bank", env=env, rep=rep, kind="pak", ks="50", lams="0.5,1,2"),
                             _cmd("bank", env=env, rep=rep, kind="kcenter", ks="50")]
                L.append(line(f"p5-banks-{env}-{rep}", [f"p5-dh-{env}-{rep}"], *cmds))
    elif ph == "0":                     # Phase 0: resolution diagnostic of the V15 banks, delta hedge, faithfulness on c1-c8
        v15b = {"bs": {"paper": "kmeans:10,kmeans:30,kmeans:50,kmeans:100,random:30", "r1": "kmeans:10,kmeans:30,kmeans:50,kmeans:100,random:30",
                       "r2": "kmeans:10,kmeans:30,kmeans:50,kmeans:100,random:30", "r3": "kmeans:50,kmeans:100", "r4": "kmeans:50,kmeans:100"},
                "sv": {"paper": "kmeans:50,kmeans:100,kmeans:250,kmeans:500,random:100", "r1": "kmeans:50,kmeans:100,kmeans:250,kmeans:500,random:100",
                       "r2": "kmeans:50,kmeans:100,kmeans:250,kmeans:500,random:100", "r3": "kmeans:50,kmeans:100", "r4": "kmeans:50,kmeans:100"}}
        for env, byrep in v15b.items():
            for rep, banks in byrep.items():
                L.append(line(f"p0-resdiag-{env}-{rep}", [], _cmd("resdiag", env=env, rep=rep, banks=banks)))
        for rep in DEV_REPS + list(C1):
            L.append(line(f"p0-delta-bs-{rep}", [], _cmd("delta", env="bs", rep=rep)))
        c1_arms = {"bs": [("plain", "kmeans", 30, False), ("plain", "kmeans", 50, False), ("plain", "kmeans", 100, False),
                          ("plain", "kmeans", 30, True), ("plain", "kmeans", 50, True), ("plain", "random", 30, False),
                          ("plain", "random", 50, False), ("plain", "snap", 30, False), ("plain", "snap", 50, False),
                          ("plain", "snapw", 50, False), ("mlp", "kmeans", 50, False)],
                   "sv": [("plain", "kmeans", 50, False), ("plain", "kmeans", 100, False), ("plain", "kmeans", 50, True),
                          ("plain", "random", 50, False), ("plain", "snapw", 50, False), ("mlp", "kmeans", 50, False)]}
        for env, arms in c1_arms.items():
            for rep in C1:
                for layer, plc, k, mv in arms:
                    a = Arm(env, rep, layer, plc, k, mv, s if mv else 1.0)
                    kw = dict(env=env, rep=rep, layer=layer, placement=plc, k=k, moving=mv, step=(f"{s:g}" if mv else None))
                    L.append(line(f"p0-faithful-{env}-{rep}-{a.arm_id}", [], _cmd("faithful", **kw)))
    elif ph == "0r":                    # Phase 0 faithfulness, rerun on the random subsample (correction, 2026-11-19)
        for line_ in jobs_phase("0"):
            name, deps, cmd = line_.split("\t")
            if name.startswith("p0-faithful-"):
                L.append("\t".join([name.replace("p0-faithful-", "p0r-faithful-"), deps, cmd + " --subsample random"]))
    elif ph == "3pre":                  # Phase 3: DH agents, banks, diagnostics, resolution diagnostic, delta hedge
        for c in COST:
            for b in COST_BASE:
                rep = f"{c}-{b}"
                L.append(line(f"p3-dh-bs-{rep}", [], _cmd("train-dh", env="bs", rep=rep)))
                L.append(line(f"p3-banks-bs-{rep}", [f"p3-dh-bs-{rep}"],
                              _cmd("bank", env="bs", rep=rep, kind="kmeans", ks="10,30,100"),
                              _cmd("diagnose", env="bs", rep=rep, placement="kmeans", k=10),
                              _cmd("diagnose", env="bs", rep=rep, placement="kmeans", k=30),
                              _cmd("resdiag", env="bs", rep=rep, banks="kmeans:10,kmeans:30,kmeans:100"),
                              _cmd("delta", env="bs", rep=rep)))
    elif ph == "3":                     # Phase 3: predictions (registered procedure), then the ProtoHedge arms
        L.append(line("p3-predict", [f"p3-banks-bs-{c}-{b}" for c in COST for b in COST_BASE], _cmd("predict")))
        for c in COST:
            for b in COST_BASE:
                rep = f"{c}-{b}"
                for k in (10, 30):
                    L.append(arm_line(Arm("bs", rep, "plain", "kmeans", k), "3", ["p3-predict"]))
                    L.append(arm_line(Arm("bs", rep, "plain", "kmeans", k, True, s), "3", ["p3-predict"]))
                L.append(arm_line(Arm("bs", rep, "plain", "kmeans", 100), "3", ["p3-predict"]))
                mv30 = Arm("bs", rep, "plain", "kmeans", 30, True, s)
                L.append(line(f"p3-snapbank-bs-{rep}-k30", [mv30.job], _cmd("snapbank", env="bs", rep=rep, kind="snap", k=30)))
                L.append(arm_line(Arm("bs", rep, "plain", "snapw", 30), "3", [f"p3-snapbank-bs-{rep}-k30"]))
                mv10 = Arm("bs", rep, "plain", "kmeans", 10, True, s)
                L.append(line(f"p3-mech-bs-{rep}-k10", [mv10.job], _cmd("mech", env="bs", rep=rep, placement="kmeans", k=10,
                                                                         moving=True, step=f"{s:g}")))
    elif ph == "5arms":                 # Phase 5 arms (STAGE_LOG 2026-11-19 13:03); choices resolve from the selections
        L.append(line("p5-pak5", ["p2-select-pak-bs", "p2-select-pak-sv"] + [f"p5-banks-{e}-{r}" for e in ("bs", "sv") for r in C2],
                      _cmd("select", what="pak5")))
        for rep in C2:
            bdep = f"p5-banks-bs-{rep}"
            for k in (10, 30, 100):
                L.append(arm_line(Arm("bs", rep, "plain", "kmeans", k), "5", [bdep]))
            for k in (10, 30):
                mv = Arm("bs", rep, "plain", "kmeans", k, True, s)
                L.append(arm_line(mv, "5", [bdep]))
                L.append(line(f"p5-finalbank-bs-{rep}-k{k}", [mv.job, "p4-select"],
                              _cmd("snapbank", env="bs", rep=rep, kind="final", k=k)))
                L.append(arm_line(Arm("bs", rep, "plain", "final", k), "5", [f"p5-finalbank-bs-{rep}-k{k}"]))
            L.append(arm_line(Arm("bs", rep, "plain", "beststatic", 30), "5", ["p5-pak5", "p2-select-static"]))
            tfm = Arm("bs", rep, "plain", "tfk", 30, True, s)
            L.append(arm_line(tfm, "5", [bdep, "p4-select"]))
            L.append(line(f"p5-tfownbank-bs-{rep}-k30", [tfm.job, "p4-select"],
                          _cmd("snapbank", env="bs", rep=rep, kind="tfown", k=30)))
            L.append(arm_line(Arm("bs", rep, "plain", "tfown", 30), "5", [f"p5-tfownbank-bs-{rep}-k30"]))
            for a in (Arm("bs", rep, "plain", "kmeans", 100), Arm("bs", rep, "plain", "final", 30),
                      Arm("bs", rep, "plain", "kmeans", 30), Arm("bs", rep, "plain", "kmeans", 30, True, s)):
                kw = dict(env="bs", rep=rep, layer="plain", placement=a.placement, k=a.k, moving=a.moving,
                          step=(f"{s:g}" if a.moving else None))
                L.append(line(f"p5-faithful-bs-{rep}-{a.arm_id}", [a.job], _cmd("faithful", **kw)))
        for rep in C2:
            bdep = f"p5-banks-sv-{rep}"
            L.append(line(f"p5-banks2-sv-{rep}", [bdep], _cmd("bank", env="sv", rep=rep, kind="kmeans", ks="100")))
            fx = Arm("sv", rep, "plain", "kmeans", 50, False, 1.0, "auto", "auto")
            mv = Arm("sv", rep, "plain", "kmeans", 50, True, s, "auto", "auto")
            L.append(arm_line(fx, "5", [bdep, "p1-select"]))
            L.append(arm_line(mv, "5", [bdep, "p1-select"]))
            L.append(line(f"p5-finalbank-sv-{rep}-k50", [mv.job, "p4-select"],
                          _cmd("snapbank", env="sv", rep=rep, kind="final", k=50, init="auto", metric="auto")))
            L.append(arm_line(Arm("sv", rep, "plain", "final", 50, False, 1.0, "auto", "auto"), "5", [f"p5-finalbank-sv-{rep}-k50"]))
            L.append(arm_line(Arm("sv", rep, "plain", "beststatic", 50, False, 1.0, "auto", "auto"), "5",
                              ["p5-pak5", "p2-select-static", "p1-select"]))
            L.append(arm_line(Arm("sv", rep, "plain", "kmeans", 500), "5", [bdep]))
            L.append(arm_line(Arm("sv", rep, "mlp", "kmeans", 100), "5", [f"p5-banks2-sv-{rep}"]))
            for a in (fx, Arm("sv", rep, "plain", "final", 50, False, 1.0, "auto", "auto")):
                kw = dict(env="sv", rep=rep, layer="plain", placement=a.placement, k=a.k, init="auto", metric="auto")
                L.append(line(f"p5-faithful-sv-{rep}-{a.arm_id}", [a.job], _cmd("faithful", **kw)))
    else:
        raise SystemExit("unknown phase block %s" % ph)
    return L


def cmd_jobs(args):
    print("\n".join(l for ph in args.blocks.split(",") for l in jobs_phase(ph)))


def main(argv=None):
    global ROOT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["bank", "snapbank", "diagnose", "train", "evaluate", "train-dh", "select", "jobs",
                                        "faithful", "resdiag", "delta", "mech", "predict"])
    p.add_argument("--banks", default=None, help="resdiag: placement:K list, e.g. kmeans:10,kmeans:30")
    p.add_argument("--subsample", choices=["first", "random"], default="random", help="faithful: which 20,000 paths")
    p.add_argument("--env", choices=["bs", "sv"])
    p.add_argument("--rep", default="paper")
    p.add_argument("--layer", choices=["plain", "mlp"], default="plain")
    p.add_argument("--placement", default="kmeans")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--ks", default=None)
    p.add_argument("--lams", default="0.5,1,2")
    p.add_argument("--kind", default=None)
    p.add_argument("--moving", action="store_true")
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--init", choices=["std", "ls", "auto"], default="std")
    p.add_argument("--metric", choices=["unw", "fw", "auto"], default="unw")
    p.add_argument("--stage", default="?")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--samples", type=int, default=None, help="smoke tests only")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--what", default=None)
    p.add_argument("--blocks", default=None)
    p.add_argument("--root", default=None)
    a = p.parse_args(argv)
    if a.root:
        ROOT = Path(a.root).resolve()
    if a.rep not in all_reps() and a.command not in ("select", "jobs", "predict"):
        raise SystemExit("unknown replicate %s" % a.rep)
    {"bank": cmd_bank, "snapbank": cmd_snapbank, "diagnose": cmd_diagnose, "train": cmd_train,
     "evaluate": cmd_evaluate, "train-dh": cmd_train_dh, "select": cmd_select, "jobs": cmd_jobs,
     "faithful": cmd_faithful, "resdiag": cmd_resdiag, "delta": cmd_delta, "mech": cmd_mech,
     "predict": cmd_predict}[a.command](a)


if __name__ == "__main__":
    main()
