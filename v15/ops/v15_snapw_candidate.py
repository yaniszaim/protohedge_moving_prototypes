"""V15: moving prototypes in the authors' ProtoHedge TensorFlow pipeline.

Plan: ``docs/V15_EXPERIMENT_PLAN.md`` (v2, approved 2026-11-13).  Everything
runs through the authors' code (``protohedge-main``, imported unmodified via
``protohedge_repro/ph_original.py``) with the Stage 0 vanilla Deep Hedging
agents, prototype banks, trainer configuration and test sets.  New layers are
subclasses swapped in for one process, exactly as in
``protohedge_repro/repro_variants.py``.

Arms
    --layer plain   softmax(-||x - p||^2) on standardized features (no encoder)
    --layer mlp     the released ClusteredProtoLayer (MLP encoder on x and p)
    --placement kmeans|random   k-means medoids (paper) or random real states
    --placement snap            the real states of a moving plain k-means arm's snapped readout
                                (extract-snap); the fixed arm refits the labels from scratch
    --placement snapw           the same snap bank; the fixed arm starts from the moving arm's trained
                                labels and scalar weights (warm start; ProtoPNet's last-layer step
                                after projection) and is then trained like every fixed arm
    --moving --step s           p = p0 + s * theta, theta initialised at 0 and
                                trained jointly from epoch 0 (no trust radius)
    --null                      second TensorFlow seed, same data and bank

Commands (one process per command, so TensorFlow seeding matches a fresh run):
    extract    banks at new K for a replicate (kmeans and/or random)
    extract-snap  bank of the snapped readout of a moving plain k-means arm
    diagnose   pre-training "when" predictors of a bank (no training)
    train      train one arm (800 epochs, the paper's settings)
    evaluate   dev set (20k) and the Stage 0 100k test set, paired with DH;
               moving arms also get the snapped readout
    summarize  tables and gate quantities across replicates
    jobs       print the job lines of a stage for queue_runner.py
    pilot      Stage 2a rule for the step scale s (development set)
    gate2      Stage 2b criteria: benefit, efficiency, transparency, snapping,
               seed null, stop rule, reliability
    diagnose-arm  Stage 3 mechanism readouts of a trained arm (movement, usage,
               cell homogeneity of the DH policy, distance to real states)
    diagnose-detail  exploratory: distillation error of banks by time step,
               where prototypes sit, trained fixed arms' open-loop error
    when       Stage 3 tests W1-W4, efficiency table, mechanism summary
    snapfit    snap-and-refit readouts: gain over the fixed twin, refit retention, comparisons
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "protohedge_repro"))
import repro  # noqa: E402  (Stage 0 helpers and protocol constants)

PY = "/opt/anaconda3/envs/ph_tf213/bin/python"
STAGE0 = "paper800"
ROOT = REPO / ".deephedging_real_runs" / "v15"          # overridden by --root

DEV = {"bs": (20261121, 20_000), "sv": (20261122, 20_000)}          # development choices only
TEST = repro.LARGE_TEST                                              # Stage 0 test sets (Stages 1-3)
CONFIRM_TEST = {"bs": (20261131, 100_000), "sv": (20261132, 100_000)}  # Stage 4 only
DEFAULT_TF_SEED = 423423423
NULL_TF_OFFSET = 7919
EPOCHS = 800
M_REL = 0.004                     # negligible margin, fraction of |U_DH| (paper: "less than 0.40%")
DISTILL_STATES = 200_000

# Stage 0 fits that are V15 arms (same pipeline, bank, data and seed).
STAGE0_ARMS = {("bs", "plain", "kmeans", 100): "ph_plain",
               ("bs", "mlp", "kmeans", 100): "ph",
               ("sv", "mlp", "kmeans", 500): "ph"}

# Stage 4 (confirmation; plan section 5): fresh replicates c1-c8 with new training-data and TensorFlow
# seeds and their own vanilla DH agents (trained by repro.cmd_train, unchanged, into ROOT/confirm_dh).
# They are registered in repro.REPLICATES only inside a process run with --rep c<i> (main), so no
# development command (jobs, gate2, when, summarize) ever iterates over them.
CONFIRM_REPLICATES = {f"c{i}": dict(world_seed=1200 + i, tf_seed=2200 + i) for i in range(1, 9)}


def is_confirm(rep: str) -> bool:
    return rep in CONFIRM_REPLICATES


def dh_profile(rep: str) -> str:
    """repro profile of a replicate's vanilla DH agent: Stage 0 for development replicates; for Stage 4
    an absolute path under ROOT (repro joins RUN_ROOT / profile, which keeps an absolute profile)."""
    return str(ROOT / "confirm_dh") if is_confirm(rep) else STAGE0


# ---------------------------------------------------------------------------
# Arms and paths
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
    null: bool = False
    fresh: bool = False          # refit with V15 seeding even where a Stage 0 fit exists

    @property
    def arm_id(self) -> str:
        s = f"{self.layer}-{self.placement}-k{self.k}-" + (f"mov-s{self.step:g}" if self.moving else "fix")
        return s + ("-null" if self.null else "") + ("-fresh" if self.fresh else "")


def arm_from_args(a) -> Arm:
    return Arm(a.env, a.rep, a.layer, a.placement, int(a.k), bool(a.moving), float(a.step), bool(a.null),
               bool(a.fresh))


def arm_dir(arm: Arm) -> Path:
    return ROOT / arm.env / arm.rep / "arms" / arm.arm_id


def stage0_source(arm: Arm) -> Path | None:
    if arm.moving or arm.null or arm.fresh or is_confirm(arm.rep):
        return None
    name = STAGE0_ARMS.get((arm.env, arm.layer, arm.placement, arm.k))
    return repro.rep_dir(STAGE0, arm.env, arm.rep) / name if name else None


def weights_file(arm: Arm) -> Path:
    src = stage0_source(arm)
    return (src if src is not None else arm_dir(arm)) / "best_weights.pkl"


def bank_path(env: str, rep: str, placement: str, k: int) -> Path:
    if placement == "kmeans" and k == repro.PAPER_K[env] and not is_confirm(rep):
        return repro.prototype_path(STAGE0, env, rep, k)
    if placement == "snapw":                    # the warm-start refit trains on the snap bank itself
        placement = "snap"
    return ROOT / env / rep / "banks" / f"{placement}_k{k}.pkl"


def tf_seed(rep: str) -> int:
    s = repro.REPLICATES[rep]["tf_seed"]
    return DEFAULT_TF_SEED if s is None else int(s)


# ---------------------------------------------------------------------------
# Layers
# ---------------------------------------------------------------------------

def install_layer(layer: str, moving: bool):
    """Swap the prototype layer used by ProtoAgent for this process.

    The released layer draws its initial weights with unseeded Keras
    initializers, which ``tf.random.set_seed`` does not control: two runs of
    the same configuration start from different weights.  The V15 layers draw
    the same distributions (actions N(0, 0.05^2) as Keras 'random_normal'; MLP
    kernels Glorot-uniform, zero biases) from ``v15_init_seed``, so a fixed arm
    and its moving twin start from identical weights and the seed-null arm
    differs only through its seed.  The forward computation is the released one.
    """
    import tensorflow as tf
    import deephedging.agents as agents
    from deephedging.layers import ClusteredProtoLayer

    class _Base(ClusteredProtoLayer):
        is_moving = moving

        def __init__(self, nInst, prototypes, config, name=None):
            super().__init__(nInst, prototypes, config, name=name)
            seed = int(config("v15_init_seed", DEFAULT_TF_SEED, int, "V15 seed of the initial weights"))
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
                P, D = (int(v) for v in self.prototypes.shape)
                self.proto_offset = self.add_weight(
                    name="proto_offset", shape=(P, D), initializer="zeros", trainable=True, dtype=tf.float32)

        def current_prototypes(self):
            if moving:
                return self.prototypes + self.proto_step * self.proto_offset
            return self.prototypes

        def call(self, x):
            p = self.current_prototypes()
            if layer == "mlp":                                       # same call order as the released layer
                x = self.pre_mlp(x)
                p = self.pre_mlp(p)
            diff = tf.expand_dims(x, axis=1) - tf.expand_dims(p, axis=0)    # [B, P, D]
            distances = tf.reduce_sum(tf.square(diff), axis=2)               # [B, P]
            similarities = tf.nn.softmax(-distances, axis=1)
            bounded = self.softclip(self.prototype_actions_unbounded, self.lbnd, self.ubnd)
            return tf.matmul(similarities, bounded)

    _Base.__name__ = f"V15{layer.capitalize()}{'Moving' if moving else 'Fixed'}ProtoLayer"
    agents.ClusteredProtoLayer = _Base
    return _Base


def gym_config(config, arm: Arm, bank: Path):
    repro.ph_gym_config(config, arm.rep, bank)
    config.gym.user_version = f"v15_{arm.layer}_{'mov' if arm.moving else 'fix'}_v1"
    seed = tf_seed(arm.rep) + (NULL_TF_OFFSET if arm.null else 0)
    config.gym.agent.v15_init_seed = int(seed)
    if arm.moving:
        config.gym.agent.v15_proto_step = float(arm.step)
    if arm.null:
        config.gym.tensorflow.seed = int(seed)


def build_gym(arm: Arm, bank: Path):
    from cdxbasics.config import Config
    from deephedging.gym import VanillaDeepHedgingGym
    config = Config()
    gym_config(config, arm, bank)
    return VanillaDeepHedgingGym(config.gym)


def load_arm(arm: Arm, world):
    install_layer(arm.layer, arm.moving)
    gym = build_gym(arm, bank_path(arm.env, arm.rep, arm.placement, arm.k))
    gym(repro.slice_tree(world.tf_data, 0, 64))
    with open(weights_file(arm), "rb") as f:
        gym.set_weights(pickle.load(f))
    return gym


# ---------------------------------------------------------------------------
# DH-visited states (the pool k-means uses) and DH evaluations
# ---------------------------------------------------------------------------

def dh_states(env: str, dh, world):
    r = dh(world.tf_data)
    actions = np.asarray(r["actions"])
    price = world.data.features.per_step["price"]
    time_left = world.data.features.per_step["time_left"]
    if env == "bs":
        a = actions[:, :, 0]
        delta = np.cumsum(a, axis=1) - a
        X = np.stack([delta, price, time_left], axis=2).reshape(-1, 3)
        A = a.reshape(-1, 1)
    else:
        delta = np.cumsum(actions, axis=1) - actions
        X = np.stack([delta[:, :, 0].reshape(-1), delta[:, :, 1].reshape(-1),
                      price[:, :, 0].reshape(-1), price[:, :, 1].reshape(-1),
                      time_left.reshape(-1)], axis=1)
        A = actions.reshape(-1, actions.shape[-1])
    n, t = actions.shape[0], actions.shape[1]
    return X, A, np.repeat(np.arange(n), t), np.asarray(r["gains"])


def dh_eval(env: str, rep: str, set_name: str, dh, test) -> dict:
    """Per-path DH results on an evaluation set, cached per replicate."""
    path = ROOT / env / rep / f"dh_eval_{set_name}.npz"
    if path.exists():
        z = np.load(path)
        return {k: z[k] for k in z.files}
    r = repro.run_gym(dh, test)
    out = {k: r[k] for k in ("utility", "utility0", "gains", "cost")}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)
    return out


def nearest_rows(Q, X, chunk=4096):
    """Index of the nearest row of X for every row of Q (squared Euclidean)."""
    Xn = (X * X).sum(1)
    idx = np.empty(len(Q), dtype=np.int64)
    dist = np.empty(len(Q))
    for i in range(0, len(Q), chunk):
        q = Q[i:i + chunk]
        d = (q * q).sum(1)[:, None] - 2.0 * q @ X.T + Xn[None, :]
        j = d.argmin(1)
        idx[i:i + chunk] = j
        dist[i:i + chunk] = np.sqrt(np.maximum(d[np.arange(len(q)), j], 0.0))
    return idx, dist


def nn_spacing(P) -> float:
    d = ((P[:, None, :] - P[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    return float(np.median(np.sqrt(d.min(1))))


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_extract(args):
    repro.setup(args.threads)
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    from sklearn.preprocessing import StandardScaler
    world, _ = repro.build_worlds(args.env, args.rep, args.samples)
    dh = repro.load_trained("dh", dh_profile(args.rep), args.env, args.rep, world)
    X, _, _, _ = dh_states(args.env, dh, world)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)                     # as prototypes_extraction.ipynb
    s0 = repro.prototype_path(STAGE0, args.env, args.rep, repro.PAPER_K[args.env])
    if s0.exists() and not args.samples:
        ref = pickle.load(open(s0, "rb"))["scaler"]
        dm = float(np.abs(ref.mean_ - scaler.mean_).max())
        ds = float(np.abs(ref.scale_ - scaler.scale_).max())
        print("scaler vs Stage 0 bank: max |d mean| %.2e, max |d scale| %.2e" % (dm, ds))
        if dm > 1e-6 or ds > 1e-6:
            raise SystemExit("DH-visited states differ from the Stage 0 extraction")
    unique = np.unique(X_scaled, axis=0)
    for k in [int(v) for v in args.ks.split(",")]:
        path = bank_path(args.env, args.rep, args.placement, k)
        if path.exists():
            print("exists:", path)
            continue
        t0 = time.time()
        if args.placement == "kmeans":
            km = KMeans(n_clusters=k, random_state=0, n_init="auto")
            labels = km.fit_predict(X_scaled)
            protos = []
            for c in range(k):
                pts = X_scaled[labels == c]
                if len(pts) == 0:
                    continue
                i, _ = pairwise_distances_argmin_min(km.cluster_centers_[c].reshape(1, -1), pts)
                protos.append(pts[i[0]])
            protos = np.stack(protos)
        else:
            r_ix = (10 + int(args.rep[1:])) if is_confirm(args.rep) else list(repro.REPLICATES).index(args.rep)
            seed = 50_000 + 1000 * ("bs", "sv").index(args.env) + 100 * r_ix + k
            protos = unique[np.random.default_rng(seed).choice(len(unique), size=k, replace=False)]
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"prototypes": protos, "scaler": scaler}, f)
        print("%s k=%d: %d prototypes (%d unique), spacing %.3f, %.1fs" % (
            args.placement, k, len(protos), len(np.unique(protos, axis=0)), nn_spacing(protos), time.time() - t0))


def cmd_extract_snap(args):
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


def cmd_diagnose(args):
    """Pre-training 'when' predictors of a bank (plan, Stage 1)."""
    repro.setup(args.threads)
    out_path = ROOT / args.env / args.rep / "diagnostics" / f"{args.placement}_k{args.k}.json"
    if out_path.exists() and not args.force:
        print("exists:", out_path)
        return
    world, _ = repro.build_worlds(args.env, args.rep, args.samples)
    dh = repro.load_trained("dh", dh_profile(args.rep), args.env, args.rep, world)
    bank = pickle.load(open(bank_path(args.env, args.rep, args.placement, args.k), "rb"))
    P, scaler = np.asarray(bank["prototypes"], dtype=np.float64), bank["scaler"]
    X, A, path_idx, gains = dh_states(args.env, dh, world)
    Xs = scaler.transform(X)
    tail = gains[path_idx] <= np.median(gains)              # states on the CVaR50 tail paths
    # quantization error
    _, qd = nearest_rows(Xs, P)
    q2 = qd ** 2
    # open-loop distillation: least squares of the plain-similarity policy on the DH policy
    K = len(P)
    G = np.zeros((K, K))
    b = np.zeros((K, A.shape[1]))
    def sim(chunk):
        d = ((chunk[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        d -= d.min(1, keepdims=True)
        e = np.exp(-d)
        return e / e.sum(1, keepdims=True)
    for i in range(0, len(Xs), 4096):
        S = sim(Xs[i:i + 4096])
        G += S.T @ S
        b += S.T @ A[i:i + 4096]
    G /= len(Xs)
    b /= len(Xs)
    # least squares within the layer's action bounds (the softclip range), solved exactly:
    # min_w 0.5 w'Gw - b'w  s.t.  -5 < w < 5   (convex; the unconstrained solution is
    # ill-conditioned for dense banks and clipping it afterwards is not a least-squares fit)
    from scipy.optimize import minimize
    lo, hi = -5.0 + 1e-3, 5.0 - 1e-3                          # ClusteredProtoLayer bounds
    W = np.zeros((K, A.shape[1]))
    for c in range(A.shape[1]):
        res_c = minimize(lambda w: (0.5 * w @ G @ w - b[:, c] @ w, G @ w - b[:, c]), np.zeros(K), jac=True,
                         method="L-BFGS-B", bounds=[(lo, hi)] * K, options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-12})
        W[:, c] = res_c.x
    at_bound = float((np.abs(W) > 4.99).mean())
    res = np.concatenate([(sim(Xs[i:i + 4096]) @ W - A[i:i + 4096]) for i in range(0, len(Xs), 4096)])
    sq = (res ** 2).sum(1)
    var = ((A - A.mean(0)) ** 2).sum(1)
    # closed loop: the distilled fixed policy run through the gym on the dev set
    install_layer("plain", False)
    arm = Arm(args.env, args.rep, "plain", args.placement, args.k)
    gym = build_gym(arm, bank_path(args.env, args.rep, args.placement, args.k))
    gym(repro.slice_tree(world.tf_data, 0, 64))
    layer = gym.agent.proto_layer
    bij = layer.softclip.softclip
    rel = (W - (-5.0)) / 10.0
    u = -5.0 + 10.0 * np.asarray(bij.inverse(rel.astype(np.float32)))
    layer.prototype_actions_unbounded.assign(u.astype(np.float32))
    check = float(np.abs(layer.prototype_actions.numpy() - W).max())
    seed, n = DEV[args.env]
    dev = world.clone(seed=int(seed), samples=int(args.samples and 2000 or n))
    r = repro.run_gym(gym, dev)
    dh_dev = dh_eval(args.env, args.rep, "dev" if not args.samples else "dev_smoke", dh, dev)
    c_dist, c_dh = repro.cvar_lower(r["gains"]), repro.cvar_lower(dh_dev["gains"])
    rec = {"env": args.env, "rep": args.rep, "placement": args.placement, "k": int(args.k),
           "n_states": int(len(Xs)), "spacing": nn_spacing(P),
           "quant_err_mean": float(q2.mean()), "quant_err_tail": float(q2[tail].mean()),
           "quant_err_p90": float(np.quantile(q2, 0.9)),
           "distill_rmse": float(np.sqrt(sq.mean())), "distill_rmse_tail": float(np.sqrt(sq[tail].mean())),
           "distill_r2": float(1 - sq.sum() / var.sum()), "distill_frac_at_bound": at_bound,
           "distill_actions_check": check,
           "distill_cvar50_dev": c_dist, "dh_cvar50_dev": c_dh,
           "distill_gap_dev": c_dist - c_dh, "distill_gap_rel_dev": (c_dist - c_dh) / abs(c_dh)}
    repro.write_json(out_path, rec)
    print(json.dumps(rec, indent=1))


def cmd_train_dh(args):
    """Stage 4: the vanilla Deep Hedging agent of a confirmation replicate. This is repro.cmd_train
    (Stage 0's command, unchanged: the notebooks' DH configuration, 800 epochs) with the replicate's own
    seeds and ROOT/confirm_dh as its output directory."""
    if not is_confirm(args.rep):
        raise SystemExit("train-dh is for the Stage 4 replicates; development replicates use the Stage 0 agents")
    repro.cmd_train(argparse.Namespace(profile=dh_profile(args.rep), env=args.env, rep=args.rep, k=None,
                                       epochs=args.epochs, samples=args.samples, threads=args.threads,
                                       force=args.force), "dh")


def _warm_start(arm: Arm, gym, world) -> dict:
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
    if stage0_source(arm) is not None:
        print("Stage 0 fit reused:", stage0_source(arm))
        return
    d = arm_dir(arm)
    if (d / "best_weights.pkl").exists() and not args.force:
        print("already trained:", d)
        return
    bank = bank_path(arm.env, arm.rep, arm.placement, arm.k)
    if not bank.exists():
        raise SystemExit("missing bank %s (run extract)" % bank)
    repro.setup(args.threads)
    install_layer(arm.layer, arm.moving)
    from cdxbasics.config import Config
    from deephedging.world import SimpleWorld_Spot_ATM
    from deephedging.gym import VanillaDeepHedgingGym
    from deephedging.trainer import train
    d.mkdir(parents=True, exist_ok=True)
    config = Config()
    repro.world_config(config, arm.env, arm.rep, args.samples)
    gym_config(config, arm, bank)
    repro.trainer_config(config, arm.env, "ph", args.epochs, d / "cache")
    world = SimpleWorld_Spot_ATM(config.world)
    val_world = world.clone(samples=world.nSamples // 10)
    gym = VanillaDeepHedgingGym(config.gym)
    warm = _warm_start(arm, gym, world) if arm.placement == "snapw" else None
    t0 = time.time()
    train(gym=gym, world=world, val_world=val_world, config=config.trainer)
    seconds = time.time() - t0
    usage = config.usage_report()
    config.done()
    with open(d / "best_weights.pkl", "wb") as f:
        pickle.dump(gym.get_weights(), f)
    progress = repro.read_progress(d / "cache")
    layer = gym.agent.proto_layer
    rec = {"arm": arm.__dict__, "arm_id": arm.arm_id, "stage": args.stage, "bank": str(bank),
           "epochs": args.epochs, "samples": world.nSamples, "train_seconds": seconds,
           "threads": args.threads, "trainable_weights": int(gym.num_trainable_weights),
           "tf_seed": tf_seed(arm.rep) + (NULL_TF_OFFSET if arm.null else 0),
           "layer_class": type(layer).__name__, "environment": repro.environment_record()}
    if progress is not None:
        rec["best_epoch"] = int(progress.best_epoch) + 1
        rec["best_training_loss"] = float(progress.best_loss)
        repro.write_json(d / "curves.json", {"training_loss": [float(x) for x in progress.losses.training],
                                             "val_loss": [float(x) for x in progress.losses.val]})
    dh_meta = json.load(open(repro.rep_dir(dh_profile(arm.rep), arm.env, arm.rep) / "dh" / "metadata.json"))
    rec["dh_best_training_loss"] = dh_meta.get("best_training_loss")
    if warm is not None:
        rec["warm_start"] = warm
    if arm.moving:
        p0 = layer.prototypes.numpy()
        disp = np.linalg.norm(layer.current_prototypes().numpy() - p0, axis=1)
        sp = nn_spacing(p0)
        rec["displacement"] = {"spacing": sp, "median": float(np.median(disp)), "max": float(disp.max()),
                               "median_over_spacing": float(np.median(disp) / sp),
                               "frac_over_half_spacing": float((disp > 0.5 * sp).mean())}
    repro.write_json(d / "metadata.json", rec)
    (d / "config_usage.txt").write_text(usage)
    print(json.dumps({k: v for k, v in rec.items() if k != "environment"}, indent=1, default=float))


def _evaluate_sets(arm, gym, dh, world, sets, label=""):
    out = {}
    for name, (seed, n) in sets.items():
        test = world.clone(seed=int(seed), samples=int(n))
        r_dh = dh_eval(arm.env, arm.rep, name, dh, test)
        r = repro.run_gym(gym, test)
        rec = {"seed": int(seed), "samples": int(n), "dh": repro.model_metrics({**r_dh, "payoff": r["payoff"],
               "pnl": r["pnl"]}), "ph": repro.model_metrics(r),
               "ph_minus_dh": repro.summarize_pair(r, r_dh)}
        rec["rel_gap"] = rec["ph_minus_dh"]["mean_utility_diff"] / abs(rec["dh"]["mean_utility"])
        out[name] = rec
        np.savez_compressed(arm_dir(arm) / f"paths_{name}{label}.npz", utility=r["utility"].astype(np.float32),
                            gains=r["gains"].astype(np.float32))
        print(arm.arm_id, label or "raw", name, "gap %+.5f (se %.5f, %+.2f%%)" % (
            rec["ph_minus_dh"]["mean_utility_diff"], rec["ph_minus_dh"]["mean_utility_diff_se"], 100 * rec["rel_gap"]))
    return out


def cmd_evaluate(args):
    arm = arm_from_args(args)
    d = arm_dir(arm)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "eval.json").exists() and not args.force:
        print("already evaluated:", d)
        return
    repro.setup(args.threads)
    world, _ = repro.build_worlds(arm.env, arm.rep, args.samples)
    dh = repro.load_trained("dh", dh_profile(arm.rep), arm.env, arm.rep, world)          # standard agent first
    gym = load_arm(arm, world)
    sets = {"dev": DEV[arm.env], "test": TEST[arm.env]}
    if is_confirm(arm.rep):                 # Stage 4: its own test seed only (plan section 4)
        sets = {"confirm": CONFIRM_TEST[arm.env]}
    if args.samples:
        sets = {("confirm_smoke" if is_confirm(arm.rep) else "dev_smoke"):
                ((CONFIRM_TEST if is_confirm(arm.rep) else DEV)[arm.env][0], 2000)}
    out = {"arm": arm.__dict__, "arm_id": arm.arm_id, "weights": str(weights_file(arm)),
           "sets": _evaluate_sets(arm, gym, dh, world, sets)}
    if arm.moving:
        layer = gym.agent.proto_layer
        bank = pickle.load(open(bank_path(arm.env, arm.rep, arm.placement, arm.k), "rb"))
        X, _, _, _ = dh_states(arm.env, dh, world)
        pool = np.unique(bank["scaler"].transform(X), axis=0)
        p0 = layer.prototypes.numpy().astype(np.float64)
        theta = layer.proto_offset.numpy()
        p = layer.current_prototypes().numpy().astype(np.float64)
        j, dist = nearest_rows(p, pool)
        snapped = pool[j]
        sp = nn_spacing(p0)
        disp = np.linalg.norm(p - p0, axis=1)
        out["movement"] = {"spacing": sp, "disp_median": float(np.median(disp)), "disp_max": float(disp.max()),
                           "disp_median_over_spacing": float(np.median(disp) / sp),
                           "frac_disp_over_half_spacing": float((disp > 0.5 * sp).mean()),
                           "dist_to_real_median": float(np.median(dist)),
                           "dist_to_real_median_over_spacing": float(np.median(dist) / sp),
                           "n_unique_snapped": int(len(np.unique(j)))}
        layer.proto_offset.assign(((snapped - p0) / layer.proto_step).astype(np.float32))
        out["snapped"] = _evaluate_sets(arm, gym, dh, world, sets, label="_snapped")
        layer.proto_offset.assign(theta)
    out["environment"] = repro.environment_record()
    repro.write_json(d / "eval.json", out)


def _layer_pass(layer, Xs, P, acts, chunk=8192):
    """One streamed pass of the layer's similarity weights over standardized states Xs with
    prototypes P: argmax prototype per state, mean weight per prototype, and the policy W @ acts."""
    import tensorflow as tf
    own = np.empty(len(Xs), dtype=np.int64)
    usage = np.zeros(len(P))
    pol = np.empty((len(Xs), acts.shape[1]))
    p = tf.constant(P, dtype=tf.float32)
    if hasattr(layer, "pre_mlp"):
        p = layer.pre_mlp(p)
    for i in range(0, len(Xs), chunk):
        x = tf.constant(Xs[i:i + chunk], dtype=tf.float32)
        if hasattr(layer, "pre_mlp"):
            x = layer.pre_mlp(x)
        d = tf.reduce_sum(tf.square(tf.expand_dims(x, 1) - tf.expand_dims(p, 0)), axis=2)
        W = tf.nn.softmax(-d, axis=1).numpy().astype(np.float64)
        own[i:i + chunk] = W.argmax(1)
        usage += W.sum(0)
        pol[i:i + chunk] = W @ acts
    return own, usage / len(Xs), pol


def _cells(own, usage, A, tail):
    """Hard cells (argmax weight): usage and DH-action homogeneity of the cells."""
    K = len(usage)
    share = np.bincount(own, minlength=K) / len(own)
    within = 0.0
    for k in np.flatnonzero(share):
        a = A[own == k]
        within += len(a) * ((a - a.mean(0)) ** 2).sum(1).mean()
    ent = -(usage[usage > 0] * np.log(usage[usage > 0])).sum()
    tail_share = np.array([tail[own == k].mean() if share[k] > 0 else np.nan for k in range(K)])
    return {"policy_quant_err": float(within / len(own) / ((A - A.mean(0)) ** 2).sum(1).mean()),
            "n_dead": int((share == 0).sum()), "effective_prototypes": float(np.exp(ent)),
            "max_share": float(share.max()), "tail_share_weighted": float(np.nansum(share * tail_share))}


def _local_field(Xs, A, Q, market_cols, nn, m=256):
    """DH-policy sensitivity and local radius at query points Q (standardized units): the norm of
    the slope of a local linear fit of the DH actions on the m nearest DH-visited states (all
    features, and market features only, i.e. without the position features), and the distance to
    the m-th neighbour (small = dense)."""
    dist, idx = nn.kneighbors(Q, n_neighbors=m)
    full, market = np.empty(len(Q)), np.empty(len(Q))
    for i in range(len(Q)):
        Z = np.hstack([np.ones((m, 1)), Xs[idx[i]] - Q[i]])
        coef = np.linalg.lstsq(Z, A[idx[i]], rcond=None)[0][1:]          # [D, nInst]
        full[i] = np.linalg.norm(coef)
        market[i] = np.linalg.norm(coef[market_cols])
    return full, market, dist[:, -1]


def _field_summary(full, market, radius, usage, ref):
    """Prototype-level field values, with percentiles within the field over DH-visited states."""
    pct = lambda v, r: float(np.median([(r < x).mean() for x in v]))
    return {"sens_median": float(np.median(full)), "sens_market_median": float(np.median(market)),
            "sens_market_usage_weighted": float((usage * market).sum() / usage.sum()),
            "sens_market_percentile_median": pct(market, ref["market"]),
            "radius_median": float(np.median(radius)), "radius_percentile_median": pct(radius, ref["radius"])}


def _label_position_rho(acts, P, env):
    """M3 (STAGE_LOG 2026-11-14 14:20): rank correlation over prototypes between the action label of
    each instrument and the prototype's holding of that instrument (the position features), mean over
    instruments."""
    from scipy.stats import spearmanr
    cols = [0] if env == "bs" else [0, 1]          # bs: delta; sv: delta_1, delta_2 (dh_states order)
    return float(np.mean([spearmanr(acts[:, i], P[:, c])[0] for i, c in enumerate(cols)]))


def cmd_diagnose_arm(args):
    """Mechanism readouts of a trained arm (Stage 3): where prototypes moved and what changed,
    on the DH-visited training states (the pool the banks are drawn from)."""
    arm = arm_from_args(args)
    d = arm_dir(arm)
    smoke = "_smoke" if args.samples else ""            # smoke runs never write the real readout
    out_path = d / f"mechanism{smoke}.json"
    if out_path.exists() and not args.force:
        print("exists:", out_path)
        return
    if out_path.exists():                               # --force: keep the previous readout
        import shutil
        ts = time.strftime("%Y%m%d-%H%M%S")
        for f in (out_path, d / f"prototypes{smoke}.npz"):
            if f.exists():
                shutil.copy2(f, f.with_name(f"{f.stem}_prev-{ts}{f.suffix}"))
    repro.setup(args.threads)
    world, _ = repro.build_worlds(arm.env, arm.rep, args.samples)
    dh = repro.load_trained("dh", dh_profile(arm.rep), arm.env, arm.rep, world)
    gym = load_arm(arm, world)
    layer = gym.agent.proto_layer
    bank = pickle.load(open(bank_path(arm.env, arm.rep, arm.placement, arm.k), "rb"))
    scaler = bank["scaler"]
    X, A, path_idx, gains = dh_states(arm.env, dh, world)
    Xs = scaler.transform(X)
    tail = gains[path_idx] <= np.median(gains)
    var_a = ((A - A.mean(0)) ** 2).sum(1).mean()
    acts = layer.prototype_actions.numpy().astype(np.float64)
    p0 = layer.prototypes.numpy().astype(np.float64)
    p = layer.current_prototypes().numpy().astype(np.float64) if arm.moving else p0
    sp = nn_spacing(p0)
    rec = {"arm": arm.__dict__, "arm_id": arm.arm_id, "spacing0": sp, "n_states": int(len(Xs))}
    pool = np.unique(Xs, axis=0)
    # DH-policy sensitivity field (plan, Stage 3: "toward tail-path or high-sensitivity states?")
    from sklearn.neighbors import NearestNeighbors
    market_cols = [1, 2] if arm.env == "bs" else [2, 3, 4]    # price(s) and time_left; not the positions
    nn = NearestNeighbors().fit(Xs)
    ref_idx = np.random.default_rng(12345).choice(len(Xs), size=min(2000, len(Xs)), replace=False)
    rf, rm, rr = _local_field(Xs, A, Xs[ref_idx], market_cols, nn)
    ref = {"market": rm, "radius": rr}
    rec["field_reference"] = {"sens_median": float(np.median(rf)), "sens_market_median": float(np.median(rm)),
                              "radius_median": float(np.median(rr)), "n": int(len(ref_idx)), "m": 256}
    fields = {}
    for tag, P in (("initial", p0), ("trained", p)) if arm.moving else (("trained", p0),):
        own, usage, pol = _layer_pass(layer, Xs, P, acts)
        _, qd = nearest_rows(Xs, P)
        _, dreal = nearest_rows(P, pool)
        fields[tag] = _local_field(Xs, A, P, market_cols, nn)
        rec[tag] = dict(_cells(own, usage, A, tail),
                        state_quant_err=float((qd ** 2).mean()), state_quant_err_tail=float((qd[tail] ** 2).mean()),
                        spacing=nn_spacing(P), dist_to_real_median=float(np.median(dreal)),
                        dist_to_real_max=float(dreal.max()),
                        field=_field_summary(*fields[tag], usage, ref))
        if tag == "trained":          # the arm's own actions at its own positions (the fixed twin's
            rec[tag].update(          # readout is the comparison for a moving arm)
                open_loop_r2_vs_dh=float(1 - ((pol - A) ** 2).sum(1).mean() / var_a),
                open_loop_r2_vs_dh_tail=float(1 - ((pol[tail] - A[tail]) ** 2).sum(1).mean() / var_a))
            # label fidelity (exploratory, STAGE_LOG 2026-11-14 01:55): is a prototype's action the
            # trade made at its state?  DH trade at the nearest DH-visited state, the arm's policy at
            # the prototype itself, and the prototype's own action label, in units of the SD of the
            # DH rebalancing trades (steps after t=0)
            n_paths = int(path_idx.max()) + 1
            late = np.tile(np.arange(len(Xs) // n_paths), n_paths) > 0
            sd_late = float(np.sqrt(((A[late] - A[late].mean(0)) ** 2).sum(1).mean()))
            j_near, _ = nearest_rows(P, Xs)
            _, _, pol_at_p = _layer_pass(layer, P, P, acts)
            dh_at_p = A[j_near]
            rec[tag].update(
                action_abs_max=float(np.abs(acts).max()), action_abs_median=float(np.median(np.abs(acts))),
                dh_rebalancing_trade_sd=sd_late,
                label_err_median_over_sd=float(np.median(np.linalg.norm(acts - dh_at_p, axis=1)) / sd_late),
                policy_at_prototype_err_median_over_sd=float(np.median(np.linalg.norm(pol_at_p - dh_at_p, axis=1)) / sd_late),
                # label self-consistency (STAGE_LOG 2026-11-14 09:05): the label against the arm's own
                # policy at the prototype's state
                label_vs_policy_median_over_sd=float(np.median(np.linalg.norm(acts - pol_at_p, axis=1)) / sd_late),
                frac_labels_outside_dh_range=float(((acts < A.min(0)) | (acts > A.max(0))).any(1).mean()),
                # M3 (STAGE_LOG 2026-11-14 14:20): labels against the arm's own positions' holdings
                label_position_spearman=_label_position_rho(acts, P, arm.env))
    if arm.moving:
        disp = p - p0
        nrm = np.linalg.norm(disp, axis=1)
        dd = ((p[:, None, :] - p[None, :, :]) ** 2).sum(-1) ** 0.5
        np.fill_diagonal(dd, np.inf)
        raw0, raw1 = scaler.inverse_transform(p0), scaler.inverse_transform(p)
        names = ["delta", "price", "time_left"] if arm.env == "bs" else ["delta_1", "delta_2", "price_1", "price_2", "time_left"]
        rec["movement"] = {"disp_median_over_spacing": float(np.median(nrm) / sp), "disp_max_over_spacing": float(nrm.max() / sp),
                           "frac_over_half_spacing": float((nrm > 0.5 * sp).mean()),
                           "merged_pairs_0.1_spacing": int((dd < 0.1 * sp).sum() // 2),
                           "mean_shift_raw": {n: float(v) for n, v in zip(names, (raw1 - raw0).mean(0))},
                           "mean_abs_shift_std": {n: float(v) for n, v in zip(names, np.abs(disp).mean(0))},
                           "initial_raw_mean": {n: float(v) for n, v in zip(names, raw0.mean(0))},
                           "trained_raw_mean": {n: float(v) for n, v in zip(names, raw1.mean(0))}}
        from scipy.stats import spearmanr
        (_, m0, r0), (_, m1, r1) = fields["initial"], fields["trained"]
        rec["movement"].update({
            "frac_sens_market_increased": float((m1 > m0).mean()),
            "frac_radius_decreased": float((r1 < r0).mean()),                     # moved to denser states
            "spearman_disp_vs_initial_sens_market": float(spearmanr(nrm, m0)[0]),
            "spearman_disp_vs_initial_radius": float(spearmanr(nrm, r0)[0]),
            # M3 context (descriptive): the trained labels at the initial positions
            "label_position_spearman_at_initial_positions": _label_position_rho(acts, p0, arm.env)})
        np.savez_compressed(d / f"prototypes{smoke}.npz", initial=p0, trained=p, actions=acts,
                            sens_market_initial=m0, sens_market_trained=m1, radius_initial=r0, radius_trained=r1)
    repro.write_json(out_path, rec)
    print(json.dumps(rec, indent=1, default=float))


def _distill_fit(Xs, A, P, chunk=4096):
    """The least-squares distillation of cmd_diagnose (same math), returning the policy on Xs,
    the hard owner and mean similarity weight of every prototype."""
    from scipy.optimize import minimize
    K = len(P)

    def sim(c):
        d = ((c[:, None, :] - P[None, :, :]) ** 2).sum(-1)
        d -= d.min(1, keepdims=True)
        e = np.exp(-d)
        return e / e.sum(1, keepdims=True)
    G, b, usage = np.zeros((K, K)), np.zeros((K, A.shape[1])), np.zeros(K)
    own = np.empty(len(Xs), dtype=np.int64)
    for i in range(0, len(Xs), chunk):
        S = sim(Xs[i:i + chunk])
        G += S.T @ S
        b += S.T @ A[i:i + chunk]
        usage += S.sum(0)
        own[i:i + chunk] = S.argmax(1)
    G /= len(Xs)
    b /= len(Xs)
    lo, hi = -5.0 + 1e-3, 5.0 - 1e-3
    W = np.zeros((K, A.shape[1]))
    for c in range(A.shape[1]):
        r = minimize(lambda w: (0.5 * w @ G @ w - b[:, c] @ w, G @ w - b[:, c]), np.zeros(K), jac=True,
                     method="L-BFGS-B", bounds=[(lo, hi)] * K, options={"maxiter": 20000, "ftol": 1e-15, "gtol": 1e-12})
        W[:, c] = r.x
    pol = np.concatenate([sim(Xs[i:i + chunk]) @ W for i in range(0, len(Xs), chunk)])
    return W, pol, own, usage / len(Xs)


def _by_step(pol, A, step, T):
    """Share of the DH-action variance left unexplained, by time step (sums to 1 - R^2)."""
    mu = A.mean(0)
    tot = ((A - mu) ** 2).sum()
    sq = ((pol - A) ** 2).sum(1)
    late = step > 0
    rows = [{"step": j, "err_share": float(sq[step == j].sum() / tot),
             "var_share": float(((A[step == j] - mu) ** 2).sum() / tot),
             "rmse": float(np.sqrt(sq[step == j].mean())),
             "dh_mean": [float(v) for v in A[step == j].mean(0)],
             "policy_mean": [float(v) for v in pol[step == j].mean(0)]} for j in range(T)]
    return {"r2": float(1 - sq.sum() / tot),
            "r2_after_t0": float(1 - sq[late].sum() / ((A[late] - A[late].mean(0)) ** 2).sum()),
            "by_step": rows}


def cmd_diagnose_detail(args):
    """Exploratory (not a pre-registered predictor): why does a bank distill well or badly?
    For each bank of one replicate: the distillation error by time step, where the prototypes
    sit (time steps, distance of the t=0 state), hard-cell homogeneity of the DH policy, and the
    same breakdown for the trained fixed plain arm's open-loop policy where that arm exists."""
    repro.setup(args.threads)
    smoke = "_smoke" if args.samples else ""
    out_dir = ROOT / args.env / args.rep / "diagnostics" / f"detail{smoke}"   # not globbed by summarize
    world, _ = repro.build_worlds(args.env, args.rep, args.samples)
    dh = repro.load_trained("dh", dh_profile(args.rep), args.env, args.rep, world)
    X, A, path_idx, gains = dh_states(args.env, dh, world)
    n_paths = int(path_idx.max()) + 1
    T = len(X) // n_paths
    step = np.tile(np.arange(T), n_paths)
    tail = gains[path_idx] <= np.median(gains)
    tcol = X.shape[1] - 1                                   # time_left is the last feature in both worlds
    grid = np.array([X[step == j, tcol].mean() for j in range(T)])
    for item in args.banks.split(","):
        placement, k = item.split(":")
        k = int(k)
        out_path = out_dir / f"{placement}_k{k}.json"
        if out_path.exists() and not args.force:
            print("exists:", out_path)
            continue
        bank = pickle.load(open(bank_path(args.env, args.rep, placement, k), "rb"))
        P, scaler = np.asarray(bank["prototypes"], dtype=np.float64), bank["scaler"]
        Xs = scaler.transform(X)
        W, pol, own, usage = _distill_fit(Xs, A, P)
        raw = scaler.inverse_transform(P)
        pstep = np.abs(raw[:, tcol][:, None] - grid[None, :]).argmin(1)
        _, d0 = nearest_rows(Xs[step == 0], P)
        _, dq = nearest_rows(Xs, P)
        rec = {"env": args.env, "rep": args.rep, "placement": placement, "k": k, "T": int(T),
               "exploratory": True, "spacing": nn_spacing(P),
               "prototypes_per_step": [int(v) for v in np.bincount(pstep, minlength=T)],
               "t0_state_dist_to_nearest_prototype_median": float(np.median(d0)),
               "quant_err_by_step": [float((dq[step == j] ** 2).mean()) for j in range(T)],
               "cells": _cells(own, usage, A, tail),
               "distilled": _by_step(pol, A, step, T),
               "raw_prototype_ranges": {"min": [float(v) for v in raw.min(0)], "max": [float(v) for v in raw.max(0)]},
               "state_ranges": {"q01": [float(v) for v in np.quantile(X, 0.01, axis=0)],
                                "q99": [float(v) for v in np.quantile(X, 0.99, axis=0)]}}
        arm = Arm(args.env, args.rep, "plain", placement, k)
        if weights_file(arm).exists():
            gym = load_arm(arm, world)
            layer = gym.agent.proto_layer
            acts = layer.prototype_actions.numpy().astype(np.float64)
            own_t, usage_t, pol_t = _layer_pass(layer, Xs, P, acts)
            rec["trained_fixed_open_loop"] = _by_step(pol_t, A, step, T)
            rec["trained_fixed_cells"] = _cells(own_t, usage_t, A, tail)
            rec["trained_actions_range"] = [float(acts.min()), float(acts.max())]
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / f"{placement}_k{k}.npz", prototypes_raw=raw, distilled_actions=W,
                            usage=usage, prototype_step=pstep)
        repro.write_json(out_path, rec)
        line = "%s k=%d: distilled R2 %.3f (after t0 %.3f), t0 share of error %.2f, t0-state distance %.2f" % (
            placement, k, rec["distilled"]["r2"], rec["distilled"]["r2_after_t0"],
            rec["distilled"]["by_step"][0]["err_share"] / max(1e-12, 1 - rec["distilled"]["r2"]),
            rec["t0_state_dist_to_nearest_prototype_median"])
        if "trained_fixed_open_loop" in rec:
            line += "; trained fixed open-loop R2 %.3f (after t0 %.3f)" % (
                rec["trained_fixed_open_loop"]["r2"], rec["trained_fixed_open_loop"]["r2_after_t0"])
        print(line)
        print("   prototypes per step:", rec["prototypes_per_step"])
        print("   error share by step:", " ".join("%.3f" % r["err_share"] for r in rec["distilled"]["by_step"]))


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

def t_bounds(x, conf=0.90):
    """Two-sided t-interval at `conf` (so each bound is a one-sided (1+conf)/2 bound)."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan"), float("nan")
    h = stats.t.ppf(0.5 + conf / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def lower90(x):
    """One-sided 90% lower bound of the mean."""
    from scipy import stats
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(x.mean() - stats.t.ppf(0.90, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)))


def upper90(x):
    """One-sided 90% upper bound of the mean."""
    x = np.asarray(x, dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(2 * x.mean() - lower90(x))


def load_rows(set_name="test"):
    rows = []
    for p in sorted(ROOT.glob("*/*/arms/*/eval.json")):
        ev = json.load(open(p))
        a = ev["arm"]
        if set_name not in ev["sets"]:
            continue
        s = ev["sets"][set_name]
        meta_p = Path(ev["weights"]).parent / "metadata.json"
        meta = json.load(open(meta_p)) if meta_p.exists() else {}
        row = dict(a, arm_id=ev["arm_id"], dh=s["dh"]["mean_utility"], ph=s["ph"]["mean_utility"],
                   gap=s["ph_minus_dh"]["mean_utility_diff"], gap_se=s["ph_minus_dh"]["mean_utility_diff_se"],
                   rel_gap=s["rel_gap"], cvar_gap=s["ph_minus_dh"]["cvar50_diff"],
                   best_epoch=meta.get("best_epoch"), best_loss=meta.get("best_training_loss"),
                   minutes=meta.get("train_seconds", float("nan")) / 60)
        if "snapped" in ev and set_name in ev["snapped"]:
            row["snapped_gap"] = ev["snapped"][set_name]["ph_minus_dh"]["mean_utility_diff"]
            row["disp_over_spacing"] = ev["movement"]["disp_median_over_spacing"]
            row["dist_real_over_spacing"] = ev["movement"]["dist_to_real_median_over_spacing"]
        rows.append(row)
    return rows


def cmd_summarize(args):
    rows = load_rows(args.set)
    out_dir = ROOT / "summary"
    out_dir.mkdir(parents=True, exist_ok=True)
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(out_dir / f"rows_{args.set}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    # per condition
    cond = {}
    for r in rows:
        key = (r["env"], r["layer"], r["placement"], r["k"], r["moving"], r["step"], r["null"], r.get("fresh", False))
        cond.setdefault(key, []).append(r)
    print("condition (env layer placement K moving step null fresh): n, mean rel gap [90% CI], per replicate, #within 0.4%/1%")
    table = []
    for key in sorted(cond):
        rs = sorted(cond[key], key=lambda r: list(repro.REPLICATES).index(r["rep"]))
        rel = np.array([r["rel_gap"] for r in rs])
        lo, hi = t_bounds(rel)
        rec = {"env": key[0], "layer": key[1], "placement": key[2], "k": key[3], "moving": key[4],
               "step": key[5], "null": key[6], "fresh": key[7], "n": len(rs), "reps": [r["rep"] for r in rs],
               "mean_rel_gap": float(rel.mean()), "ci90": [lo, hi], "median_rel_gap": float(np.median(rel)),
               "rel_by_rep": {r["rep"]: r["rel_gap"] for r in rs},
               "within_0.4pct": int((rel >= -M_REL).sum()), "within_1pct": int((rel >= -0.01).sum())}
        table.append(rec)
        print("%s %-5s %-6s K=%-4d %s %s %s%s: n=%d  %+.2f%% [%+.2f, %+.2f]  %s  %d/%d" % (
            key[0], key[1], key[2], key[3], "mov" if key[4] else "fix", ("s=%g" % key[5]) if key[4] else "   ",
            "null" if key[6] else "    ", " fresh" if key[7] else "", len(rs), 100 * rel.mean(), 100 * lo, 100 * hi,
            " ".join("%s:%+.2f%%" % (r["rep"], 100 * r["rel_gap"]) for r in rs),
            rec["within_0.4pct"], rec["within_1pct"]))
    # paired benefit of moving over the matching fixed arm
    print("\nbenefit B = U_moving - U_fixed (paired by replicate), in units of m and of the fixed gap")
    benefits = []
    for key, rs in cond.items():
        env, layer, plc, k, mov, step, null, _ = key
        if not mov:
            continue
        # comparator: the identically initialised V15 fixed fit (a 'fresh' refit where a Stage 0 fit exists)
        fixed = {r["rep"]: r for r in cond.get((env, layer, plc, k, False, 1.0, False, False), [])}
        fixed.update({r["rep"]: r for r in cond.get((env, layer, plc, k, False, 1.0, False, True), [])})
        pairs = [(r, fixed[r["rep"]]) for r in rs if r["rep"] in fixed]
        if not pairs:
            continue
        B = np.array([m["ph"] - f["ph"] for m, f in pairs])
        G = np.array([-f["gap"] for _, f in pairs])            # fixed gap U_DH - U_fixed
        Bs = np.array([m.get("snapped_gap", np.nan) - f["gap"] for m, f in pairs])
        m_abs = M_REL * abs(np.mean([f["dh"] for _, f in pairs]))
        rec = {"env": env, "layer": layer, "placement": plc, "k": k, "step": step, "n": len(pairs),
               "B_mean": float(B.mean()), "B_lower90": lower90(B), "B_over_m": float(B.mean() / m_abs),
               "B_over_fixed_gap": float(B.mean() / G.mean()) if G.mean() > 0 else float("nan"),
               "n_positive": int((B > 0).sum()), "B_snapped_mean": float(np.nanmean(Bs)),
               "snapped_retention": float(np.nanmean(Bs) / B.mean()) if B.mean() != 0 else float("nan"),
               "B_by_rep": {m["rep"]: float(b) for (m, _), b in zip(pairs, B)}}
        benefits.append(rec)
        print("%s %-5s %-6s K=%-4d s=%g: n=%d  B=%+.5f (lower90 %+.5f) = %.1f m = %.0f%% of fixed gap; %d/%d positive; snapped keeps %.0f%%" % (
            env, layer, plc, k, step, len(pairs), B.mean(), rec["B_lower90"], rec["B_over_m"],
            100 * rec["B_over_fixed_gap"], rec["n_positive"], len(pairs), 100 * rec["snapped_retention"]))
    # Gate 1: K* per world from the plain (or --primary) fixed k-means frontier
    gate = {}
    for env in ("bs", "sv"):
        front = sorted((r for r in table if r["env"] == env and r["layer"] == args.primary and r["placement"] == "kmeans"
                        and not r["moving"] and not r["null"] and not r["fresh"]), key=lambda r: r["k"])
        if not front:
            continue
        ok = [r for r in front if 0.01 <= -r["mean_rel_gap"] <= 0.10]
        pick = ok[0] if ok else min(front, key=lambda r: abs(-r["mean_rel_gap"] - 0.03))
        gate[env] = {"K_star": pick["k"], "rule": "1%-10%" if ok else "closest to 3%",
                     "frontier": {r["k"]: r["mean_rel_gap"] for r in front},
                     "no_room": all(-r["mean_rel_gap"] < M_REL for r in front)}
    if gate:
        print("\nGate 1 (%s layer):" % args.primary, json.dumps(gate, indent=1))
    repro.write_json(out_dir / f"summary_{args.set}.json", {"conditions": table, "benefits": benefits, "gate1": gate})
    # diagnostics
    diag = [json.load(open(p)) for p in sorted(ROOT.glob("*/*/diagnostics/*.json"))]
    if diag:
        with open(out_dir / "diagnostics.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for d_ in diag for k in d_}))
            w.writeheader()
            w.writerows(diag)


# ---------------------------------------------------------------------------
# Stage 2 decisions (written before any moving-arm result existed)
# ---------------------------------------------------------------------------
#
# Comparators.  The benefit B = U_moving - U_fixed uses the identically
# initialised fixed twin: the V15-seeded 'fresh' refit where a Stage 0 fit
# exists, otherwise the V15 fit.  The efficiency (moving K* vs fixed 2K*) and
# transparency (moving plain K* vs fixed MLP K*) comparisons use the standard
# fixed fit of that configuration (the Stage 0 fit where one exists, so all five
# replicates come from one source).  The seed-null difference is the null arm
# (second TensorFlow seed) minus the twin used for B.  U is the paper's metric,
# the mean per-path CVaR50 utility at the trained intercept.

def _index(rows):
    return {(r["env"], r["rep"], r["layer"], r["placement"], r["k"], r["moving"], r["step"], r["null"],
             r.get("fresh", False)): r for r in rows}


def _twin(ix, env, rep, layer, k, placement="kmeans"):
    return ix.get((env, rep, layer, placement, k, False, 1.0, False, True)) or \
        ix.get((env, rep, layer, placement, k, False, 1.0, False, False))


def _standard(ix, env, rep, layer, k, placement="kmeans"):
    return ix.get((env, rep, layer, placement, k, False, 1.0, False, False)) or \
        ix.get((env, rep, layer, placement, k, False, 1.0, False, True))


def _paired(ix, env, k, layer, step, other, reps, placement="kmeans"):
    """Per-replicate U_moving - U_other for the replicates where both exist."""
    out = {}
    for rep in reps:
        m = ix.get((env, rep, layer, placement, k, True, step, False, False))
        o = other(rep)
        if m is not None and o is not None:
            out[rep] = (m, o)
    return out


def _stats(d, m_abs):
    x = np.array(list(d.values()), dtype=float)
    if len(x) == 0:
        return {"n": 0}
    return {"n": int(len(x)), "mean": float(x.mean()), "sd": float(x.std(ddof=1)) if len(x) > 1 else float("nan"),
            "lower90": lower90(x), "upper90": upper90(x), "over_m": float(x.mean() / m_abs),
            "n_positive": int((x > 0).sum()), "by_rep": {k: float(v) for k, v in d.items()}}


def cmd_pilot(args):
    """Stage 2a rule (STAGE_LOG 11:15): s in {1, 0.1} by the larger mean development-set B
    over the two pilot replicates; if the two means differ by less than m, s = 0.1."""
    if args.set != "dev":
        raise SystemExit("the pilot rule uses the development set (--set dev)")
    kstar = {e: int(k) for e, k in (item.split(":") for item in args.kstar.split(","))}
    K = kstar["bs"]
    ix = _index(load_rows("dev"))
    reps = ["paper", "r1"]
    res = {}
    for st in (1.0, 0.1):
        pairs = _paired(ix, "bs", K, "plain", st, lambda rep: _twin(ix, "bs", rep, "plain", K), reps)
        if len(pairs) < len(reps):
            raise SystemExit("pilot incomplete for s=%g: have %s" % (st, sorted(pairs)))
        m_abs = M_REL * abs(np.mean([o["dh"] for _, o in pairs.values()]))
        B = {rep: mv["ph"] - o["ph"] for rep, (mv, o) in pairs.items()}
        snapB = {rep: mv.get("snapped_gap", np.nan) - o["gap"] for rep, (mv, o) in pairs.items()}
        res[st] = {"B": _stats(B, m_abs), "B_snapped": _stats(snapB, m_abs), "m": m_abs,
                   "fixed_gap_mean": float(np.mean([-o["gap"] for _, o in pairs.values()])),
                   "disp_over_spacing": {rep: mv.get("disp_over_spacing") for rep, (mv, _) in pairs.items()},
                   "dist_real_over_spacing": {rep: mv.get("dist_real_over_spacing") for rep, (mv, _) in pairs.items()}}
    b1, b01, m_abs = res[1.0]["B"]["mean"], res[0.1]["B"]["mean"], res[1.0]["m"]
    choice = 0.1 if abs(b1 - b01) < m_abs else (1.0 if b1 > b01 else 0.1)
    out = {"K_star_bs": K, "results": {f"s={k:g}": v for k, v in res.items()}, "chosen_step": choice,
           "rule": "larger mean dev B; s=0.1 if the means differ by less than m"}
    repro.write_json(ROOT / "summary" / "pilot_2a.json", out)
    print(json.dumps(out, indent=1, default=float))


def cmd_gate2(args):
    """Stage 2b criteria per world and layer (plan section 3), on --set (dev for decisions)."""
    kstar = {e: int(k) for e, k in (item.split(":") for item in args.kstar.split(","))}
    s = float(args.step)
    rows = load_rows(args.set)
    ix = _index(rows)
    # Stage 4 (--set confirm): the same criteria on the confirmation replicates (6 of 8 positive)
    reps = list(CONFIRM_REPLICATES) if args.set.startswith("confirm") else list(repro.REPLICATES)
    need_pos = {5: 4, 8: 6}
    out = {"set": args.set, "step": s, "kstar": kstar, "worlds": {}}
    for env, K in kstar.items():
        w = {}
        twin = {L: (lambda rep, L=L: _twin(ix, env, rep, L, K)) for L in ("plain", "mlp")}
        dh = [r["dh"] for r in rows if r["env"] == env]
        if not dh:
            continue
        m_abs = M_REL * abs(float(np.mean(dh)))
        for L in ("plain", "mlp"):
            pairs = _paired(ix, env, K, L, s, twin[L], reps)
            if not pairs:
                continue
            B = {rep: mv["ph"] - o["ph"] for rep, (mv, o) in pairs.items()}
            Bs = {rep: mv.get("snapped_gap", np.nan) - o["gap"] for rep, (mv, o) in pairs.items()}
            G = float(np.mean([-o["gap"] for _, o in pairs.values()]))
            st, sts = _stats(B, m_abs), _stats(Bs, m_abs)
            n = st["n"]
            primary = (st["mean"] >= max(m_abs, 0.25 * G) and st["lower90"] > 0
                       and st["n_positive"] >= need_pos.get(n, int(np.ceil(0.8 * n))))
            rec = {"m": m_abs, "fixed_gap_mean": G, "B": st, "B_snapped": sts,
                   "snapped_retention": float(sts["mean"] / st["mean"]) if st["mean"] else float("nan"),
                   "primary_met": bool(primary), "stop_bound": bool(st["upper90"] < m_abs)}
            if L == "plain":
                eff = _paired(ix, env, K, "plain", s, lambda rep: _standard(ix, env, rep, "plain", 2 * K), reps)
                E = {rep: mv["ph"] - o["ph"] for rep, (mv, o) in eff.items()}
                tra = _paired(ix, env, K, "plain", s, lambda rep: _standard(ix, env, rep, "mlp", K), reps)
                T = {rep: mv["ph"] - o["ph"] for rep, (mv, o) in tra.items()}
                rec["efficiency_vs_fixed_2K"] = dict(_stats(E, m_abs), non_inferior=bool(E and lower90(list(E.values())) > -m_abs))
                rec["transparency_vs_fixed_mlp"] = dict(_stats(T, m_abs), non_inferior=bool(T and lower90(list(T.values())) > -m_abs))
                nul = {}
                for rep in reps:
                    a, b = ix.get((env, rep, "plain", "kmeans", K, False, 1.0, True, False)), twin["plain"](rep)
                    if a is not None and b is not None:
                        nul[rep] = a["ph"] - b["ph"]
                rec["seed_null"] = _stats(nul, m_abs)
                # extra comparators (STAGE_LOG 2026-11-14 17:43, --compare placement:K,...): moving plain K
                # minus the standard fixed plain arm of that placement and size, paired by replicate, raw
                # and snapped; non-inferior if the one-sided 90% lower bound > -m, superior if > 0
                for spec in (args.compare.split(",") if getattr(args, "compare", None) else []):
                    plc2, k2 = spec.split(":")
                    cmp_ = _paired(ix, env, K, "plain", s,
                                   lambda rep, p_=plc2, k_=int(k2): _standard(ix, env, rep, "plain", k_, p_), reps)
                    for readout in ("raw", "snapped"):
                        D = {rep: (mv["ph"] - o["ph"]) if readout == "raw" else (mv.get("snapped_gap", np.nan) - o["gap"])
                             for rep, (mv, o) in cmp_.items()}
                        st_ = _stats({r_: v for r_, v in D.items() if np.isfinite(v)}, m_abs)
                        if st_["n"]:
                            st_.update(non_inferior=bool(st_["lower90"] > -m_abs), superior=bool(st_["lower90"] > 0))
                        rec[f"vs_fixed_{plc2}_k{int(k2)}_{readout}"] = st_
            w[L] = rec
        if w:
            w["gate2_pass"] = bool(any(v["primary_met"] and v["snapped_retention"] >= 0.5
                                       for k_, v in w.items() if isinstance(v, dict)))
            w["stop_movement_claims"] = bool(all(v["stop_bound"] for k_, v in w.items() if isinstance(v, dict)))
        out["worlds"][env] = w
    # reliability: replicates within the paper's standard / 1%, and training-loss failure flags
    rel = {}
    for r in rows:
        key = "%s %s %s K=%d %s%s%s" % (r["env"], r["layer"], r["placement"], r["k"],
                                       ("mov s=%g" % r["step"]) if r["moving"] else "fix",
                                       " null" if r["null"] else "", " fresh" if r.get("fresh") else "")
        rel.setdefault(key, []).append(r)
    out["reliability"] = {}
    for key, rs in sorted(rel.items()):
        m_abs = M_REL * abs(float(np.mean([r["dh"] for r in rs])))
        losses = np.array([r["best_loss"] for r in rs if r.get("best_loss") is not None], dtype=float)
        med = float(np.median(losses)) if len(losses) else float("nan")
        out["reliability"][key] = {
            "n": len(rs), "within_0.4pct": int(sum(r["rel_gap"] >= -M_REL for r in rs)),
            "within_1pct": int(sum(r["rel_gap"] >= -0.01 for r in rs)),
            "flagged_training_failures": sorted(r["rep"] for r in rs if r.get("best_loss") is not None
                                                and r["best_loss"] > med + 5 * m_abs)}
    repro.write_json(ROOT / "summary" / f"gate2_{args.set}{getattr(args, 'tag', '') or ''}.json", out)
    print(json.dumps(out["worlds"], indent=1, default=float))


def cmd_snapfit(args):
    """Snap-and-refit readouts (STAGE_LOG 2026-11-15), per world and K, over the replicates where the
    fixed snap arm, the moving plain k-means arm at --step and its fixed twin all exist:
      R = U_snap-refit - U_twin; B = U_moving - U_twin; B_snapped (actions unchanged, as in gate2);
      refit retention = mean R / mean B;
      primary_met: the Gate 2 primary rule applied to R (mean R >= max(m, 0.25G), one-sided 90% lower
      bound > 0, positive in 3 of 3, 4 of 5 or 6 of 8);
      snap-refit minus the standard fixed plain arm of random K and of every k-means K' > K, and minus
      the raw moving arm: non-inferior if the lower bound > -m, superior if > 0.
    The warm-start refit (--placement snapw, STAGE_LOG 2026-11-16) gets the same record under
    '<env> K=<K> warm', plus snapw minus the cold snap refit of the same replicate (vs_snap_cold)."""
    s = float(args.step)
    rows = load_rows(args.set)
    ix = _index(rows)
    reps = list(CONFIRM_REPLICATES) if args.set.startswith("confirm") else list(repro.REPLICATES)
    need_pos = {5: 4, 8: 6}
    out = {"set": args.set, "step": s, "conditions": {}}
    conds = sorted({(r["placement"], r["env"], r["k"]) for r in rows if r["placement"] in ("snap", "snapw")
                    and r["layer"] == "plain" and not r["moving"] and not r["null"]})
    for plc, env, K in conds:
        tag = "" if plc == "snap" else " warm"
        m_abs = M_REL * abs(float(np.mean([r["dh"] for r in rows if r["env"] == env])))
        trip = {}
        for rep in reps:
            sf, tw = _standard(ix, env, rep, "plain", K, plc), _twin(ix, env, rep, "plain", K)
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
                                                      st["n_positive"], n, sb["over_m"], rec["refit_retention"],
                                                      rec["snapped_retention"], rec["primary_met"]))
    repro.write_json(ROOT / "summary" / f"snapfit_{args.set}.json", out)


# ---------------------------------------------------------------------------
# Stage 3 'when' tests (written 2026-11-14, before any moving-arm result existed)
# ---------------------------------------------------------------------------
#
# Unit = (world, layer, placement, K, replicate) with a moving arm at step s and
# its identically initialised fixed twin.  B_rel = (U_moving - U_twin) / |U_DH|;
# the predictors are the pre-training diagnostics of that replicate's bank.
#   W1  B decreases with K: Spearman rho(K, mean B) per world x layer (k-means),
#       and over the replicate units.
#   W2  B larger under plain than MLP: paired (world, K, replicate) differences
#       B_plain - B_mlp, one-sided 90% lower bound, per world and pooled.
#   W3  over the k-means world x K x layer conditions, rho(mean B, distillation
#       gap) > rho(mean B, -log K); bootstrap over replicates within conditions
#       (2000 draws, seed 0) for the difference.  Exploratory: rho with spacing
#       and with quantization error, and the version including random placement.
#   W4  per world, paired B(k-means K) - B(random K) at the K where random was
#       run (BS 30, SV 100), one-sided 90% lower bound > 0.
# Efficiency table (help): every moving condition against the standard fixed
# arm of each K' >= K of the same world and layer (k-means), paired by replicate;
# non-inferior if the one-sided 90% lower bound of U_moving - U_fixed(K') > -m.

def _spearman(x, y):
    from scipy.stats import spearmanr
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return float("nan")
    return float(spearmanr(x[ok], y[ok])[0])


def cmd_when(args):
    s = float(args.step)
    rows = load_rows(args.set)
    ix = _index(rows)
    diag = {}
    for p in ROOT.glob("*/*/diagnostics/*.json"):
        dg = json.load(open(p))
        diag[(dg["env"], dg["rep"], dg["placement"], int(dg["k"]))] = dg
    units = []
    for r in rows:
        if not r["moving"] or r["null"] or abs(r["step"] - s) > 1e-9:
            continue
        tw = _twin(ix, r["env"], r["rep"], r["layer"], r["k"], r["placement"])
        if tw is None:
            continue
        dg = diag.get((r["env"], r["rep"], r["placement"], int(r["k"])), {})
        u_dh = abs(r["dh"])
        units.append({"env": r["env"], "layer": r["layer"], "placement": r["placement"], "k": int(r["k"]),
                      "rep": r["rep"], "B_rel": (r["ph"] - tw["ph"]) / u_dh, "G_rel": -tw["gap"] / u_dh,
                      "B_snapped_rel": (r.get("snapped_gap", np.nan) - tw["gap"]) / u_dh,
                      "moving_gap_rel": r["gap"] / u_dh,
                      "distill_gap": -dg.get("distill_gap_rel_dev", np.nan), "distill_r2": dg.get("distill_r2", np.nan),
                      "spacing": dg.get("spacing", np.nan), "quant_err": dg.get("quant_err_mean", np.nan),
                      "disp_over_spacing": r.get("disp_over_spacing")})
    out = {"set": args.set, "step": s, "n_units": len(units), "units": units}
    cond = {}
    for u in units:
        cond.setdefault((u["env"], u["layer"], u["placement"], u["k"]), []).append(u)
    ctab = []
    for key in sorted(cond):
        us = cond[key]
        b = np.array([u["B_rel"] for u in us])
        ctab.append({"env": key[0], "layer": key[1], "placement": key[2], "k": key[3], "n": len(us),
                     "reps": [u["rep"] for u in us], "B_rel_mean": float(b.mean()), "B_rel_lower90": lower90(b),
                     "B_rel_upper90": upper90(b), "n_positive": int((b > 0).sum()),
                     "G_rel_mean": float(np.mean([u["G_rel"] for u in us])),
                     "moving_gap_rel_mean": float(np.mean([u["moving_gap_rel"] for u in us])),
                     "B_snapped_rel_mean": float(np.nanmean([u["B_snapped_rel"] for u in us])),
                     **{f: float(np.nanmean([u[f] for u in us])) for f in ("distill_gap", "distill_r2", "spacing", "quant_err")}})
    out["conditions"] = ctab
    # W1
    w1 = {}
    for env in ("bs", "sv"):
        for L in ("plain", "mlp"):
            cs = [c for c in ctab if c["env"] == env and c["layer"] == L and c["placement"] == "kmeans"]
            us = [u for u in units if u["env"] == env and u["layer"] == L and u["placement"] == "kmeans"]
            if len(cs) >= 2:
                w1[f"{env}/{L}"] = {"K": [c["k"] for c in cs], "B_rel_mean": [c["B_rel_mean"] for c in cs],
                                    "rho_K_B_conditions": _spearman([c["k"] for c in cs], [c["B_rel_mean"] for c in cs]),
                                    "rho_K_B_units": _spearman([u["k"] for u in us], [u["B_rel"] for u in us]),
                                    "n_units": len(us)}
    out["W1"] = w1
    # W2
    w2, pooled = {}, []
    for env in ("bs", "sv"):
        d = {}
        for u in units:
            if u["env"] == env and u["layer"] == "plain" and u["placement"] == "kmeans":
                v = next((w for w in units if w["env"] == env and w["layer"] == "mlp" and w["placement"] == "kmeans"
                          and w["k"] == u["k"] and w["rep"] == u["rep"]), None)
                if v is not None:
                    d[f"K{u['k']}/{u['rep']}"] = u["B_rel"] - v["B_rel"]
        if d:
            x = np.array(list(d.values()))
            w2[env] = {"n": len(x), "mean": float(x.mean()), "lower90": lower90(x), "n_positive": int((x > 0).sum()),
                       "by_unit": d}
            pooled += list(x)
    if pooled:
        x = np.array(pooled)
        w2["pooled"] = {"n": len(x), "mean": float(x.mean()), "lower90": lower90(x), "n_positive": int((x > 0).sum())}
    out["W2"] = w2
    # W3 (+ bootstrap over replicates within conditions)
    def w3_for(placements):
        cs = [c for c in ctab if c["placement"] in placements]
        if len(cs) < 3:
            return {"n_conditions": len(cs)}
        keys = [(c["env"], c["layer"], c["placement"], c["k"]) for c in cs]
        def rhos(units_by_cond):
            mb = [np.mean([u["B_rel"] for u in units_by_cond[k]]) for k in keys]
            dg = [np.nanmean([u["distill_gap"] for u in units_by_cond[k]]) for k in keys]
            lk = [-np.log(k[3]) for k in keys]
            sp = [np.nanmean([u["spacing"] for u in units_by_cond[k]]) for k in keys]
            qe = [np.nanmean([u["quant_err"] for u in units_by_cond[k]]) for k in keys]
            return _spearman(mb, dg), _spearman(mb, lk), _spearman(mb, sp), _spearman(mb, qe)
        r_d, r_k, r_s, r_q = rhos(cond)
        rng = np.random.default_rng(0)
        diffs = []
        for _ in range(2000):
            boot = {k: [cond[k][i] for i in rng.integers(0, len(cond[k]), len(cond[k]))] for k in keys}
            a, b_, _, _ = rhos(boot)
            diffs.append(a - b_)
        diffs = np.array(diffs)
        diffs = diffs[np.isfinite(diffs)]
        return {"n_conditions": len(cs), "rho_B_distill_gap": r_d, "rho_B_minus_logK": r_k,
                "difference": r_d - r_k,
                "bootstrap_difference_90": [float(np.quantile(diffs, 0.05)), float(np.quantile(diffs, 0.95))] if len(diffs) else None,
                "exploratory_rho_B_spacing": r_s, "exploratory_rho_B_quant_err": r_q}
    out["W3"] = {"kmeans (pre-registered)": w3_for({"kmeans"}), "with random (exploratory)": w3_for({"kmeans", "random"})}
    # W4
    w4 = {}
    for env, K in (("bs", 30), ("sv", 100)):
        d = {}
        for u in units:
            if u["env"] == env and u["layer"] == "plain" and u["placement"] == "kmeans" and u["k"] == K:
                v = next((w for w in units if w["env"] == env and w["layer"] == "plain" and w["placement"] == "random"
                          and w["k"] == K and w["rep"] == u["rep"]), None)
                if v is not None:
                    d[u["rep"]] = u["B_rel"] - v["B_rel"]
        if d:
            x = np.array(list(d.values()))
            w4[f"{env} K={K}"] = {"n": len(x), "mean": float(x.mean()), "lower90": lower90(x),
                                  "supported": bool(len(x) >= 2 and lower90(x) > 0), "by_rep": d}
    out["W4"] = w4
    # efficiency table: moving K vs fixed K' >= K (standard fixed fits), and the snapped readout
    eff = []
    for c in ctab:
        env, L, plc, K = c["env"], c["layer"], c["placement"], c["k"]
        m_abs = M_REL * abs(float(np.mean([r["dh"] for r in rows if r["env"] == env])))
        targets = [("kmeans", K2) for K2 in sorted({r["k"] for r in rows if r["env"] == env and r["layer"] == L
                                                    and r["placement"] == "kmeans" and not r["moving"]
                                                    and not r["null"] and r["k"] >= K})]
        targets += [("random", K)] if plc == "kmeans" else []    # movement vs the better static placement
        for plc2, K2 in targets:
            for readout in ("raw", "snapped"):
                d = {}
                for rep in c["reps"]:
                    mv = ix.get((env, rep, L, plc, K, True, s, False, False))
                    fx = _standard(ix, env, rep, L, K2, plc2)
                    if mv is None or fx is None:
                        continue
                    if readout == "raw":
                        d[rep] = mv["ph"] - fx["ph"]
                    elif "snapped_gap" in mv:
                        d[rep] = mv["snapped_gap"] - fx["gap"]
                if len(d) >= 2:
                    x = np.array(list(d.values()))
                    eff.append({"moving": f"{env} {L} {plc} K={K}", "fixed": f"{plc2} K={K2}", "readout": readout, "n": len(x),
                                "mean_over_m": float(x.mean() / m_abs), "lower90_over_m": float(lower90(x) / m_abs),
                                "non_inferior": bool(lower90(x) > -m_abs)})
    out["efficiency"] = eff
    # mechanism readouts (diagnose-arm), per condition: moving arm and its fixed twin
    mech = {}
    for p in ROOT.glob("*/*/arms/*/mechanism.json"):
        mr = json.load(open(p))
        a = mr["arm"]
        key = "%s %s %s K=%d %s" % (a["env"], a["layer"], a["placement"], a["k"],
                                    ("mov s=%g" % a["step"]) if a["moving"] else "fix")
        mech.setdefault(key, []).append(mr)
    def avg(recs, path):
        vals = []
        for r_ in recs:
            v = r_
            for part in path:
                v = v.get(part) if isinstance(v, dict) else None
            if isinstance(v, (int, float)):
                vals.append(float(v))
        return float(np.mean(vals)) if vals else None
    out["mechanism"] = {key: {"n": len(rs), **{"/".join(pth): avg(rs, pth) for pth in [
        ("trained", "policy_quant_err"), ("trained", "effective_prototypes"), ("trained", "n_dead"),
        ("trained", "tail_share_weighted"), ("trained", "open_loop_r2_vs_dh"),
        ("trained", "field", "sens_market_percentile_median"), ("trained", "field", "radius_percentile_median"),
        ("initial", "policy_quant_err"), ("initial", "field", "sens_market_percentile_median"),
        ("initial", "field", "radius_percentile_median"),
        ("movement", "disp_median_over_spacing"), ("movement", "frac_over_half_spacing"),
        ("movement", "merged_pairs_0.1_spacing"), ("movement", "frac_sens_market_increased"),
        ("movement", "frac_radius_decreased"), ("movement", "spearman_disp_vs_initial_sens_market"),
        ("initial", "spacing"), ("trained", "spacing"), ("trained", "action_abs_max"),
        ("trained", "label_err_median_over_sd"), ("trained", "policy_at_prototype_err_median_over_sd"),
        ("trained", "label_vs_policy_median_over_sd"), ("trained", "frac_labels_outside_dh_range")]}}
        for key, rs in sorted(mech.items())}
    # M1/M2 (STAGE_LOG 2026-11-14 01:55), per moving arm with a mechanism readout and its fixed twin's:
    # M1 trained spacing < initial spacing; M2 max |action| of the moving arm > that of its fixed twin
    mpred = {}
    for p_ in ROOT.glob("*/*/arms/*/mechanism.json"):
        mr = json.load(open(p_))
        a = mr["arm"]
        if not a["moving"] or abs(a["step"] - s) > 1e-9:
            continue
        tw_id = f"{a['layer']}-{a['placement']}-k{a['k']}-fix"
        twp = [q for q in (p_.parent.parent / (tw_id + "-fresh") / "mechanism.json",
                           p_.parent.parent / tw_id / "mechanism.json") if q.exists()]
        tw = json.load(open(twp[0])) if twp else None
        key = "%s %s %s K=%d" % (a["env"], a["layer"], a["placement"], a["k"])
        mpred.setdefault(key, {})[a["rep"]] = {
            "M1_spacing_ratio": mr["trained"]["spacing"] / mr["initial"]["spacing"],
            "M2_action_abs_max_moving": mr["trained"].get("action_abs_max"),
            "M2_action_abs_max_twin": tw["trained"].get("action_abs_max") if tw else None,
            # descriptive (STAGE_LOG 2026-11-14 09:05): label self-consistency, moving vs fixed twin
            "label_vs_policy_moving": mr["trained"].get("label_vs_policy_median_over_sd"),
            "label_vs_policy_twin": tw["trained"].get("label_vs_policy_median_over_sd") if tw else None,
            # M3 (STAGE_LOG 2026-11-14 14:20): labels vs holdings, moving (trained positions) < fixed twin
            "M3_rho_moving": mr["trained"].get("label_position_spearman"),
            "M3_rho_twin": tw["trained"].get("label_position_spearman") if tw else None,
            "M3_rho_moving_at_initial_positions": mr.get("movement", {}).get("label_position_spearman_at_initial_positions")}
    m3_ok = lambda v: (v.get("M3_rho_moving") is not None and v.get("M3_rho_twin") is not None
                       and np.isfinite(v["M3_rho_moving"]) and np.isfinite(v["M3_rho_twin"]))
    for key, reps_ in mpred.items():
        m1 = [v["M1_spacing_ratio"] < 1 for v in reps_.values()]
        m2 = [v["M2_action_abs_max_moving"] > v["M2_action_abs_max_twin"] for v in reps_.values()
              if v["M2_action_abs_max_twin"] is not None and v["M2_action_abs_max_moving"] is not None]
        m3 = [v["M3_rho_moving"] < v["M3_rho_twin"] for v in reps_.values() if m3_ok(v)]
        reps_["summary"] = {"M1_holds": f"{sum(m1)}/{len(m1)}", "M2_holds": f"{sum(m2)}/{len(m2)}",
                            "M3_holds": f"{sum(m3)}/{len(m3)}"}
    # M3 registered tests: BS arms without a result at 14:20 (K=10 x3, K=30 r2, K=50 r2-r4), >= 6 of 7;
    # SV plain k-means K=50 and K=100, all replicates run, at most one failure
    m3_reg = {}
    for name, units_ in (("bs", [("K=10", r) for r in ("paper", "r1", "r2")] + [("K=30", "r2")]
                          + [("K=50", r) for r in ("r2", "r3", "r4")]),
                         ("sv", [(f"K={k}", r) for k in (50, 100) for r in repro.REPLICATES])):
        res = {}
        for kk, r in units_:
            v = mpred.get(f"{name} plain kmeans {kk}", {}).get(r)
            if v is not None and m3_ok(v):
                res[f"{kk}/{r}"] = bool(v["M3_rho_moving"] < v["M3_rho_twin"])
        held, failed = sum(res.values()), len(res) - sum(res.values())
        if name == "bs":                # 7 arms fixed in advance
            rule = "holds in at least 6 of the 7 registered arms"
            verdict = False if failed >= 2 else (True if len(res) == 7 else None)
        else:                           # the set is all SV K=50/100 moving arms run (5 at K*, 3 otherwise)
            rule = "fails in at most one of the SV K=50/100 moving arms (decided when Stage 3 SV is complete)"
            verdict = False if failed >= 2 else None
        m3_reg[name] = {"rule": rule, "n_available": len(res), "n_holds": held, "n_fails": failed,
                        "by_arm": res, "supported": verdict, "note": "None = not decided yet"}
    out["M3_registered"] = m3_reg
    out["mechanism_predictions"] = mpred
    repro.write_json(ROOT / "summary" / f"when_{args.set}_s{s:g}.json", out)
    print("conditions (B and gaps in % of |U_DH|):")
    for c in ctab:
        print("  %s %-5s %-6s K=%-4d n=%d  B %+.2f%% [lower90 %+.2f]  fixed gap %.2f%%  moving gap %+.2f%%  "
              "snapped B %+.2f%%  distill gap %.2f%%" % (
                  c["env"], c["layer"], c["placement"], c["k"], c["n"], 100 * c["B_rel_mean"], 100 * c["B_rel_lower90"],
                  100 * c["G_rel_mean"], 100 * c["moving_gap_rel_mean"], 100 * c["B_snapped_rel_mean"], 100 * c["distill_gap"]))
    print(json.dumps({k: out[k] for k in ("W1", "W2", "W3", "W4")}, indent=1, default=float))
    for e in eff:
        print("  efficiency: moving %s vs fixed %s (%s): %+.1f m, lower90 %+.1f m, non-inferior %s" % (
            e["moving"], e["fixed"], e["readout"], e["mean_over_m"], e["lower90_over_m"], e["non_inferior"]))


# ---------------------------------------------------------------------------
# Job lists for queue_runner.py
# ---------------------------------------------------------------------------

def _cmd(sub, **kw):
    """One v15.py command line.  True -> bare flag; None/False -> omitted."""
    flags = []
    for k, v in kw.items():
        if v is True:
            flags.append(f"--{k}")
        elif v is not None and v is not False:
            flags.append(f"--{k} {v}")
    root = [f"--root '{ROOT}'"] if ROOT != REPO / ".deephedging_real_runs" / "v15" else []
    return f'cd "{HERE}" && {PY} v15.py {sub} ' + " ".join(flags + root)


def arm_job(arm: Arm, stage: str, after: str) -> str:
    """queue_runner line: name, dependencies, command (train then evaluate)."""
    kw = dict(env=arm.env, rep=arm.rep, layer=arm.layer, placement=arm.placement, k=arm.k,
              moving=arm.moving, step=(f"{arm.step:g}" if arm.moving else None), null=arm.null, fresh=arm.fresh)
    return "\t".join([f"arm-{arm.env}-{arm.rep}-{arm.arm_id}", after,
                      _cmd("train", stage=stage, **kw) + " && " + _cmd("evaluate", **kw)])


def bank_job(env: str, rep: str, kmeans, random_ks, diag) -> str:
    cmds = []
    if kmeans:
        cmds.append(_cmd("extract", env=env, rep=rep, placement="kmeans", ks=",".join(map(str, kmeans))))
    if random_ks:
        cmds.append(_cmd("extract", env=env, rep=rep, placement="random", ks=",".join(map(str, random_ks))))
    cmds += [_cmd("diagnose", env=env, rep=rep, placement=p, k=k) for p, k in diag]
    return "\t".join([f"banks-{env}-{rep}", "-", " && ".join(cmds)])


STAGE1 = {"bs": {"kmeans": [10, 30, 50], "random": [30], "plain": [10, 30, 50, 100], "mlp": [10, 30, 50]},
          "sv": {"kmeans": [50, 100, 250], "random": [100], "plain": [50, 100, 250, 500], "mlp": [50, 100, 250]}}
STAGE1_REPS = ["paper", "r1", "r2"]


def cmd_jobs(args):
    lines = []
    if args.stage == "1":
        for env in args.envs.split(","):
            s = STAGE1[env]
            for rep in STAGE1_REPS:
                diag = [("kmeans", k) for k in s["plain"]] + [("random", k) for k in s["random"]]
                lines.append(bank_job(env, rep, s["kmeans"], s["random"], diag))
            arms = [Arm(env, rep, "plain", "kmeans", k) for k in s["plain"] for rep in STAGE1_REPS]
            arms += [Arm(env, rep, "plain", "random", k) for k in s["random"] for rep in STAGE1_REPS]
            arms += [Arm(env, rep, "mlp", "kmeans", k) for k in s["mlp"] for rep in STAGE1_REPS]
            arms += [Arm(env, rep, "mlp", "kmeans", repro.PAPER_K[env]) for rep in STAGE1_REPS]  # Stage 0 fits
            lines += [arm_job(a, "1", f"banks-{a.env}-{a.rep}") for a in arms]
    elif args.stage in ("2a", "2b", "3", "4"):
        kstar = {e: int(k) for e, k in (item.split(":") for item in args.kstar.split(","))}
        s = float(args.step)
        if args.stage == "2a":                      # mechanics pilot: BS, plain, K*, 2 replicates, s in {1, 0.1}
            lines = [arm_job(Arm("bs", rep, "plain", "kmeans", kstar["bs"], True, st), "2a", "-")
                     for st in (1.0, 0.1) for rep in ("paper", "r1")]
        elif args.stage == "2b":                    # main development comparison at K*, 5 replicates
            for env in [e for e in args.envs.split(",") if e in kstar]:
                K = kstar[env]
                for rep in repro.REPLICATES:
                    ks = sorted({K, 2 * K} - {repro.PAPER_K[env]})
                    lines.append(bank_job(env, rep, ks, [], [("kmeans", k) for k in (K, 2 * K)]).replace(
                        f"banks-{env}-{rep}\t", f"banks2-{env}-{rep}\t", 1))
                for rep in repro.REPLICATES:
                    dep = f"banks2-{env}-{rep}"
                    fresh = K == repro.PAPER_K[env]
                    arms = [Arm(env, rep, "plain", "kmeans", K, fresh=fresh),
                            Arm(env, rep, "plain", "kmeans", K, True, s),
                            Arm(env, rep, "plain", "kmeans", 2 * K),
                            Arm(env, rep, "mlp", "kmeans", K, fresh=fresh),
                            Arm(env, rep, "mlp", "kmeans", K, True, s),
                            Arm(env, rep, "plain", "kmeans", K, null=True)]
                    lines += [arm_job(a, "2b", dep) for a in arms]
        elif args.stage == "4":                     # confirmation (plan section 5): fresh replicates c1-c8
            # --block30 (STAGE_LOG 2026-11-14 17:43): "add" puts the BS K=30 block (fixed k-means K=30,
            # moving k-means K=30, fixed random K=30) next to the plan's arms; "only" runs BS with the
            # K=30 block and fixed k-means K=100 alone (Gate 2 failed at K* in both worlds)
            # --sv-k500 (STAGE_LOG 2026-11-14 20:38): adds fixed plain k-means K=500 (the paper's SV size)
            # to SV as the efficiency comparator of moving K*
            # --random-kstar (STAGE_LOG 2026-11-15, fixed random K* comparator): adds fixed plain random K*
            # (the better static placement, 2026-11-14 09:05) to every world run at K*
            block30 = getattr(args, "block30", None)
            sv500 = bool(getattr(args, "sv_k500", False))
            randk = bool(getattr(args, "random_kstar", False))
            snap = {}
            for item in (getattr(args, "snap", None) or "").split(","):
                if item:
                    snap.setdefault(item.split(":")[0], []).append(int(item.split(":")[1]))
            envs = ["bs"] if block30 == "only" else [e for e in args.envs.split(",") if e in kstar]
            for env in envs:
                K = kstar.get(env)
                add30 = env == "bs" and block30 in ("add", "only")
                add500 = env == "sv" and sv500
                addr = randk and block30 != "only"
                rks = sorted(({30} if add30 else set()) | ({K} if addr else set()))
                km = [30, 100] if block30 == "only" else sorted({K, 2 * K} | ({30} if add30 else set())
                                                                | ({500} if add500 else set()))
                for rep in CONFIRM_REPLICATES:
                    lines.append("\t".join([f"dh-{env}-{rep}", "-", _cmd("train-dh", env=env, rep=rep)]))
                    ext = [_cmd("extract", env=env, rep=rep, placement="kmeans", ks=",".join(map(str, km)))]
                    if rks:
                        ext.append(_cmd("extract", env=env, rep=rep, placement="random", ks=",".join(map(str, rks))))
                    lines.append("\t".join([f"banks4-{env}-{rep}", f"dh-{env}-{rep}", " && ".join(ext)]))
                    arms = [] if block30 == "only" else [
                        Arm(env, rep, "plain", "kmeans", K), Arm(env, rep, "plain", "kmeans", K, True, s),
                        Arm(env, rep, "plain", "kmeans", 2 * K), Arm(env, rep, "mlp", "kmeans", K)]
                    if addr:
                        arms.append(Arm(env, rep, "plain", "random", K))
                    if add30:
                        arms += [Arm(env, rep, "plain", "kmeans", 30), Arm(env, rep, "plain", "kmeans", 30, True, s),
                                 Arm(env, rep, "plain", "random", 30)]
                        if block30 == "only":
                            arms.append(Arm(env, rep, "plain", "kmeans", 100))
                    if add500 and 2 * K != 500:
                        arms.append(Arm(env, rep, "plain", "kmeans", 500))
                    lines += [arm_job(a, "4", f"banks4-{env}-{rep}") for a in arms]
                    # --snap (STAGE_LOG 2026-11-15, snap-and-refit arm): per listed block that runs here, the
                    # snapped bank of this replicate's moving plain k-means arm, then a fixed arm on it
                    for k_ in snap.get(env, []):
                        if (k_ == K and block30 != "only") or (k_ == 30 and add30):
                            mv_job = f"arm-{env}-{rep}-" + Arm(env, rep, "plain", "kmeans", k_, True, s).arm_id
                            sb_job = f"snapbank4-{env}-{rep}-k{k_}"
                            lines.append("\t".join([sb_job, mv_job, " && ".join([
                                _cmd("extract-snap", env=env, rep=rep, k=k_, step=f"{s:g}"),
                                _cmd("diagnose", env=env, rep=rep, placement="snap", k=k_)])]))
                            lines.append(arm_job(Arm(env, rep, "plain", "snap", k_), "4", sb_job))
        else:                                       # Stage 3: moving arms at the other Stage 1 sizes
            for env in [e for e in args.envs.split(",") if e in kstar]:
                for k in STAGE1[env]["plain"]:
                    if k == kstar[env]:
                        continue
                    for rep in STAGE1_REPS:
                        for layer in ("plain", "mlp"):
                            if k not in STAGE1[env][layer] and not (layer == "mlp" and k == repro.PAPER_K[env]):
                                continue
                            fresh = k == repro.PAPER_K[env] and STAGE0_ARMS.get((env, layer, "kmeans", k)) is not None
                            if fresh:
                                lines.append(arm_job(Arm(env, rep, layer, "kmeans", k, fresh=True), "3", "-"))
                            lines.append(arm_job(Arm(env, rep, layer, "kmeans", k, True, s), "3", "-"))
    print("\n".join(lines))


def main(argv=None):
    global ROOT
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["extract", "diagnose", "train", "evaluate", "summarize", "jobs",
                                        "pilot", "gate2", "diagnose-arm", "diagnose-detail", "when", "train-dh",
                                        "extract-snap", "snapfit"])
    p.add_argument("--env", choices=["bs", "sv"])
    p.add_argument("--rep", default="paper", choices=list(repro.REPLICATES) + list(CONFIRM_REPLICATES))
    p.add_argument("--layer", choices=["plain", "mlp"], default="plain")
    p.add_argument("--placement", choices=["kmeans", "random", "snap", "snapw"], default="kmeans")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--ks", default=None)
    p.add_argument("--moving", action="store_true")
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--null", action="store_true")
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--kstar", default=None, help="K* per world, e.g. bs:50,sv:100 (stages 2-3)")
    p.add_argument("--stage", default="?")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    p.add_argument("--samples", type=int, default=None, help="smoke tests only")
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--force", action="store_true")
    p.add_argument("--set", default="test")
    p.add_argument("--primary", default="plain")
    p.add_argument("--envs", default="bs,sv")
    p.add_argument("--root", default=None)
    p.add_argument("--banks", default=None, help="diagnose-detail: placement:K list, e.g. kmeans:30,random:30")
    p.add_argument("--compare", default=None, help="gate2: extra fixed plain comparators, e.g. kmeans:100,random:30")
    p.add_argument("--tag", default="", help="gate2: suffix of the output file name, e.g. _k30")
    p.add_argument("--block30", choices=["add", "only"], default=None, help="jobs --stage 4: BS K=30 block")
    p.add_argument("--sv-k500", action="store_true", help="jobs --stage 4: add fixed plain k-means K=500 to SV")
    p.add_argument("--random-kstar", action="store_true",
                   help="jobs --stage 4: add fixed plain random K* to every world run at K*")
    p.add_argument("--snap", default=None, help="jobs --stage 4: snap-and-refit blocks, e.g. bs:50,sv:50,bs:30")
    args = p.parse_args(argv)
    if args.root:
        ROOT = Path(args.root).resolve()
    if is_confirm(args.rep):
        if args.command not in ("train-dh", "extract", "diagnose", "train", "evaluate", "diagnose-arm",
                                "extract-snap"):
            raise SystemExit("--rep %s: Stage 4 replicates run single-replicate commands only" % args.rep)
        repro.REPLICATES[args.rep] = CONFIRM_REPLICATES[args.rep]     # this process only
    if not args.moving and args.command in ("train", "evaluate", "diagnose-arm"):
        args.step = 1.0           # a fixed arm has no step; gate2/when/jobs keep --step as given
    {"extract": cmd_extract, "diagnose": cmd_diagnose, "train": cmd_train, "evaluate": cmd_evaluate,
     "summarize": cmd_summarize, "jobs": cmd_jobs, "pilot": cmd_pilot, "gate2": cmd_gate2,
     "diagnose-arm": cmd_diagnose_arm, "diagnose-detail": cmd_diagnose_detail,
     "when": cmd_when, "train-dh": cmd_train_dh, "extract-snap": cmd_extract_snap,
     "snapfit": cmd_snapfit}[args.command](args)


if __name__ == "__main__":
    main()
