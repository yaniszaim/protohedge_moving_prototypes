"""Reproduce ProtoHedge (Faloughi, Guo & Luk, ICAIF 2025) with the authors' code.

Every step mirrors a cell of the authors' notebooks in
``protohedge-main/notebooks`` (``proto-trainer.ipynb`` for training and
testing, ``prototypes_extraction.ipynb`` for the prototype bank), using the
configuration printed in those notebooks.  The reference code is imported
unmodified through ``ph_original.install()``.

Commands (one process per step so TensorFlow seeding matches a fresh kernel):

    train-dh  --env bs|sv --rep paper|r1..   vanilla Deep Hedging agent
    extract   --env bs|sv --rep ...          k-means + medoid prototype bank
    train-ph  --env bs|sv --rep ...          ProtoHedge agent on that bank
    evaluate  --env bs|sv --rep ...          paper test set + large test set
    summarize                                tables across replicates

Outputs go to ``.deephedging_real_runs/protohedge_repro_tf/<profile>/``.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
RUN_ROOT = REPO / ".deephedging_real_runs" / "protohedge_repro_tf"
sys.path.insert(0, str(HERE))

# ---------------------------------------------------------------------------
# Protocol constants taken from the paper (Table 1) and the authors' notebooks
# ---------------------------------------------------------------------------

PAPER_K = {"bs": 100, "sv": 500}
# proto-trainer.ipynb: BS test_world = world.clone(seed=1, samples=5000)
#                      SV test_world = world.clone(samples=5000, seed=42)
PAPER_TEST = {"bs": (1, 5000), "sv": (42, 5000)}
# Independent large test sets (never used for training or selection).
LARGE_TEST = {"bs": (20261111, 100_000), "sv": (20261112, 100_000)}

# Replicates.  "paper" keeps every default of the reference code
# (world seed 2312414312, TensorFlow seed 423423423), i.e. the authors' run.
# r1..r4 change both the training-data seed and the TensorFlow seed, so the
# whole pipeline (vanilla agent -> prototypes -> ProtoHedge) is re-drawn.
REPLICATES = {
    "paper": dict(world_seed=None, tf_seed=None),
    "r1": dict(world_seed=1101, tf_seed=2101),
    "r2": dict(world_seed=1102, tf_seed=2102),
    "r3": dict(world_seed=1103, tf_seed=2103),
    "r4": dict(world_seed=1104, tf_seed=2104),
}

# Table 2 of the paper (expected utility, CVaR@50%, higher is better).
PAPER_TABLE2 = {
    "bs": {"dh_vs_unhedged": 0.04570, "ph_vs_unhedged": 0.04547,
           "ph_vs_dh": -0.00023, "ph_vs_dh_rel": -0.0040, "ph_vs_bs": -0.00677},
    "sv": {"dh_vs_unhedged": 0.03440, "ph_vs_unhedged": 0.03410,
           "ph_vs_dh": -0.00030, "ph_vs_dh_rel": -0.0033},
}

RESULT_KEYS = ("utility", "utility0", "gains", "payoff", "pnl", "cost")


def profile_root(profile: str) -> Path:
    return RUN_ROOT / profile


def rep_dir(profile: str, env: str, rep: str) -> Path:
    return profile_root(profile) / env / rep


# ---------------------------------------------------------------------------
# TensorFlow / reference-code setup
# ---------------------------------------------------------------------------

def setup(threads: int):
    import tensorflow as tf
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(int(threads))
        tf.config.threading.set_inter_op_parallelism_threads(max(1, min(2, int(threads))))
    import ph_original
    ph_original.install()
    return tf


def environment_record() -> dict:
    import ph_original
    import sklearn
    import tensorflow as tf
    import tensorflow_probability as tfp
    import cdxbasics
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "tensorflow": tf.__version__,
        "tensorflow_probability": tfp.__version__,
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "cdxbasics": getattr(cdxbasics, "__version__", "?"),
        "reference_code": ph_original.code_fingerprint()["combined"],
    }


# ---------------------------------------------------------------------------
# Configurations, copied from the notebook cells
# ---------------------------------------------------------------------------

def world_config(config, env: str, rep: str, samples: int | None):
    config.world.samples = int(samples or 10000)
    config.world.steps = 20
    config.world.black_scholes = env == "bs"
    seed = REPLICATES[rep]["world_seed"]
    if seed is not None:
        config.world.seed = int(seed)


def objective_config(config):
    config.gym.objective.utility = "cvar"
    config.gym.objective.lmbda = 1.


def tf_seed_config(config, rep: str):
    seed = REPLICATES[rep]["tf_seed"]
    if seed is not None:
        config.gym.tensorflow.seed = int(seed)


def dh_gym_config(config, rep: str):
    # proto-trainer.ipynb cells "Vanilla DH BS" and "Vanilla DH - No intial Delta"
    objective_config(config)
    config.gym.agent.network.depth = 3
    config.gym.agent.network.activation = "softplus"
    config.gym.agent.init_delta.active = False
    tf_seed_config(config, rep)


def ph_gym_config(config, rep: str, prototype_path: Path):
    # proto-trainer.ipynb cells "Prototype-Based Black Scholes" and
    # "Prototype-based Stochastic Volatility World"
    config.gym.agent.agent_type = "protopnet"
    config.gym.agent.features = ["price", "delta", "time_left"]
    config.gym.agent.prototype_path = str(prototype_path)
    objective_config(config)
    tf_seed_config(config, rep)


def trainer_config(config, env: str, kind: str, epochs: int, cache_dir: Path):
    config.trainer.train.optimizer.name = "adam"
    if env == "sv":
        # SV cells set these explicitly; the BS cells use Adam defaults
        # (learning rate 0.001, no clipping).
        config.trainer.train.optimizer.learning_rate = 0.001
        config.trainer.train.optimizer.clipvalue = 1.
        config.trainer.train.optimizer.global_clipnorm = 1.
        if kind == "dh":
            config.trainer.train.run_eagerly = None
    config.trainer.train.batch_size = None          # Keras default: 32
    config.trainer.train.epochs = int(epochs)
    config.trainer.caching.mode = "on"
    config.trainer.caching.directory = str(cache_dir)
    config.trainer.visual.epoch_refresh = 5
    config.trainer.visual.confidence_pcnt_lo = 0.25
    config.trainer.visual.confidence_pcnt_hi = 0.75
    config.trainer.output_level = "text"


def build_worlds(env: str, rep: str, samples: int | None):
    from cdxbasics.config import Config
    from deephedging.world import SimpleWorld_Spot_ATM
    config = Config()
    world_config(config, env, rep, samples)
    world = SimpleWorld_Spot_ATM(config.world)
    val_world = world.clone(samples=world.nSamples // 10)
    return world, val_world


def build_gym(kind: str, env: str, rep: str, prototype_path: Path | None = None):
    from cdxbasics.config import Config
    from deephedging.gym import VanillaDeepHedgingGym
    config = Config()
    if kind == "dh":
        dh_gym_config(config, rep)
    else:
        ph_gym_config(config, rep, prototype_path)
    return VanillaDeepHedgingGym(config.gym), config


def prototype_path(profile: str, env: str, rep: str, k: int) -> Path:
    return rep_dir(profile, env, rep) / "prototypes" / f"prototypes_{env}_{k}.pkl"


def load_trained(kind: str, profile: str, env: str, rep: str, world, k: int | None = None):
    d = rep_dir(profile, env, rep) / kind
    path = prototype_path(profile, env, rep, k) if kind == "ph" else None
    gym, _ = build_gym(kind, env, rep, path)
    gym(slice_tree(world.tf_data, 0, 64))          # build the model
    with open(d / "best_weights.pkl", "rb") as f:
        gym.set_weights(pickle.load(f))
    return gym


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def slice_tree(tree, start: int, stop: int):
    if isinstance(tree, dict):
        return {k: slice_tree(v, start, stop) for k, v in tree.items()}
    return tree[start:stop]


def run_gym(gym, world, chunk: int = 10000) -> dict:
    n = world.nSamples
    out = {k: [] for k in RESULT_KEYS}
    actions = []
    for start in range(0, n, chunk):
        r = gym(slice_tree(world.tf_data, start, min(n, start + chunk)))
        for k in RESULT_KEYS:
            out[k].append(np.asarray(r[k]))
        actions.append(np.asarray(r["actions"]))
    res = {k: np.concatenate(v) for k, v in out.items()}
    res["actions"] = np.concatenate(actions)
    return res


def cvar_lower(x, alpha: float = 0.5) -> float:
    x = np.sort(np.asarray(x, dtype=np.float64))
    m = int(np.floor(alpha * len(x)))
    return float(x[:m].mean())


def cvar_influence(x, alpha: float = 0.5):
    x = np.asarray(x, dtype=np.float64)
    q = np.quantile(x, alpha)
    return q + np.minimum(x - q, 0.0) / alpha - cvar_lower(x, alpha)


def write_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=float)
    os.replace(tmp, path)


def read_progress(cache_dir: Path):
    """Load the trainer's cache (it holds the full TrainingProgressData)."""
    files = sorted(cache_dir.glob("*.pck"))
    if not files:
        return None
    with open(files[-1], "rb") as f:
        cache = pickle.load(f)
    return cache.get("progress_data")


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_train(args, kind: str):
    tf = setup(args.threads)
    from deephedging.trainer import train
    from cdxbasics.config import Config

    d = rep_dir(args.profile, args.env, args.rep) / kind
    d.mkdir(parents=True, exist_ok=True)
    if (d / "best_weights.pkl").exists() and not args.force:
        print("already trained:", d)
        return
    k = args.k or PAPER_K[args.env]
    proto = prototype_path(args.profile, args.env, args.rep, k) if kind == "ph" else None
    if kind == "ph" and not proto.exists():
        raise SystemExit("missing prototype bank %s (run 'extract' first)" % proto)

    config = Config()
    world_config(config, args.env, args.rep, args.samples)
    if kind == "dh":
        dh_gym_config(config, args.rep)
    else:
        ph_gym_config(config, args.rep, proto)
    trainer_config(config, args.env, kind, args.epochs, d / "cache")

    from deephedging.world import SimpleWorld_Spot_ATM
    from deephedging.gym import VanillaDeepHedgingGym
    world = SimpleWorld_Spot_ATM(config.world)
    val_world = world.clone(samples=world.nSamples // 10)
    gym = VanillaDeepHedgingGym(config.gym)

    t0 = time.time()
    train(gym=gym, world=world, val_world=val_world, config=config.trainer)
    seconds = time.time() - t0
    usage = config.usage_report()
    config.done()

    with open(d / "best_weights.pkl", "wb") as f:
        pickle.dump(gym.get_weights(), f)
    progress = read_progress(d / "cache")
    rec = {
        "kind": kind, "env": args.env, "rep": args.rep, "k": k if kind == "ph" else None,
        "epochs": args.epochs, "samples": world.nSamples, "val_samples": val_world.nSamples,
        "train_seconds": seconds, "threads": args.threads,
        "trainable_weights": int(gym.num_trainable_weights),
        "world_seed": REPLICATES[args.rep]["world_seed"], "tf_seed": REPLICATES[args.rep]["tf_seed"],
        "environment": environment_record(),
    }
    if progress is not None:
        rec["best_epoch"] = int(progress.best_epoch) + 1     # as printed by the trainer
        rec["best_training_loss"] = float(progress.best_loss)
        curves = {
            "training_loss": [float(x) for x in progress.losses.training],
            "val_loss": [float(x) for x in progress.losses.val],
            "training_util": [float(x) for x in progress.utilities.training_util],
            "val_util": [float(x) for x in progress.utilities.val_util],
        }
        write_json(d / "curves.json", curves)
    r_train = run_gym(gym, world)
    r_val = run_gym(gym, val_world)
    rec["train_mean_utility"] = float(r_train["utility"].mean())
    rec["val_mean_utility"] = float(r_val["utility"].mean())
    rec["train_cvar50"] = cvar_lower(r_train["gains"])
    rec["val_cvar50"] = cvar_lower(r_val["gains"])
    write_json(d / "metadata.json", rec)
    (d / "config_usage.txt").write_text(usage)
    print(json.dumps({k: rec[k] for k in rec if k != "environment"}, indent=1, default=float))


def cmd_extract(args):
    setup(args.threads)
    from sklearn.cluster import KMeans
    from sklearn.metrics import pairwise_distances_argmin_min
    from sklearn.preprocessing import StandardScaler

    world, _ = build_worlds(args.env, args.rep, args.samples)
    gym = load_trained("dh", args.profile, args.env, args.rep, world)
    result = gym(world.tf_data)                       # prototypes_extraction.ipynb
    price = world.data.features.per_step["price"]
    time_left = world.data.features.per_step["time_left"]
    actions = np.asarray(result["actions"])
    if args.env == "bs":
        actions = actions[:, :, 0]
        delta = np.cumsum(actions, axis=1) - actions
        X = np.stack([delta, price, time_left], axis=2).reshape(-1, 3)   # sorted: delta, price, time_left
    else:
        delta = np.cumsum(actions, axis=1) - actions
        X = np.stack([delta[:, :, 0].reshape(-1), delta[:, :, 1].reshape(-1),
                      price[:, :, 0].reshape(-1), price[:, :, 1].reshape(-1),
                      time_left.reshape(-1)], axis=1)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    ks = [int(k) for k in (args.ks.split(",") if args.ks else [PAPER_K[args.env]])]
    out = {}
    for k in ks:
        t0 = time.time()
        kmeans = KMeans(n_clusters=k, random_state=0, n_init="auto")
        labels = kmeans.fit_predict(X_scaled)
        protos = []
        for c in range(k):
            pts = X_scaled[labels == c]
            if len(pts) == 0:
                print("empty cluster", c)
                continue
            idx, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_[c].reshape(1, -1), pts)
            protos.append(pts[idx[0]])
        protos = np.stack(protos, axis=0)
        path = prototype_path(args.profile, args.env, args.rep, k)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"prototypes": protos, "scaler": scaler}, f)
        out[k] = {"n": int(len(protos)), "unique": int(np.unique(protos, axis=0).shape[0]),
                  "seconds": time.time() - t0, "path": str(path)}
        print("k=%d: %d prototypes (%d unique) in %.1fs" % (k, out[k]["n"], out[k]["unique"], out[k]["seconds"]))
    write_json(prototype_path(args.profile, args.env, args.rep, ks[0]).parent / "extraction.json",
               {"ks": out, "n_states": int(X.shape[0]), "feature_order": "delta, price, time_left (sorted)",
                "scaler_mean": scaler.mean_.tolist(), "scaler_scale": scaler.scale_.tolist()})


def bs_delta_hedge(world, vol: float = 0.2, strike: float = 1.0):
    """Black-Scholes delta hedge of the short call, with the world's spot costs."""
    from scipy.stats import norm
    spot = world.details.spot_all[:, :-1].astype(np.float64)
    hedges = world.data.market.hedges[:, :, 0].astype(np.float64)
    costs = world.data.market.cost[:, :, 0].astype(np.float64)
    time_left = world.data.features.per_step.time_left.astype(np.float64)
    d1 = (np.log(spot / strike) + 0.5 * vol * vol * time_left) / (vol * np.sqrt(time_left))
    delta = norm.cdf(d1)
    act = np.diff(np.concatenate([np.zeros((delta.shape[0], 1)), delta], axis=1), axis=1)
    pnl = np.sum(act * hedges, axis=1)
    cost = np.sum(np.abs(act) * costs, axis=1)
    payoff = world.data.market.payoff.astype(np.float64)
    return payoff + pnl - cost


def summarize_pair(a: dict, b: dict) -> dict:
    """a minus b on common paths: mean utility (paper metric) and CVaR50."""
    n = len(a["gains"])
    du = a["utility"].astype(np.float64) - b["utility"].astype(np.float64)
    dif = cvar_influence(a["gains"]) - cvar_influence(b["gains"])
    return {
        "mean_utility_diff": float(du.mean()), "mean_utility_diff_se": float(du.std(ddof=1) / np.sqrt(n)),
        "cvar50_diff": cvar_lower(a["gains"]) - cvar_lower(b["gains"]),
        "cvar50_diff_se": float(dif.std(ddof=1) / np.sqrt(n)),
    }


def model_metrics(r: dict) -> dict:
    return {
        "mean_utility": float(r["utility"].astype(np.float64).mean()),
        "mean_utility0": float(r["utility0"].astype(np.float64).mean()),
        "cvar50_gains": cvar_lower(r["gains"]),
        "cvar50_payoff": cvar_lower(r["payoff"]),
        "cvar05_gains": cvar_lower(r["gains"], 0.05),
        "cvar01_gains": cvar_lower(r["gains"], 0.01),
        "mean_gains": float(r["gains"].astype(np.float64).mean()),
        "mean_cost": float(r["cost"].astype(np.float64).mean()),
        "std_gains": float(r["gains"].astype(np.float64).std()),
    }


def cmd_evaluate(args):
    setup(args.threads)
    from deephedging.objectives import oce_utility
    k = args.k or PAPER_K[args.env]
    world, _ = build_worlds(args.env, args.rep, args.samples)
    dh = load_trained("dh", args.profile, args.env, args.rep, world)
    ph = load_trained("ph", args.profile, args.env, args.rep, world, k)
    sets = {"paper_test": PAPER_TEST[args.env], "large_test": LARGE_TEST[args.env]}
    if args.samples:   # smoke profile
        sets = {"paper_test": (PAPER_TEST[args.env][0], 2000)}
    out = {"env": args.env, "rep": args.rep, "k": k, "sets": {}}
    d = rep_dir(args.profile, args.env, args.rep) / "evaluation"
    d.mkdir(parents=True, exist_ok=True)
    for name, (seed, n) in sets.items():
        test = world.clone(seed=int(seed), samples=int(n))
        t0 = time.time()
        r_dh = run_gym(dh, test)
        r_ph = run_gym(ph, test)
        rec = {"seed": seed, "samples": n, "dh": model_metrics(r_dh), "ph": model_metrics(r_ph),
               "ph_minus_dh": summarize_pair(r_ph, r_dh),
               "unhedged_cvar50": cvar_lower(test.data.market.payoff)}
        if args.env == "bs":
            g_bs = bs_delta_hedge(test)
            rec["bs_delta_cvar50"] = cvar_lower(g_bs)
            rec["bs_delta_mean_gains"] = float(g_bs.mean())
            rec["authors_bs_bar_on_payoff"] = float(oce_utility("cvar", 1., test.data.market.payoff))
        rec["seconds"] = time.time() - t0
        out["sets"][name] = rec
        np.savez_compressed(d / f"{name}_paths.npz",
                            dh_gains=r_dh["gains"], ph_gains=r_ph["gains"],
                            dh_utility=r_dh["utility"], ph_utility=r_ph["utility"],
                            dh_utility0=r_dh["utility0"], ph_utility0=r_ph["utility0"],
                            payoff=r_dh["payoff"])
        print(name, json.dumps(rec["ph_minus_dh"]), "DH", rec["dh"]["mean_utility"],
              "PH", rec["ph"]["mean_utility"], "unhedged(DH y0)", rec["dh"]["mean_utility0"])
    if args.env == "bs":
        # The paper's "BS" bar: plot_bs_hedge.plot_blackscholes() on the training world.
        out["authors_bs_bar_training_world"] = float(oce_utility("cvar", 1., world.data.market.payoff))
        out["bs_delta_cvar50_training_world"] = cvar_lower(bs_delta_hedge(world))
    out["environment"] = environment_record()
    write_json(d / "evaluation.json", out)


def cmd_summarize(args):
    root = profile_root(args.profile)
    rows = []
    for env in ("bs", "sv"):
        for rep in REPLICATES:
            p = root / env / rep / "evaluation" / "evaluation.json"
            if not p.exists():
                continue
            ev = json.load(open(p))
            meta_dh = json.load(open(root / env / rep / "dh" / "metadata.json"))
            meta_ph = json.load(open(root / env / rep / "ph" / "metadata.json"))
            for name, s in ev["sets"].items():
                rows.append({
                    "env": env, "rep": rep, "set": name, "n": s["samples"],
                    "unhedged": s["dh"]["mean_utility0"], "dh": s["dh"]["mean_utility"],
                    "ph": s["ph"]["mean_utility"],
                    "dh_vs_unhedged": s["dh"]["mean_utility"] - s["dh"]["mean_utility0"],
                    "ph_vs_unhedged": s["ph"]["mean_utility"] - s["ph"]["mean_utility0"],
                    "ph_vs_dh": s["ph_minus_dh"]["mean_utility_diff"],
                    "ph_vs_dh_se": s["ph_minus_dh"]["mean_utility_diff_se"],
                    "ph_vs_dh_rel": s["ph_minus_dh"]["mean_utility_diff"] / abs(s["dh"]["mean_utility"]),
                    "cvar50_dh": s["dh"]["cvar50_gains"], "cvar50_ph": s["ph"]["cvar50_gains"],
                    "cvar50_ph_vs_dh": s["ph_minus_dh"]["cvar50_diff"],
                    "cvar50_ph_vs_dh_se": s["ph_minus_dh"]["cvar50_diff_se"],
                    "dh_best_epoch": meta_dh.get("best_epoch"), "ph_best_epoch": meta_ph.get("best_epoch"),
                    "dh_train_min": meta_dh["train_seconds"] / 60, "ph_train_min": meta_ph["train_seconds"] / 60,
                    "bs_delta_cvar50": s.get("bs_delta_cvar50"),
                    "authors_bs_bar": s.get("authors_bs_bar_on_payoff"),
                })
    write_json(root / "summary_rows.json", rows)
    agg = {}
    for env in ("bs", "sv"):
        for name in ("paper_test", "large_test"):
            sub = [r for r in rows if r["env"] == env and r["set"] == name]
            if not sub:
                continue
            gaps = np.array([r["ph_vs_dh"] for r in sub])
            rel = np.array([r["ph_vs_dh_rel"] for r in sub])
            cg = np.array([r["cvar50_ph_vs_dh"] for r in sub])
            n = len(sub)
            agg[f"{env}/{name}"] = {
                "replicates": [r["rep"] for r in sub],
                "gap_mean": float(gaps.mean()), "gap_sd": float(gaps.std(ddof=1)) if n > 1 else None,
                "gap_min": float(gaps.min()), "gap_max": float(gaps.max()),
                "rel_gap_mean": float(rel.mean()),
                "cvar50_gap_mean": float(cg.mean()),
                "cvar50_gap_sd": float(cg.std(ddof=1)) if n > 1 else None,
                "dh_sd": float(np.std([r["dh"] for r in sub], ddof=1)) if n > 1 else None,
                "ph_sd": float(np.std([r["ph"] for r in sub], ddof=1)) if n > 1 else None,
                "paper": PAPER_TABLE2[env],
            }
    write_json(root / "summary.json", agg)
    for r in rows:
        print("%s %-5s %-10s n=%6d  unh %.5f  DH %.5f  PH %.5f  PH-DH %+.5f (se %.5f, %+.2f%%)  CVaR50 PH-DH %+.5f (se %.5f)  ep DH %s PH %s" % (
            r["env"], r["rep"], r["set"], r["n"], r["unhedged"], r["dh"], r["ph"], r["ph_vs_dh"],
            r["ph_vs_dh_se"], 100 * r["ph_vs_dh_rel"], r["cvar50_ph_vs_dh"], r["cvar50_ph_vs_dh_se"],
            r["dh_best_epoch"], r["ph_best_epoch"]))
    print(json.dumps(agg, indent=1, default=float))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train-dh", "extract", "train-ph", "evaluate", "summarize"])
    p.add_argument("--env", choices=["bs", "sv"])
    p.add_argument("--rep", default="paper", choices=list(REPLICATES))
    p.add_argument("--profile", default="paper800")
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--samples", type=int, default=None, help="override training samples (smoke tests only)")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--ks", default=None, help="comma-separated prototype counts to extract")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if args.command == "train-dh":
        cmd_train(args, "dh")
    elif args.command == "train-ph":
        cmd_train(args, "ph")
    elif args.command == "extract":
        cmd_extract(args)
    elif args.command == "evaluate":
        cmd_evaluate(args)
    else:
        cmd_summarize(args)


if __name__ == "__main__":
    main()
