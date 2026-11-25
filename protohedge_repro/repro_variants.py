"""Further ProtoHedge arms: the distance-based similarities of the notebooks.

The released ``ClusteredProtoLayer`` uses an MLP encoder (Dense 32 ReLU ->
Dense D).  The authors' notebooks show two earlier, encoder-free layers, both
rebuilt here as subclasses and swapped in for this process only
(``protohedge-main`` is not modified):

``--variant weighted`` (default; output directory ``ph_weighted``)
    The paper's Section 3.3 "weighted squared Euclidean distance between the
    standardized input and the fixed prototypes".  The notebooks ("NEW
    WEIGHTED SIMILARITY" cells; the stochastic volatility K=500 model with
    1005 trainable weights whose test utility -0.09042 matches Table 2) train
    per-feature weights, initialised at one:

        d_k(x) = sum_j (w_j (x_j - p_kj))^2,   sim = softmax(-d),   a = sim @ softclip(u)

``--variant plain`` (output directory ``ph_plain``)
    The same with w fixed at one (no trainable metric).  This is the layer of
    the authors' Black-Scholes runs logged in ``test-proto-trainer.ipynb`` and
    ``proto-trainer.ipynb`` (2025-05-31 / 2025-06-19: "ProtoAgent using 100
    trainable weights" for K=100, best training loss 0.161502), the only BS
    model in the notebooks consistent with the Table 2 BS gap.

Usage (after ``repro.py extract`` has written the prototype bank):

    repro_variants.py train --env sv --rep paper
    repro_variants.py evaluate --env sv --rep paper
    repro_variants.py train --variant plain --env bs --rep paper
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import repro  # noqa: E402  (shared protocol constants and helpers)

VARIANT_DIRS = {"weighted": "ph_weighted", "plain": "ph_plain"}
USER_VERSIONS = {"weighted": "weighted_distance_v1", "plain": "plain_distance_v1"}


def install_plain_layer():
    import tensorflow as tf
    import deephedging.agents as agents
    from deephedging.layers import ClusteredProtoLayer

    class PlainDistanceProtoLayer(ClusteredProtoLayer):
        def __init__(self, nInst, prototypes, config, name=None):
            super().__init__(nInst, prototypes, config, name=name)
            del self.pre_mlp          # no encoder (see WeightedDistanceProtoLayer)

        def call(self, x):
            diff = tf.expand_dims(x, axis=1) - tf.expand_dims(self.prototypes, axis=0)   # [B, P, D]
            distances = tf.reduce_sum(tf.square(diff), axis=2)                            # [B, P]
            similarities = tf.nn.softmax(-distances, axis=1)
            bounded = self.softclip(self.prototype_actions_unbounded, self.lbnd, self.ubnd)
            return tf.matmul(similarities, bounded)

    agents.ClusteredProtoLayer = PlainDistanceProtoLayer
    return PlainDistanceProtoLayer


def install_layer(variant: str):
    return install_weighted_layer() if variant == "weighted" else install_plain_layer()


def install_weighted_layer():
    import tensorflow as tf
    import deephedging.agents as agents
    from deephedging.layers import ClusteredProtoLayer

    class WeightedDistanceProtoLayer(ClusteredProtoLayer):
        def __init__(self, nInst, prototypes, config, name=None):
            super().__init__(nInst, prototypes, config, name=name)
            # The weighted variant has no encoder.  The parent creates an
            # (unbuilt) MLP; drop it so Keras does not track it.
            del self.pre_mlp
            D = int(self.prototypes.shape[1])
            self.feature_weights = self.add_weight(
                name="feature_weights", shape=(D,),
                initializer=tf.constant_initializer(np.ones(D, dtype=np.float32)),
                trainable=True, dtype=tf.float32)

        def call(self, x):
            diff = tf.expand_dims(x, axis=1) - tf.expand_dims(self.prototypes, axis=0)   # [B, P, D]
            distances = tf.reduce_sum(tf.square(diff * self.feature_weights), axis=2)     # [B, P]
            similarities = tf.nn.softmax(-distances, axis=1)
            bounded = self.softclip(self.prototype_actions_unbounded, self.lbnd, self.ubnd)
            return tf.matmul(similarities, bounded)

    agents.ClusteredProtoLayer = WeightedDistanceProtoLayer
    return WeightedDistanceProtoLayer


def gym_config(config, rep: str, proto: Path, variant: str = "weighted"):
    repro.ph_gym_config(config, rep, proto)
    config.gym.user_version = USER_VERSIONS[variant]   # distinct cache key


def build_gym(rep: str, proto: Path, variant: str = "weighted"):
    from cdxbasics.config import Config
    from deephedging.gym import VanillaDeepHedgingGym
    config = Config()
    gym_config(config, rep, proto, variant)
    return VanillaDeepHedgingGym(config.gym)


def cmd_train(args):
    repro.setup(args.threads)
    install_layer(args.variant)
    from cdxbasics.config import Config
    from deephedging.world import SimpleWorld_Spot_ATM
    from deephedging.gym import VanillaDeepHedgingGym
    from deephedging.trainer import train

    VARIANT = VARIANT_DIRS[args.variant]
    d = repro.rep_dir(args.profile, args.env, args.rep) / VARIANT
    d.mkdir(parents=True, exist_ok=True)
    if (d / "best_weights.pkl").exists() and not args.force:
        print("already trained:", d)
        return
    k = args.k or repro.PAPER_K[args.env]
    proto = repro.prototype_path(args.profile, args.env, args.rep, k)
    if not proto.exists():
        raise SystemExit("missing prototype bank %s" % proto)
    config = Config()
    repro.world_config(config, args.env, args.rep, args.samples)
    gym_config(config, args.rep, proto, args.variant)
    repro.trainer_config(config, args.env, "ph", args.epochs, d / "cache")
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
    progress = repro.read_progress(d / "cache")
    rec = {"kind": VARIANT, "env": args.env, "rep": args.rep, "k": k, "epochs": args.epochs,
           "samples": world.nSamples, "train_seconds": seconds, "threads": args.threads,
           "trainable_weights": int(gym.num_trainable_weights),
           "environment": repro.environment_record()}
    if args.variant == "weighted":
        rec["feature_weights"] = [float(v) for v in gym.agent.proto_layer.feature_weights.numpy()]
    if progress is not None:
        rec["best_epoch"] = int(progress.best_epoch) + 1
        rec["best_training_loss"] = float(progress.best_loss)
        repro.write_json(d / "curves.json", {
            "training_loss": [float(x) for x in progress.losses.training],
            "val_loss": [float(x) for x in progress.losses.val]})
    r_train = repro.run_gym(gym, world)
    r_val = repro.run_gym(gym, val_world)
    rec.update(train_mean_utility=float(r_train["utility"].mean()),
               val_mean_utility=float(r_val["utility"].mean()),
               train_cvar50=repro.cvar_lower(r_train["gains"]), val_cvar50=repro.cvar_lower(r_val["gains"]))
    repro.write_json(d / "metadata.json", rec)
    (d / "config_usage.txt").write_text(usage)
    print(json.dumps({k: rec[k] for k in rec if k != "environment"}, indent=1, default=float))


def cmd_evaluate(args):
    repro.setup(args.threads)
    k = args.k or repro.PAPER_K[args.env]
    world, _ = repro.build_worlds(args.env, args.rep, args.samples)
    VARIANT = VARIANT_DIRS[args.variant]
    dh = repro.load_trained("dh", args.profile, args.env, args.rep, world)   # standard agent
    install_layer(args.variant)                                               # from here on: variant layer
    proto = repro.prototype_path(args.profile, args.env, args.rep, k)
    phw = build_gym(args.rep, proto, args.variant)
    phw(repro.slice_tree(world.tf_data, 0, 64))
    with open(repro.rep_dir(args.profile, args.env, args.rep) / VARIANT / "best_weights.pkl", "rb") as f:
        phw.set_weights(pickle.load(f))
    sets = {"paper_test": repro.PAPER_TEST[args.env], "large_test": repro.LARGE_TEST[args.env]}
    if args.samples:
        sets = {"paper_test": (repro.PAPER_TEST[args.env][0], 2000)}
    out = {"env": args.env, "rep": args.rep, "k": k, "variant": VARIANT, "sets": {}}
    d = repro.rep_dir(args.profile, args.env, args.rep) / "evaluation"
    d.mkdir(parents=True, exist_ok=True)
    for name, (seed, n) in sets.items():
        test = world.clone(seed=int(seed), samples=int(n))
        r_dh = repro.run_gym(dh, test)
        r_w = repro.run_gym(phw, test)
        rec = {"seed": seed, "samples": n, "dh": repro.model_metrics(r_dh), "ph": repro.model_metrics(r_w),
               "ph_minus_dh": repro.summarize_pair(r_w, r_dh),
               "unhedged_cvar50": repro.cvar_lower(test.data.market.payoff)}
        out["sets"][name] = rec
        np.savez_compressed(d / f"{name}_paths_{VARIANT}.npz", ph_gains=r_w["gains"],
                            ph_utility=r_w["utility"], ph_utility0=r_w["utility0"])
        print(name, json.dumps(rec["ph_minus_dh"]), "DH", rec["dh"]["mean_utility"],
              "PHw", rec["ph"]["mean_utility"])
    out["environment"] = repro.environment_record()
    repro.write_json(d / f"evaluation_{VARIANT}.json", out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["train", "evaluate"])
    p.add_argument("--variant", choices=list(VARIANT_DIRS), default="weighted")
    p.add_argument("--env", choices=["bs", "sv"], required=True)
    p.add_argument("--rep", default="paper", choices=list(repro.REPLICATES))
    p.add_argument("--profile", default="paper800")
    p.add_argument("--epochs", type=int, default=800)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    cmd_train(args) if args.command == "train" else cmd_evaluate(args)


if __name__ == "__main__":
    main()
