from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deephedging.prototype_extraction_torch import build_prototype_payload, save_prototype_payload
from deephedging.real_data_analysis_torch import evaluate_saved_artifact, save_model_artifact
from deephedging.real_data_sweep_torch import (
    MODEL_FEATURES,
    evaluate_gym,
    objective_cfg,
    proto_model_cfg,
    split_indices,
    training_cfg,
    world_cfg,
)
from deephedging.run_train_torch import run_experiment


def _safe_token(value):
    text = str(value)
    text = text.replace("-", "m").replace(".", "p").replace("+", "")
    return re.sub(r"[^A-Za-z0-9_=.,-]+", "_", text)


def _float_token(value):
    value = float(value)
    if value == 0.0:
        return "0"
    return _safe_token(f"{value:.0e}" if abs(value) < 1e-2 else f"{value:.2f}")


def _training_cfg_compat(**cfg):
    selection_min_epoch = cfg.pop("selection_min_epoch", None)
    out = training_cfg(**cfg)
    if selection_min_epoch is not None:
        out["selection_min_epoch"] = int(selection_min_epoch)
    return out


def _as_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def prototype_drift_metrics(model):
    if not hasattr(model, "prototypes") or not hasattr(model, "initial_prototypes"):
        return {
            "prototype_drift_l2_mean": np.nan,
            "prototype_drift_l2_max": np.nan,
            "prototype_drift_abs_mean": np.nan,
        }
    drift = _as_numpy(model.prototypes) - _as_numpy(model.initial_prototypes)
    l2 = np.linalg.norm(drift, axis=1)
    return {
        "prototype_drift_l2_mean": float(l2.mean()),
        "prototype_drift_l2_max": float(l2.max()),
        "prototype_drift_abs_mean": float(np.abs(drift).mean()),
    }


def training_meta(result):
    history = result.get("history", {})
    return {
        "selected_epoch": history.get("best_epoch"),
        "selected_score": history.get("best_score"),
        "selection_metric": history.get("selection_metric"),
        "selection_min_epoch": history.get("selection_min_epoch"),
    }


def make_tuning_specs(
    moving_anchor_weights=(0.0, 1e-5, 1e-4, 1e-3),
    moving_lr_scales=(0.25, 0.5, 1.0),
    moving_unfreeze_epochs=(0, 5),
    affine_action_scales=(0.05, 0.10, 0.15, 0.25),
    affine_l2_weights=(1e-5, 1e-4, 1e-3),
    default_unfreeze_epoch=5,
):
    specs = []

    static_selection_min = int(default_unfreeze_epoch) + 1
    specs.append(
        {
            "tune_family": "static",
            "tune_id": "static",
            "model_name_prefix": "proto_static",
            "model": {"proto_variant": "standard", "learn_prototypes": False},
            "training": {
                "prototype_unfreeze_epoch": int(default_unfreeze_epoch),
                "selection_min_epoch": static_selection_min,
            },
            "params": {},
        }
    )

    for anchor in moving_anchor_weights:
        for lr_scale in moving_lr_scales:
            for unfreeze in moving_unfreeze_epochs:
                tune_id = (
                    f"moving_anchor={_float_token(anchor)}_"
                    f"plr={_float_token(lr_scale)}_"
                    f"unfreeze={int(unfreeze)}"
                )
                specs.append(
                    {
                        "tune_family": "moving",
                        "tune_id": tune_id,
                        "model_name_prefix": "proto_moving",
                        "model": {"proto_variant": "standard", "learn_prototypes": True},
                        "training": {
                            "proto_anchor_weight": float(anchor),
                            "prototype_lr_scale": float(lr_scale),
                            "prototype_unfreeze_epoch": int(unfreeze),
                            "selection_min_epoch": max(1, int(unfreeze) + 1),
                        },
                        "params": {
                            "moving_anchor_weight": float(anchor),
                            "moving_prototype_lr_scale": float(lr_scale),
                            "moving_unfreeze_epoch": int(unfreeze),
                        },
                    }
                )

    for scale in affine_action_scales:
        for l2_weight in affine_l2_weights:
            tune_id = f"affine_scale={_float_token(scale)}_l2={_float_token(l2_weight)}"
            specs.append(
                {
                    "tune_family": "affine",
                    "tune_id": tune_id,
                    "model_name_prefix": "proto_affine",
                    "model": {
                        "proto_variant": "affine",
                        "learn_prototypes": True,
                        "affine_action_scale": float(scale),
                    },
                    "training": {
                        "affine_l2_weight": float(l2_weight),
                        "prototype_unfreeze_epoch": int(default_unfreeze_epoch),
                        "selection_min_epoch": static_selection_min,
                    },
                    "params": {
                        "affine_action_scale": float(scale),
                        "affine_l2_weight": float(l2_weight),
                    },
                }
            )

    return specs


def load_tuning_results(output_root):
    path = Path(output_root) / "tuning_results.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path)


def _run_key(seed, n_prototypes, tune_id):
    return f"seed={int(seed)}|k={n_prototypes}|{tune_id}"


def _is_completed(existing, run_key):
    if existing.empty or "tune_run_key" not in existing.columns:
        return False
    return bool(((existing["tune_run_key"] == run_key) & (existing["split"] == "test")).any())


def _checkpoint(output_root, existing, new_rows):
    output_root = Path(output_root)
    rows = [existing] if not existing.empty else []
    if new_rows:
        rows.append(pd.DataFrame(new_rows))
    out = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not out.empty:
        out = out.drop_duplicates(subset=["tune_run_key", "split"], keep="last")
        out.to_csv(output_root / "tuning_results.csv", index=False)
    return out


def _score_model(
    *,
    result,
    output_root,
    data_path,
    splits,
    seed,
    risk_measure,
    model_name,
    model_family,
    world_kwargs,
    tune_run_key,
    tune_family,
    tune_id,
    n_prototypes=None,
    prototype_source=None,
    weighted_similarity=None,
    learn_distance_feature_weights=None,
    extra_row=None,
):
    extra_row = dict(extra_row or {})
    proto_metrics = prototype_drift_metrics(result["model"])
    meta = training_meta(result)

    proto_action_norm_mean = np.nan
    proto_action_norm_max = np.nan
    proto_actions = getattr(result["model"], "prototype_actions", None)
    if proto_actions is not None:
        proto_actions = _as_numpy(proto_actions)
        proto_action_norm_mean = float(np.linalg.norm(proto_actions, axis=1).mean())
        proto_action_norm_max = float(np.linalg.norm(proto_actions, axis=1).max())

    artifact_dir = save_model_artifact(
        result=result,
        artifact_root=Path(output_root) / "model_artifacts",
        model_name=model_name,
        seed=seed,
        risk_measure=risk_measure,
        split_indices=splits,
        data_path=data_path,
        world_kwargs=world_kwargs,
        model_family=model_family,
        prototype_source=prototype_source,
        n_prototypes=n_prototypes,
        weighted_similarity=weighted_similarity,
        learn_distance_feature_weights=learn_distance_feature_weights,
    )

    rows = []
    for split_name, idx in splits.items():
        _, _, metrics = evaluate_gym(
            result["gym"],
            data_path=data_path,
            indices=idx,
            label=f"{model_name} {split_name}",
            world_kwargs=world_kwargs,
        )
        row = {
            "model": model_name,
            "model_base": model_name.split("_k=")[0],
            "tune_family": tune_family,
            "tune_id": tune_id,
            "tune_run_key": tune_run_key,
            "split": split_name,
            "seed": int(seed),
            "risk_measure": str(risk_measure),
            "model_family": model_family,
            "artifact_dir": str(artifact_dir),
            "prototype_source": prototype_source,
            "n_prototypes": np.nan if n_prototypes is None else int(n_prototypes),
            "weighted_similarity": weighted_similarity,
            "learn_distance_feature_weights": learn_distance_feature_weights,
            "proto_action_norm_mean": proto_action_norm_mean,
            "proto_action_norm_max": proto_action_norm_max,
            **meta,
            **proto_metrics,
            **extra_row,
            **metrics,
        }
        rows.append(row)
    return rows


def run_spy_affine_moving_tuning(
    *,
    data_path="Data/NEW_PANEL/episodes/SPY_training_paths.npy",
    output_root=".deephedging_real_runs/proto_affine_moving_tuning_spy",
    seeds=(1234, 1235, 1236, 1237, 1238),
    prototype_counts=(48, 96, 144),
    epochs=50,
    lr=1e-3,
    batch_size=64,
    epoch_refresh=5,
    max_points=120000,
    train_frac=0.70,
    val_frac=0.15,
    samples=None,
    risk_measure="cvar",
    selection_metric="val_loss",
    weighted_similarity=True,
    learn_distance_feature_weights=False,
    prototype_source="vanilla",
    feature_names=MODEL_FEATURES,
    moving_anchor_weights=(0.0, 1e-5, 1e-4, 1e-3),
    moving_lr_scales=(0.25, 0.5, 1.0),
    moving_unfreeze_epochs=(0, 5),
    affine_action_scales=(0.05, 0.10, 0.15, 0.25),
    affine_l2_weights=(1e-5, 1e-4, 1e-3),
    default_anchor_weight=1e-3,
    default_prototype_lr_scale=0.25,
    default_unfreeze_epoch=5,
    proto_diversity_weight=1e-3,
    proto_l2_weight=1e-4,
    normalize=True,
    hedge_mode="step",
    position_bounds=True,
):
    data_path = Path(data_path)
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "prototypes").mkdir(parents=True, exist_ok=True)
    (output_root / "model_artifacts").mkdir(parents=True, exist_ok=True)

    data = np.load(data_path, mmap_mode="r")
    specs = make_tuning_specs(
        moving_anchor_weights=moving_anchor_weights,
        moving_lr_scales=moving_lr_scales,
        moving_unfreeze_epochs=moving_unfreeze_epochs,
        affine_action_scales=affine_action_scales,
        affine_l2_weights=affine_l2_weights,
        default_unfreeze_epoch=default_unfreeze_epoch,
    )

    config = {
        "data_path": str(data_path),
        "output_root": str(output_root),
        "seeds": list(seeds),
        "prototype_counts": list(prototype_counts),
        "epochs": int(epochs),
        "lr": float(lr),
        "batch_size": batch_size,
        "epoch_refresh": int(epoch_refresh),
        "risk_measure": str(risk_measure),
        "selection_metric": str(selection_metric),
        "weighted_similarity": bool(weighted_similarity),
        "learn_distance_feature_weights": bool(learn_distance_feature_weights),
        "prototype_source": str(prototype_source),
        "feature_names": list(feature_names),
        "moving_anchor_weights": list(moving_anchor_weights),
        "moving_lr_scales": list(moving_lr_scales),
        "moving_unfreeze_epochs": list(moving_unfreeze_epochs),
        "affine_action_scales": list(affine_action_scales),
        "affine_l2_weights": list(affine_l2_weights),
    }
    with open(output_root / "tuning_config.json", "w") as f:
        json.dump(config, f, indent=2)

    existing = load_tuning_results(output_root)
    new_rows = []

    common_training = {
        "epochs": int(epochs),
        "lr": float(lr),
        "batch_size": batch_size,
        "epoch_refresh": int(epoch_refresh),
        "selection_metric": str(selection_metric),
        "proto_anchor_weight": float(default_anchor_weight),
        "proto_proximity_weight": 0.0,
        "proto_diversity_weight": float(proto_diversity_weight),
        "proto_l2_weight": float(proto_l2_weight),
        "prototype_lr_scale": float(default_prototype_lr_scale),
        "prototype_unfreeze_epoch": int(default_unfreeze_epoch),
        "selection_min_epoch": int(default_unfreeze_epoch) + 1,
        "action_penalty_weight": 0.0,
        "delta_penalty_weight": 0.0,
    }

    def make_training_override(extra=None):
        cfg = dict(common_training)
        if extra:
            cfg.update(extra)
        return _training_cfg_compat(**cfg)

    def make_world_kwargs(seed):
        return {
            "seed": int(seed),
            "normalize": bool(normalize),
            "hedge_mode": str(hedge_mode),
            "position_bounds": bool(position_bounds),
        }

    for seed in seeds:
        print(f"\n===== tuning seed={seed} =====")
        splits = split_indices(
            data.shape[0],
            train_frac=train_frac,
            val_frac=val_frac,
            seed=int(seed),
            samples=samples,
        )
        world_kwargs = make_world_kwargs(seed)
        train_world_cfg = world_cfg(
            data_path=data_path,
            indices=splits["train"],
            val_indices=splits["val"],
            **world_kwargs,
        )

        vanilla_key = _run_key(seed, "vanilla", "vanilla")
        missing_payload = any(
            not (output_root / "prototypes" / f"seed_{seed}_risk_{risk_measure}_source_{prototype_source}_k_{k}.pkl").exists()
            for k in prototype_counts
        )
        need_vanilla = missing_payload or not _is_completed(existing, vanilla_key)
        vanilla = None
        if need_vanilla:
            print("Running vanilla reference...")
            vanilla = run_experiment(
                override_world=train_world_cfg,
                override_model={
                    "agent_type": "feed_forward",
                    "feature_list": feature_names,
                    "network_width": 20,
                    "network_depth": 3,
                    "activation": "softplus",
                },
                override_objective=objective_cfg(risk_measure=risk_measure),
                override_training=make_training_override(),
            )
            if not _is_completed(existing, vanilla_key):
                new_rows.extend(
                    _score_model(
                        result=vanilla,
                        output_root=output_root,
                        data_path=data_path,
                        splits=splits,
                        seed=seed,
                        risk_measure=risk_measure,
                        model_name="vanilla",
                        model_family="vanilla",
                        world_kwargs=world_kwargs,
                        tune_run_key=vanilla_key,
                        tune_family="vanilla",
                        tune_id="vanilla",
                    )
                )
                existing = _checkpoint(output_root, existing, new_rows)
                new_rows = []
        else:
            print("Skipping vanilla reference; completed rows and prototype payloads already exist.")

        for n_prototypes in prototype_counts:
            prototype_path = (
                output_root
                / "prototypes"
                / f"seed_{seed}_risk_{risk_measure}_source_{prototype_source}_k_{int(n_prototypes)}.pkl"
            )
            if not prototype_path.exists():
                if vanilla is None:
                    print("Running vanilla reference to build missing prototype payload...")
                    vanilla = run_experiment(
                        override_world=train_world_cfg,
                        override_model={
                            "agent_type": "feed_forward",
                            "feature_list": feature_names,
                            "network_width": 20,
                            "network_depth": 3,
                            "activation": "softplus",
                        },
                        override_objective=objective_cfg(risk_measure=risk_measure),
                        override_training=make_training_override(),
                    )
                payload = build_prototype_payload(
                    world=vanilla["world"],
                    result=vanilla["training_result"],
                    n_prototypes=int(n_prototypes),
                    feature_names=feature_names,
                    random_state=int(seed),
                    max_points=max_points,
                )
                save_prototype_payload(payload, prototype_path)

            print(f"\n--- tuning seed={seed} k={n_prototypes} ---")
            for spec in specs:
                run_key = _run_key(seed, int(n_prototypes), spec["tune_id"])
                if _is_completed(existing, run_key):
                    print(f"Skipping completed {run_key}")
                    continue

                model_name = f"{spec['model_name_prefix']}_k={int(n_prototypes)}_{spec['tune_id']}"
                print(f"Running {model_name}...")
                model_extra = dict(spec["model"])
                proto_variant = model_extra.pop("proto_variant")
                learn_prototypes = bool(model_extra.pop("learn_prototypes"))
                proto = run_experiment(
                    override_world=train_world_cfg,
                    override_model=proto_model_cfg(
                        prototype_path=prototype_path,
                        proto_variant=proto_variant,
                        weighted_similarity=weighted_similarity,
                        learn_distance_feature_weights=learn_distance_feature_weights,
                        learn_prototypes=learn_prototypes,
                        **model_extra,
                    ),
                    override_objective=objective_cfg(risk_measure=risk_measure),
                    override_training=make_training_override(spec["training"]),
                )
                row_extra = {
                    "proto_variant": proto_variant,
                    "learn_prototypes": learn_prototypes,
                    "proto_anchor_weight": make_training_override(spec["training"]).get("proto_anchor_weight"),
                    "prototype_lr_scale": make_training_override(spec["training"]).get("prototype_lr_scale"),
                    "prototype_unfreeze_epoch": make_training_override(spec["training"]).get("prototype_unfreeze_epoch"),
                    **spec["params"],
                }
                new_rows.extend(
                    _score_model(
                        result=proto,
                        output_root=output_root,
                        data_path=data_path,
                        splits=splits,
                        seed=seed,
                        risk_measure=risk_measure,
                        model_name=model_name,
                        model_family="proto",
                        world_kwargs=world_kwargs,
                        tune_run_key=run_key,
                        tune_family=spec["tune_family"],
                        tune_id=spec["tune_id"],
                        n_prototypes=int(n_prototypes),
                        prototype_source=prototype_source,
                        weighted_similarity=weighted_similarity,
                        learn_distance_feature_weights=learn_distance_feature_weights,
                        extra_row=row_extra,
                    )
                )
                existing = _checkpoint(output_root, existing, new_rows)
                new_rows = []

    return _checkpoint(output_root, existing, new_rows)


def tuning_summary(results):
    df = pd.read_csv(results) if isinstance(results, (str, Path)) else results.copy()
    test = df[df["split"] == "test"].copy()
    return (
        test.groupby(["tune_family", "tune_id", "n_prototypes"], dropna=False)
        .agg(
            seeds=("seed", "nunique"),
            selected_epoch_avg=("selected_epoch", "mean"),
            gains_mean_avg=("gains_mean", "mean"),
            gains_mean_std=("gains_mean", "std"),
            gains_cvar05_avg=("gains_cvar05", "mean"),
            gains_cvar05_std=("gains_cvar05", "std"),
            shortfall_prob_avg=("shortfall_prob", "mean"),
            action_abs_mean_avg=("action_abs_mean", "mean"),
            delta_abs_mean_avg=("delta_abs_mean", "mean"),
            bound_touch_avg=("pct_paths_touch_any_position_bound", "mean"),
            prototype_drift_l2_mean_avg=("prototype_drift_l2_mean", "mean"),
        )
        .reset_index()
        .sort_values(["n_prototypes", "gains_cvar05_avg", "gains_mean_avg"], ascending=[True, False, False])
    )


def paired_gaps_vs_static(results):
    df = pd.read_csv(results) if isinstance(results, (str, Path)) else results.copy()
    test = df[df["split"] == "test"].copy()
    static_ref = test[test["tune_family"] == "static"][
        ["seed", "n_prototypes", "gains_mean", "gains_cvar05", "shortfall_prob"]
    ].rename(
        columns={
            "gains_mean": "static_gains_mean",
            "gains_cvar05": "static_gains_cvar05",
            "shortfall_prob": "static_shortfall_prob",
        }
    )
    paired = test[test["tune_family"].isin(["moving", "affine"])].merge(
        static_ref,
        on=["seed", "n_prototypes"],
        how="inner",
    )
    for metric in ["gains_mean", "gains_cvar05", "shortfall_prob"]:
        paired[f"{metric}_gap_vs_static"] = paired[metric] - paired[f"static_{metric}"]

    return (
        paired.groupby(["tune_family", "tune_id", "n_prototypes"], dropna=False)
        .agg(
            seeds=("seed", "nunique"),
            mean_gap_vs_static=("gains_mean_gap_vs_static", "mean"),
            mean_gap_std=("gains_mean_gap_vs_static", "std"),
            cvar_gap_vs_static=("gains_cvar05_gap_vs_static", "mean"),
            cvar_gap_std=("gains_cvar05_gap_vs_static", "std"),
            shortfall_gap_vs_static=("shortfall_prob_gap_vs_static", "mean"),
            prototype_drift_l2_mean_avg=("prototype_drift_l2_mean", "mean"),
        )
        .reset_index()
        .sort_values(["n_prototypes", "cvar_gap_vs_static", "mean_gap_vs_static"], ascending=[True, False, False])
    )


def winner_counts(results):
    df = pd.read_csv(results) if isinstance(results, (str, Path)) else results.copy()
    test = df[(df["split"] == "test") & (df["tune_family"] != "vanilla")].copy()
    rows = []
    for metric, ascending in [("gains_cvar05", False), ("gains_mean", False), ("shortfall_prob", True)]:
        for (seed, k), group in test.groupby(["seed", "n_prototypes"]):
            winner = group.sort_values(metric, ascending=ascending).iloc[0]
            rows.append(
                {
                    "metric": metric,
                    "seed": int(seed),
                    "n_prototypes": int(k),
                    "winner_family": winner["tune_family"],
                    "winner_id": winner["tune_id"],
                }
            )
    return (
        pd.DataFrame(rows)
        .groupby(["metric", "winner_family", "winner_id"])
        .size()
        .reset_index(name="wins")
        .sort_values(["metric", "wins"], ascending=[True, False])
    )


def best_candidates(results, top_n=12, metric="gains_cvar05"):
    df = pd.read_csv(results) if isinstance(results, (str, Path)) else results.copy()
    test = df[(df["split"] == "test") & (df["tune_family"].isin(["moving", "affine", "static"]))].copy()
    ascending = metric in {"shortfall_prob", "cost_mean", "action_abs_mean", "delta_abs_mean"}
    return test.sort_values([metric, "gains_mean"], ascending=[ascending, False]).head(int(top_n)).copy()


def _nearest_bank_distance(prototypes, feature_bank, max_bank_points=50000, seed=0):
    prototypes = np.asarray(prototypes, dtype=np.float32)
    feature_bank = np.asarray(feature_bank, dtype=np.float32)
    if feature_bank.shape[0] > max_bank_points:
        rng = np.random.default_rng(int(seed))
        idx = rng.choice(feature_bank.shape[0], size=int(max_bank_points), replace=False)
        feature_bank = feature_bank[idx]
    min_dist = []
    chunk = 4096
    for proto in prototypes:
        best = np.inf
        for start in range(0, feature_bank.shape[0], chunk):
            bank = feature_bank[start : start + chunk]
            dist = np.sum((bank - proto[None, :]) ** 2, axis=1)
            best = min(best, float(np.min(dist)))
        min_dist.append(np.sqrt(best))
    return np.asarray(min_dist, dtype=np.float32)


def artifact_interpretability_table(candidate_rows, max_artifacts=12, max_bank_points=50000):
    rows = []
    candidates = candidate_rows.head(int(max_artifacts)).copy()
    for _, row in candidates.iterrows():
        artifact_dir = Path(row["artifact_dir"])
        bundle, result, _ = evaluate_saved_artifact(artifact_dir, split="test")
        agent = bundle["gym"].agent
        meta = bundle["metadata"]
        proto_path = meta.get("prototype_path")
        prototypes = _as_numpy(agent.prototypes) if hasattr(agent, "prototypes") else None
        initial = _as_numpy(agent.initial_prototypes) if hasattr(agent, "initial_prototypes") else None
        drift = prototypes - initial if prototypes is not None and initial is not None else None

        nearest_mean = np.nan
        nearest_max = np.nan
        if proto_path and prototypes is not None:
            with open(proto_path, "rb") as f:
                payload = pickle.load(f)
            feature_bank = payload.get("feature_bank")
            if feature_bank is not None:
                nearest = _nearest_bank_distance(
                    prototypes,
                    feature_bank,
                    max_bank_points=max_bank_points,
                    seed=int(row["seed"]),
                )
                nearest_mean = float(nearest.mean())
                nearest_max = float(nearest.max())

        entropy_mean = np.nan
        effective_prototypes = np.nan
        top1_hhi = np.nan
        active_proto_frac = np.nan
        if "prototype_weights" in result:
            weights = _as_numpy(result["prototype_weights"])
            eps = 1e-12
            entropy = -np.sum(weights * np.log(np.clip(weights, eps, 1.0)), axis=-1)
            entropy_mean = float(entropy.mean())
            effective_prototypes = float(np.exp(entropy_mean))
            top1 = weights.argmax(axis=-1).reshape(-1)
            counts = np.bincount(top1, minlength=weights.shape[-1]).astype(np.float64)
            freq = counts / max(1.0, counts.sum())
            top1_hhi = float(np.sum(freq ** 2))
            active_proto_frac = float(np.mean(freq > 0.0))

        rows.append(
            {
                "model": row.get("model"),
                "tune_family": row.get("tune_family"),
                "tune_id": row.get("tune_id"),
                "seed": int(row.get("seed")),
                "n_prototypes": int(row.get("n_prototypes")),
                "test_gains_mean": float(row.get("gains_mean")),
                "test_gains_cvar05": float(row.get("gains_cvar05")),
                "test_shortfall_prob": float(row.get("shortfall_prob")),
                "drift_l2_mean": np.nan if drift is None else float(np.linalg.norm(drift, axis=1).mean()),
                "drift_l2_max": np.nan if drift is None else float(np.linalg.norm(drift, axis=1).max()),
                "nearest_bank_distance_mean": nearest_mean,
                "nearest_bank_distance_max": nearest_max,
                "usage_entropy_mean": entropy_mean,
                "effective_prototypes": effective_prototypes,
                "top1_hhi": top1_hhi,
                "active_proto_frac": active_proto_frac,
                "artifact_dir": str(artifact_dir),
            }
        )
    return pd.DataFrame(rows)
