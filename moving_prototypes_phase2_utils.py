"""Phase 2 experiments for moving-prototype ProtoHedge.

The module enforces the paper's methodological separation:

* model and router design use ``analysis_train`` only;
* conformal/risk-control thresholds use ``calibration`` only;
* ``test`` is reserved for final evaluation;
* real-data windows are chronological and separated by an embargo; and
* all routing features marked deployable are observable at the episode start.

Every expensive runner checkpoints model artifacts and CSV outputs so notebook
execution can be resumed after a kernel restart.
"""

from __future__ import annotations

import copy
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from deephedging.base_torch import torchCast
from deephedging.conformal_protohedge_utils import (
    calibrate_policy_risk_control,
    chronological_date_splits,
    chronological_embargo_splits,
    conformal_quantile,
    episode_diagnostics,
    episode_metadata_from_features,
    evaluate_policy_risk_control,
    find_repo_root,
    online_residual_conformal,
    split_manifest,
    summarize_diagnostic_gains,
)
from deephedging.prototype_extraction_torch import (
    build_prototype_payload,
    save_prototype_payload,
    validate_prototype_payload,
)
from deephedging.real_data_analysis_torch import (
    ARTIFACT_META,
    ARTIFACT_STATE,
    artifact_is_valid,
    code_fingerprint,
    load_model_artifact,
    save_model_artifact,
    sha256_file,
    slugify_name,
)
from deephedging.panel_data_pipeline import (
    episode_metadata,
    load_episode_dataset,
)
from deephedging.real_data_sweep_torch import (
    MODEL_FEATURES,
    evaluate_gym,
    objective_cfg,
    proto_model_cfg,
    summarize_result,
    training_cfg,
    vanilla_model_cfg,
    world_cfg,
)
from deephedging.run_train_torch import run_experiment
from deephedging.world_torch import SimpleWorld_Spot_ATM


DEFAULT_INITIAL_FEATURES = [
    "start_ivol",
    "start_call_delta",
    "start_call_price_to_spot",
    "start_call_vega_to_spot",
    "trailing_return_20",
    "trailing_vol_20",
    "trailing_drawdown_60",
    "lag20_episode_ivol_change",
    "initial_proto_min_distance",
    "initial_weight_entropy",
    "initial_top2_margin",
    "initial_action_disagreement",
    "initial_state_feature_0",
    "initial_state_feature_1",
    "initial_state_feature_2",
]

DEFAULT_REAL_SPLIT_DATES = {
    "val": "2016-01-01",
    "analysis_train": "2019-01-01",
    "calibration": "2022-01-01",
    "test": "2025-01-01",
}


DEFAULT_PHASE2_VARIANTS = [
    {
        "name": "proto_static",
        "description": "Original fixed-prototype ProtoHedge control",
        "model": {
            "proto_variant": "standard",
            "learn_prototypes": False,
            "projection_mode": "learned",
        },
        "training": {},
    },
    {
        "name": "moving_joint",
        "description": "Anchored joint optimization with the learned projection",
        "baseline": "proto_static",
        "model": {
            "proto_variant": "standard",
            "learn_prototypes": True,
            "projection_mode": "learned",
        },
        "training": {},
    },
    {
        "name": "moving_strong_anchor",
        "description": "Conservative movement with a stronger anchor and smaller prototype LR",
        "baseline": "proto_static",
        "model": {
            "proto_variant": "standard",
            "learn_prototypes": True,
            "projection_mode": "learned",
        },
        "training": {
            "proto_anchor_weight": 1e-3,
            "prototype_lr_scale": 0.25,
        },
    },
]


def phase2_variant_specs(names=None):
    """Return independent copies of the preregistered mechanism variants."""
    specs = copy.deepcopy(DEFAULT_PHASE2_VARIANTS)
    if names is None:
        return specs
    wanted = list(names)
    lookup = {spec["name"]: spec for spec in specs}
    missing = sorted(set(wanted) - set(lookup))
    if missing:
        raise KeyError(f"Unknown Phase 2 variants: {missing}")
    return [lookup[name] for name in wanted]


def variant_baseline_map(specs=None):
    specs = phase2_variant_specs() if specs is None else list(specs)
    return {
        spec["name"]: spec.get("baseline", "proto_static")
        for spec in specs
        if bool(spec.get("model", {}).get("learn_prototypes", False))
    }


def phase2_smoke_specs(names=("proto_static", "moving_joint", "moving_strong_anchor")):
    """Short-run variants that exercise movement rather than remaining in warm-up."""
    specs = phase2_variant_specs(names)
    for spec in specs:
        training = spec.setdefault("training", {})
        if bool(spec.get("model", {}).get("learn_prototypes", False)):
            training["prototype_unfreeze_epoch"] = 1
            training["selection_min_epoch"] = 2
        if training.get("projection_freeze_epoch") is not None:
            training["projection_freeze_epoch"] = 2
        if training.get("alternating_start_epoch") is not None:
            training["alternating_start_epoch"] = 1
            training["alternating_prototype_epochs"] = 1
            training["alternating_base_epochs"] = 1
    return specs


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def _write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w") as handle:
        json.dump(_jsonable(payload), handle, indent=2)
    temporary.replace(path)


def _guard_config(payload, path):
    path = Path(path)
    normalized = _jsonable(payload)
    if path.exists():
        with open(path, "r") as handle:
            previous = json.load(handle)
        if previous != normalized:
            raise ValueError(
                f"Study configuration changed for {path.parent}. Use a new output_root "
                "rather than mixing incompatible runs."
            )
    else:
        _write_json(normalized, path)


def _atomic_csv(frame, path, dedupe=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    result = frame.copy()
    if dedupe and not result.empty:
        result = result.drop_duplicates(list(dedupe), keep="last")
    temporary = path.with_suffix(path.suffix + ".tmp")
    result.to_csv(temporary, index=False)
    temporary.replace(path)
    return result


def _read_csv(path):
    path = Path(path)
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _artifact_dir(output_root, seed, model_name):
    return (
        Path(output_root)
        / "model_artifacts"
        / f"seed_{int(seed)}"
        / "risk_cvar"
        / slugify_name(model_name)
    )


def _artifact_ready(path):
    return artifact_is_valid(path)


def _load_study_prototype_payload(path, expected_train_indices=None):
    with open(path, "rb") as handle:
        payload = pickle.load(handle)
    validate_prototype_payload(payload)
    if expected_train_indices is not None:
        if "source_episode_indices" not in payload:
            raise ValueError(f"Prototype payload {path} has no source training indices")
        observed = np.asarray(payload["source_episode_indices"], dtype=np.int64)
        expected = np.asarray(expected_train_indices, dtype=np.int64)
        if not np.array_equal(observed, expected):
            raise ValueError(
                f"Prototype payload {path} was not extracted from the current training partition"
            )
    return payload


SYNTHETIC_ARTIFACT_SCHEMA = "protohedge.synthetic_artifact.v1"


def _synthetic_artifact_ready(path):
    path = Path(path)
    metadata_path = path / ARTIFACT_META
    state_path = path / ARTIFACT_STATE
    if not metadata_path.exists() or not state_path.exists():
        return False
    try:
        with open(metadata_path) as handle:
            metadata = json.load(handle)
        return bool(
            metadata.get("artifact_schema") == SYNTHETIC_ARTIFACT_SCHEMA
            and metadata.get("code_sha256") == code_fingerprint()
            and metadata.get("state_sha256") == sha256_file(state_path)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _save_synthetic_artifact(path, gym, metadata):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state_path = path / ARTIFACT_STATE
    temporary = state_path.with_suffix(state_path.suffix + ".tmp")
    torch.save(
        {key: value.detach().cpu().clone() for key, value in gym.state_dict().items()},
        temporary,
    )
    temporary.replace(state_path)
    _write_json(
        {
            **metadata,
            "artifact_schema": SYNTHETIC_ARTIFACT_SCHEMA,
            "code_sha256": code_fingerprint(),
            "state_sha256": sha256_file(state_path),
        },
        path / ARTIFACT_META,
    )


def _history_trace(history):
    n_epochs = len(history.get("losses", {}).get("training", []))
    rows = []
    for epoch in range(n_epochs):
        row = {"epoch": int(epoch)}
        for section in ("losses", "diagnostics", "optimization"):
            for key, values in history.get(section, {}).items():
                if isinstance(values, list) and len(values) > epoch:
                    row[f"{section}_{key}"] = values[epoch]
        for key in ("learning_rate", "learning_rate_prototypes"):
            values = history.get(key, [])
            if len(values) > epoch:
                row[key] = values[epoch]
        row["selected"] = int(epoch) == int(history.get("best_epoch", -1))
        rows.append(row)
    return pd.DataFrame(rows)


def _base_training(seed, epochs, batch_size, unfreeze_epoch=5):
    config = training_cfg(
        epochs=int(epochs),
        lr=1e-3,
        batch_size=batch_size,
        epoch_refresh=max(1, min(10, int(epochs))),
        selection_metric="val_loss",
        selection_min_epoch=int(unfreeze_epoch) + 1,
        proto_anchor_weight=1e-4,
        proto_diversity_weight=1e-3,
        proto_l2_weight=1e-4,
        prototype_lr_scale=1.0,
        prototype_unfreeze_epoch=int(unfreeze_epoch),
    )
    config["seed"] = int(seed)
    return config


def _variant_training(spec, seed, epochs, batch_size):
    moving = bool(spec.get("model", {}).get("learn_prototypes", False))
    unfreeze = 5 if moving else 0
    config = _base_training(seed, epochs, batch_size, unfreeze_epoch=unfreeze)
    if not moving:
        config.update(
            {
                "proto_anchor_weight": 0.0,
                "proto_diversity_weight": 0.0,
                "proto_l2_weight": 0.0,
                "prototype_lr_scale": 1.0,
                "prototype_unfreeze_epoch": 0,
                "selection_min_epoch": 1,
            }
        )
    overrides = copy.deepcopy(spec.get("training", {}))
    config.update(overrides)
    if moving:
        if "selection_min_epoch" not in overrides:
            config["selection_min_epoch"] = int(
                config.get("prototype_unfreeze_epoch", 0)
            ) + 1
    return config


def _prototype_metrics(agent):
    result = {
        "prototype_drift_l2_mean": np.nan,
        "prototype_drift_l2_max": np.nan,
        "prototype_pair_distance_mean": np.nan,
        "prototype_pair_distance_min": np.nan,
    }
    if not hasattr(agent, "prototypes"):
        return result
    prototypes = agent.prototypes.detach().cpu().numpy()
    if len(prototypes) >= 2:
        pair = np.linalg.norm(prototypes[:, None, :] - prototypes[None, :, :], axis=-1)
        triangle = pair[np.triu_indices(len(prototypes), k=1)]
        result["prototype_pair_distance_mean"] = float(triangle.mean())
        result["prototype_pair_distance_min"] = float(triangle.min())
    if hasattr(agent, "initial_prototypes"):
        initial = agent.initial_prototypes.detach().cpu().numpy()
        drift = np.linalg.norm(prototypes - initial, axis=1)
        result["prototype_drift_l2_mean"] = float(drift.mean())
        result["prototype_drift_l2_max"] = float(drift.max())
    return result


def _training_summary(history):
    return {
        "selected_epoch": int(history.get("best_epoch", -1)),
        "selected_score": float(history.get("best_score", np.nan)),
        "requested_epochs": int(history.get("requested_epochs", 0)),
        "completed_epochs": int(
            history.get(
                "completed_epochs",
                len(history.get("losses", {}).get("training", [])),
            )
        ),
        "stopped_early": bool(history.get("stopped_early", False)),
        "stop_epoch": history.get("stop_epoch"),
        "selected_prototype_drift_l2_mean": float(
            history.get("selected_prototype_drift_l2_mean", np.nan)
        ),
        "selected_projection_parameter_change_l2": float(
            history.get("selected_projection_parameter_change_l2", np.nan)
        ),
    }


def exante_episode_features(data_path, clean_spot_path, metadata):
    """Create episode-start covariates using information available at inception."""
    dataset = load_episode_dataset(data_path)
    source = pd.read_csv(clean_spot_path).copy()
    source["date"] = pd.to_datetime(source["date"])
    source = source.sort_values("date").reset_index(drop=True)
    source["source_block"] = (
        source["adjustment_factor"].ne(source["adjustment_factor"].shift())
        | (source["date"].diff().dt.days.fillna(1) > 4)
    ).cumsum()
    log_return = np.log1p(
        np.maximum(source["total_return"].to_numpy(dtype=float), -1.0 + 1e-12)
    )
    first_in_block = source["source_block"].ne(source["source_block"].shift())
    log_return[first_in_block.to_numpy()] = 0.0
    source["log_wealth"] = pd.Series(log_return).groupby(
        source["source_block"]
    ).cumsum()

    grouped = source.groupby("source_block", sort=False)
    source["trailing_return_20"] = grouped["log_wealth"].transform(
        lambda values: values - values.shift(20)
    )
    one_day_return = grouped["log_wealth"].diff()
    source["trailing_vol_20"] = one_day_return.groupby(source["source_block"]).transform(
        lambda values: values.rolling(20, min_periods=5).std()
    )
    source["total_return_wealth"] = np.exp(source["log_wealth"])
    rolling_peak = grouped["total_return_wealth"].transform(
        lambda values: values.rolling(60, min_periods=5).max()
    )
    source["trailing_drawdown_60"] = (
        source["total_return_wealth"] / rolling_peak - 1.0
    )
    episode = metadata[["episode_index", "source_start_row"]].copy()
    source_rows = episode["source_start_row"].to_numpy(dtype=int)
    history = source.iloc[source_rows][
        ["date", "trailing_return_20", "trailing_vol_20", "trailing_drawdown_60"]
    ].reset_index(drop=True)
    history = history.rename(columns={"date": "feature_start_date"})
    indices = episode["episode_index"].to_numpy(dtype=int)
    start_spot = np.asarray(dataset["spot"])[indices, 0]
    start_price = np.asarray(dataset["option_price"])[indices, 0]
    start_vega = np.asarray(dataset["option_vega"])[indices, 0]
    initial = pd.DataFrame(
        {
            "start_spot": start_spot,
            "start_call_price": start_price,
            "start_call_delta": np.asarray(dataset["option_delta"])[indices, 0],
            "start_call_vega": start_vega,
            "start_ivol": np.asarray(dataset["ivol"])[indices, 0],
            "start_call_price_to_spot": start_price / np.maximum(start_spot, 1e-12),
            "start_call_vega_to_spot": start_vega / np.maximum(start_spot, 1e-12),
        }
    )
    initial["lag20_episode_ivol_change"] = initial["start_ivol"] - initial[
        "start_ivol"
    ].shift(20)
    return pd.concat(
        [episode[["episode_index"]].reset_index(drop=True), history, initial], axis=1
    )


def _enrich_diagnostics(frame, exante):
    enriched = frame.merge(exante, on="episode_index", how="left", validate="many_to_one")
    if "start_date" in enriched:
        mismatch = pd.to_datetime(enriched["start_date"]) != pd.to_datetime(
            enriched["feature_start_date"]
        )
        if mismatch.any():
            raise ValueError("Episode diagnostics and ex-ante feature dates are misaligned")
    return enriched


def _model_configuration(spec, prototype_path):
    options = {
        "prototype_path": prototype_path,
        "weighted_similarity": False,
        "learn_distance_feature_weights": False,
        **copy.deepcopy(spec.get("model", {})),
    }
    return proto_model_cfg(**options)


def run_phase2_real_study(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_phase2_screen",
    tickers=("SPY",),
    seeds=(1234, 2025, 31415),
    variants=None,
    epochs=80,
    batch_size=64,
    n_prototypes=96,
    n_steps=20,
    max_gap_days=4,
    embargo=None,
    endpoint_fraction=1.0,
    split_fractions=None,
    split_start_dates=None,
    world_settings=None,
    prefix_steps=5,
    include_vanilla=True,
    prototype_source_root=None,
    initialization_source_root=None,
    require_static_control=True,
    score_splits=("train", "val", "analysis_train", "calibration", "test"),
    diagnostic_splits=("analysis_train", "calibration", "test"),
):
    """Run a checkpointed chronological mechanism study on real data."""
    repo_root = find_repo_root(repo_root)
    output_root = (repo_root / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    if prototype_source_root is not None:
        prototype_source_root = Path(prototype_source_root)
        if not prototype_source_root.is_absolute():
            prototype_source_root = repo_root / prototype_source_root
        prototype_source_root = prototype_source_root.resolve()
    if initialization_source_root is not None:
        initialization_source_root = Path(initialization_source_root)
        if not initialization_source_root.is_absolute():
            initialization_source_root = repo_root / initialization_source_root
        initialization_source_root = initialization_source_root.resolve()
    specs = phase2_variant_specs() if variants is None else copy.deepcopy(list(variants))
    names = [spec["name"] for spec in specs]
    if len(names) != len(set(names)):
        raise ValueError("Variant names must be unique")
    if bool(require_static_control) and "proto_static" not in names:
        raise ValueError("Every Phase 2 study must include the proto_static control")
    embargo = int(n_steps) if embargo is None else int(embargo)
    world_settings = copy.deepcopy(world_settings or {})
    score_splits = tuple(score_splits)
    diagnostic_splits = tuple(diagnostic_splits)
    unknown_splits = (set(score_splits) | set(diagnostic_splits)) - {
        "train",
        "val",
        "analysis_train",
        "calibration",
        "test",
    }
    if unknown_splits:
        raise ValueError(f"Unknown requested splits: {sorted(unknown_splits)}")
    split_fractions = split_fractions or {
        "train": 0.50,
        "val": 0.10,
        "analysis_train": 0.10,
        "calibration": 0.15,
        "test": 0.15,
    }
    use_calendar_splits = split_start_dates is not False and float(endpoint_fraction) == 1.0
    split_start_dates = (
        copy.deepcopy(DEFAULT_REAL_SPLIT_DATES)
        if split_start_dates is None and use_calendar_splits
        else split_start_dates
    )
    study_config = {
        "tickers": [str(ticker).upper() for ticker in tickers],
        "seeds": [int(seed) for seed in seeds],
        "variants": specs,
        "epochs": int(epochs),
        "batch_size": batch_size,
        "n_prototypes": int(n_prototypes),
        "n_steps": int(n_steps),
        "max_gap_days": int(max_gap_days),
        "embargo": int(embargo),
        "endpoint_fraction": float(endpoint_fraction),
        "split_fractions": split_fractions,
        "split_start_dates": split_start_dates,
        "world_settings": world_settings,
        "prefix_steps": int(prefix_steps),
        "include_vanilla": bool(include_vanilla),
        "prototype_source_root": (
            None if prototype_source_root is None else str(prototype_source_root)
        ),
        "initialization_source_root": (
            None
            if initialization_source_root is None
            else str(initialization_source_root)
        ),
        "require_static_control": bool(require_static_control),
        "score_splits": list(score_splits),
        "diagnostic_splits": list(diagnostic_splits),
        "code_sha256": code_fingerprint(),
        "dataset_sha256": {
            str(ticker).upper(): sha256_file(
                repo_root
                / "Data"
                / "CORRECTED_PANEL"
                / "episodes"
                / f"{str(ticker).upper()}_contract_episodes_v3.npz"
            )
            for ticker in tickers
        },
        "clean_spot_sha256": {
            str(ticker).upper(): sha256_file(
                repo_root
                / "Data"
                / "CORRECTED_PANEL"
                / "clean_spot"
                / f"{str(ticker).upper()}_clean_spot_v3.csv"
            )
            for ticker in tickers
        },
    }
    _guard_config(study_config, output_root / "study_config.json")
    result_path = output_root / "model_results.csv"
    existing_results = _read_csv(result_path)

    for ticker_value in tickers:
        ticker = str(ticker_value).upper()
        data_path = (
            repo_root
            / "Data"
            / "CORRECTED_PANEL"
            / "episodes"
            / f"{ticker}_contract_episodes_v3.npz"
        )
        clean_spot_path = (
            repo_root
            / "Data"
            / "CORRECTED_PANEL"
            / "clean_spot"
            / f"{ticker}_clean_spot_v3.csv"
        )
        if not data_path.exists() or not clean_spot_path.exists():
            raise FileNotFoundError(
                f"Missing corrected panel inputs for {ticker}; run the data-build cell first"
            )
        dataset = load_episode_dataset(data_path)
        metadata = episode_metadata(dataset)
        n_paths = int(len(dataset["spot"]))
        if len(metadata) != n_paths:
            raise ValueError(f"{ticker}: metadata has {len(metadata)} episodes, tensor has {n_paths}")
        endpoint = int(math.floor(len(metadata) * float(endpoint_fraction)))
        if endpoint < 100:
            raise ValueError("endpoint_fraction leaves too few episodes")
        active_metadata = metadata.iloc[:endpoint].copy()
        if split_start_dates:
            splits = chronological_date_splits(active_metadata, split_start_dates)
        else:
            splits = chronological_embargo_splits(
                active_metadata, fractions=split_fractions, embargo=embargo
            )
        manifest = split_manifest(metadata, splits)
        _atomic_csv(manifest, output_root / "splits" / f"{ticker}_splits.csv")
        exante = exante_episode_features(data_path, clean_spot_path, metadata)

        for seed_value in seeds:
            seed = int(seed_value)
            print(f"\n===== Phase 2 real study: {ticker}, seed={seed} =====")
            evaluation_world = {
                "seed": seed,
                "normalize": True,
                "include_premium": True,
                "position_bounds": False,
                **world_settings,
            }
            train_world = world_cfg(
                data_path=data_path,
                indices=splits["train"],
                val_indices=splits["val"],
                **evaluation_world,
            )
            vanilla_name = f"{ticker}_vanilla"
            vanilla_artifact = _artifact_dir(output_root, seed, vanilla_name)
            local_prototype_path = (
                output_root
                / "prototypes"
                / f"{ticker}_seed_{seed}_k_{int(n_prototypes)}.pkl"
            )
            external_prototype_path = (
                None
                if prototype_source_root is None
                else prototype_source_root
                / "prototypes"
                / f"{ticker}_seed_{seed}_k_{int(n_prototypes)}.pkl"
            )
            if external_prototype_path is not None and external_prototype_path.exists():
                prototype_path = external_prototype_path
                prototype_source_label = "external_chronological_train_vanilla"
            else:
                prototype_path = local_prototype_path
                prototype_source_label = "chronological_train_vanilla"

            # A hidden vanilla model is needed only when this run must create its
            # own training-only prototype payload. Structural extensions can
            # otherwise reuse the exact payload from the frozen comparison.
            needs_vanilla_source = not prototype_path.exists()
            needs_vanilla_model = bool(include_vanilla) or needs_vanilla_source
            vanilla_result = None
            if needs_vanilla_model and not _artifact_ready(vanilla_artifact):
                print("Training vanilla feature-source/reference model...")
                vanilla_training = training_cfg(
                    epochs=int(epochs),
                    lr=1e-3,
                    batch_size=batch_size,
                    epoch_refresh=max(1, min(10, int(epochs))),
                    selection_metric="val_loss",
                    selection_min_epoch=1,
                )
                vanilla_training["seed"] = seed
                vanilla_result = run_experiment(
                    override_world=train_world,
                    override_model=vanilla_model_cfg(),
                    override_objective=objective_cfg("cvar"),
                    override_training=vanilla_training,
                )
                save_model_artifact(
                    result=vanilla_result,
                    artifact_root=output_root / "model_artifacts",
                    model_name=vanilla_name,
                    seed=seed,
                    risk_measure="cvar",
                    split_indices=splits,
                    data_path=str(data_path),
                    world_kwargs=evaluation_world,
                    model_family="vanilla",
                )
                _atomic_csv(
                    _history_trace(vanilla_result["history"]),
                    vanilla_artifact / "training_trace.csv",
                )

            if not prototype_path.exists():
                print("Extracting prototypes from the chronological training partition only...")
                if vanilla_result is not None:
                    prototype_world = vanilla_result["world"]
                    prototype_result = vanilla_result["training_result"]
                else:
                    vanilla_bundle = load_model_artifact(vanilla_artifact)
                    prototype_world, prototype_result, _ = evaluate_gym(
                        vanilla_bundle["gym"],
                        data_path=str(data_path),
                        indices=splits["train"],
                        label=f"{ticker} vanilla prototype source",
                        world_kwargs=evaluation_world,
                    )
                payload = build_prototype_payload(
                    world=prototype_world,
                    result=prototype_result,
                    n_prototypes=int(n_prototypes),
                    feature_names=MODEL_FEATURES,
                    random_state=seed,
                    max_points=50000,
                )
                save_prototype_payload(payload, prototype_path)
            prototype_payload = _load_study_prototype_payload(
                prototype_path,
                expected_train_indices=splits["train"],
            )

            run_specs = list(specs)
            if include_vanilla:
                run_specs = [
                    {
                        "name": "vanilla",
                        "description": "Vanilla deep-hedging reference",
                        "model": {},
                        "training": {},
                    }
                ] + run_specs

            for spec in run_specs:
                model_label = spec["name"]
                model_name = f"{ticker}_{model_label}_k{int(n_prototypes)}"
                artifact = vanilla_artifact if model_label == "vanilla" else _artifact_dir(
                    output_root, seed, model_name
                )
                trained_result = vanilla_result if model_label == "vanilla" else None
                artifact_rebuilt = model_label == "vanilla" and vanilla_result is not None
                if model_label != "vanilla" and not _artifact_ready(artifact):
                    print(f"Training {model_label}...")
                    initialization_state_path = None
                    initial_state_dict = None
                    initialize_from = spec.get("initialize_from")
                    if initialize_from is not None:
                        if initialization_source_root is None:
                            raise ValueError(
                                f"{model_label} requires initialization_source_root"
                            )
                        source_model_name = (
                            f"{ticker}_{str(initialize_from)}_k{int(n_prototypes)}"
                        )
                        source_artifact = _artifact_dir(
                            initialization_source_root,
                            seed,
                            source_model_name,
                        )
                        if not _artifact_ready(source_artifact):
                            raise RuntimeError(
                                "Matched initialization artifact is missing or stale: "
                                f"{source_artifact}"
                            )
                        initialization_state_path = source_artifact / ARTIFACT_STATE
                        source_bundle = load_model_artifact(source_artifact)
                        source_indices = source_bundle["metadata"].get(
                            "split_indices", {}
                        )
                        if source_indices != {
                            name: [int(index) for index in values]
                            for name, values in splits.items()
                        }:
                            raise ValueError(
                                f"{source_artifact} uses different chronological splits"
                            )
                        initial_state_dict = torch.load(
                            initialization_state_path,
                            map_location="cpu",
                            weights_only=True,
                        )
                    trained_result = run_experiment(
                        override_world=train_world,
                        override_model=_model_configuration(spec, prototype_path),
                        override_objective=objective_cfg("cvar"),
                        override_training=_variant_training(spec, seed, epochs, batch_size),
                        initial_state_dict=initial_state_dict,
                    )
                    artifact_rebuilt = True
                    save_model_artifact(
                        result=trained_result,
                        artifact_root=output_root / "model_artifacts",
                        model_name=model_name,
                        seed=seed,
                        risk_measure="cvar",
                        split_indices=splits,
                        data_path=str(data_path),
                        world_kwargs=evaluation_world,
                        model_family="proto",
                        prototype_source=prototype_source_label,
                        n_prototypes=int(n_prototypes),
                        weighted_similarity=False,
                        learn_distance_feature_weights=False,
                        initialization_state_path=initialization_state_path,
                    )
                    _atomic_csv(
                        _history_trace(trained_result["history"]),
                        artifact / "training_trace.csv",
                    )
                elif trained_result is None:
                    print(f"Reusing {model_label} artifact.")

                if trained_result is not None:
                    gym = trained_result["gym"]
                    history_summary = _training_summary(trained_result["history"])
                else:
                    bundle = load_model_artifact(artifact)
                    gym = bundle["gym"]
                    metadata_history = bundle["metadata"].get("history", {})
                    history_summary = {
                        "selected_epoch": metadata_history.get("best_epoch", np.nan),
                        "selected_score": metadata_history.get("best_score", np.nan),
                        "requested_epochs": metadata_history.get(
                            "requested_epochs", np.nan
                        ),
                        "completed_epochs": metadata_history.get(
                            "completed_epochs", np.nan
                        ),
                        "stopped_early": metadata_history.get(
                            "stopped_early", False
                        ),
                        "stop_epoch": metadata_history.get("stop_epoch", np.nan),
                        "selected_prototype_drift_l2_mean": metadata_history.get(
                            "selected_prototype_drift_l2_mean", np.nan
                        ),
                        "selected_projection_parameter_change_l2": metadata_history.get(
                            "selected_projection_parameter_change_l2", np.nan
                        ),
                    }
                geometry = _prototype_metrics(gym.agent)

                for split_name, indices in splits.items():
                    if split_name not in score_splits and split_name not in diagnostic_splits:
                        continue
                    run_key = f"{ticker}|{seed}|{model_label}|{split_name}"
                    already_scored = bool(
                        not artifact_rebuilt
                        and
                        not existing_results.empty
                        and "run_key" in existing_results
                        and (existing_results["run_key"] == run_key).any()
                    )
                    diagnostic_path = artifact / f"{split_name}_diagnostics.csv"
                    needs_diagnostics = (
                        split_name in diagnostic_splits
                        and (artifact_rebuilt or not diagnostic_path.exists())
                    )
                    if already_scored and not needs_diagnostics:
                        continue
                    world, evaluation, metrics = evaluate_gym(
                        gym,
                        data_path=str(data_path),
                        indices=indices,
                        label=f"{ticker} {model_label} {split_name}",
                        world_kwargs=evaluation_world,
                    )
                    if not already_scored and split_name in score_splits:
                        row = pd.DataFrame(
                            [
                                {
                                    "run_key": run_key,
                                    "ticker": ticker,
                                    "seed": seed,
                                    "model": model_label,
                                    "split": split_name,
                                    "artifact_dir": str(artifact),
                                    "description": spec.get("description", ""),
                                    **history_summary,
                                    **geometry,
                                    **metrics,
                                }
                            ]
                        )
                        existing_results = pd.concat(
                            [existing_results, row], ignore_index=True
                        )
                        existing_results = _atomic_csv(
                            existing_results, result_path, dedupe=["run_key"]
                        )
                    if needs_diagnostics:
                        diagnostics = episode_diagnostics(
                            gym=gym,
                            world=world,
                            result=evaluation,
                            model=model_label,
                            split=split_name,
                            seed=seed,
                            ticker=ticker,
                            episode_indices=indices,
                            episode_metadata=manifest,
                            prototype_payload=(
                                prototype_payload if model_label != "vanilla" else None
                            ),
                            prefix_steps=prefix_steps,
                        )
                        _atomic_csv(
                            _enrich_diagnostics(diagnostics, exante), diagnostic_path
                        )

    diagnostic_files = sorted(output_root.glob("model_artifacts/**/*_diagnostics.csv"))
    diagnostics = (
        pd.concat([pd.read_csv(path) for path in diagnostic_files], ignore_index=True)
        if diagnostic_files
        else pd.DataFrame()
    )
    if not diagnostics.empty:
        diagnostics = _atomic_csv(
            diagnostics,
            output_root / "episode_diagnostics.csv",
            dedupe=["ticker", "seed", "model", "split", "episode_index"],
        )
    return _read_csv(result_path), diagnostics


def select_confirmation_variants(
    results, top_n=2, split="analysis_train", baseline_map=None
):
    """Select candidates without inspecting calibration or test outcomes."""
    frame = results[results["split"].eq(split)].copy()
    keys = ["ticker", "seed"]
    baseline_map = baseline_map or variant_baseline_map()
    candidate_parts = []
    for candidate, baseline_name in baseline_map.items():
        candidate_rows = frame[frame["model"].eq(candidate)].copy()
        baseline = frame[frame["model"].eq(baseline_name)][
            keys + ["gains_mean", "gains_cvar05", "shortfall_prob"]
        ].rename(
            columns={
                "gains_mean": "static_mean",
                "gains_cvar05": "static_cvar05",
                "shortfall_prob": "static_shortfall",
            }
        )
        if candidate_rows.empty or baseline.empty:
            continue
        candidate_rows["baseline"] = baseline_name
        candidate_parts.append(candidate_rows.merge(baseline, on=keys, validate="one_to_one"))
    candidates = (
        pd.concat(candidate_parts, ignore_index=True) if candidate_parts else pd.DataFrame()
    )
    if candidates.empty:
        raise ValueError("No moving candidates had a complete matched static baseline")
    candidates["mean_gap"] = candidates["gains_mean"] - candidates["static_mean"]
    candidates["cvar05_gap"] = candidates["gains_cvar05"] - candidates["static_cvar05"]
    candidates["shortfall_gap"] = (
        candidates["shortfall_prob"] - candidates["static_shortfall"]
    )
    original_static = frame[frame["model"].eq("proto_static")][
        keys + ["gains_mean", "gains_cvar05", "shortfall_prob"]
    ].rename(
        columns={
            "gains_mean": "benchmark_mean",
            "gains_cvar05": "benchmark_cvar05",
            "shortfall_prob": "benchmark_shortfall",
        }
    )
    candidates = candidates.merge(original_static, on=keys, validate="many_to_one")
    candidates["benchmark_mean_gap"] = (
        candidates["gains_mean"] - candidates["benchmark_mean"]
    )
    candidates["benchmark_cvar05_gap"] = (
        candidates["gains_cvar05"] - candidates["benchmark_cvar05"]
    )
    candidates["benchmark_shortfall_gap"] = (
        candidates["shortfall_prob"] - candidates["benchmark_shortfall"]
    )
    summary = (
        candidates.groupby(["model", "baseline"], as_index=False)
        .agg(
            n_groups=("cvar05_gap", "size"),
            mean_gap=("mean_gap", "mean"),
            cvar05_gap=("cvar05_gap", "mean"),
            shortfall_gap=("shortfall_gap", "mean"),
            cvar05_win_rate=("cvar05_gap", lambda values: float(np.mean(values > 0.0))),
            benchmark_mean_gap=("benchmark_mean_gap", "mean"),
            benchmark_cvar05_gap=("benchmark_cvar05_gap", "mean"),
            benchmark_shortfall_gap=("benchmark_shortfall_gap", "mean"),
            benchmark_cvar05_win_rate=(
                "benchmark_cvar05_gap", lambda values: float(np.mean(values > 0.0))
            ),
            drift=("prototype_drift_l2_mean", "mean"),
        )
        .sort_values(
            ["cvar05_gap", "mean_gap", "shortfall_gap"],
            ascending=[False, False, True],
        )
        .reset_index(drop=True)
    )
    selected_names = summary.head(int(top_n))["model"].tolist()
    required = ["proto_static"]
    for name in selected_names:
        baseline = baseline_map.get(name, "proto_static")
        lineage = []
        while baseline not in lineage and baseline != "proto_static":
            lineage.append(baseline)
            baseline = baseline_map.get(baseline, "proto_static")
        for ancestor in reversed(lineage):
            if ancestor not in required:
                required.append(ancestor)
        if name not in required:
            required.append(name)
    selected_specs = phase2_variant_specs(required)
    return summary, selected_specs


def available_initial_features(frame, requested=None):
    requested = list(requested or DEFAULT_INITIAL_FEATURES)
    features = []
    for name in requested:
        if name in frame and pd.to_numeric(frame[name], errors="coerce").notna().any():
            features.append(name)
    if not features:
        raise ValueError("No deployable episode-start features are available")
    return features


def _paired_regret_frame(group, candidate, split, baseline="proto_static"):
    selected = group[group["split"].eq(split)].copy()
    keys = [
        column
        for column in (
            "ticker",
            "scenario",
            "environment",
            "seed",
            "episode_index",
            "start_date",
            "end_date",
        )
        if column in selected
    ]
    candidate_rows = selected[selected["model"].eq(candidate)].copy()
    static_rows = selected[selected["model"].eq(baseline)][
        keys + ["gains", "loss"]
    ].rename(columns={"gains": "proto_static_gains", "loss": "proto_static_loss"})
    candidate_rows = candidate_rows.rename(
        columns={"gains": "proto_moving_gains", "loss": "proto_moving_loss"}
    )
    merged = candidate_rows.merge(static_rows, on=keys, validate="one_to_one")
    merged["regret"] = merged["proto_static_gains"] - merged["proto_moving_gains"]
    return merged


def _numeric_matrix(frame, features):
    return frame[list(features)].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def _router_score_models(analysis, calibration, test, features, random_state):
    x_analysis = _numeric_matrix(analysis, features)
    x_calibration = _numeric_matrix(calibration, features)
    x_test = _numeric_matrix(test, features)
    y_regret = analysis["regret"].to_numpy(dtype=float)
    y_bad = (y_regret > 0.0).astype(int)
    outputs = {}

    regressor = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=400,
                    min_samples_leaf=10,
                    max_features=0.8,
                    random_state=int(random_state),
                    n_jobs=-1,
                ),
            ),
        ]
    ).fit(x_analysis, y_regret)
    outputs["rf_regret"] = {
        "analysis": regressor.predict(x_analysis),
        "calibration": regressor.predict(x_calibration),
        "test": regressor.predict(x_test),
        "model": regressor,
    }

    if len(np.unique(y_bad)) >= 2:
        logistic = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=2000,
                        random_state=int(random_state),
                    ),
                ),
            ]
        ).fit(x_analysis, y_bad)
        forest = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=10,
                        max_features=0.8,
                        class_weight="balanced_subsample",
                        random_state=int(random_state),
                        n_jobs=-1,
                    ),
                ),
            ]
        ).fit(x_analysis, y_bad)
        for name, model in (("logistic_bad", logistic), ("rf_bad", forest)):
            outputs[name] = {
                "analysis": model.predict_proba(x_analysis)[:, 1],
                "calibration": model.predict_proba(x_calibration)[:, 1],
                "test": model.predict_proba(x_test)[:, 1],
                "model": model,
            }

    baseline_specs = {
        "distance_only": ("initial_proto_min_distance", 1.0),
        "entropy_only": ("initial_weight_entropy", 1.0),
        "margin_only": ("initial_top2_margin", -1.0),
    }
    for name, (column, direction) in baseline_specs.items():
        if column not in analysis:
            continue
        outputs[name] = {
            "analysis": direction * analysis[column].to_numpy(dtype=float),
            "calibration": direction * calibration[column].to_numpy(dtype=float),
            "test": direction * test[column].to_numpy(dtype=float),
            "model": None,
        }
    return outputs


def _safe_auc(y_true, scores):
    y_true = np.asarray(y_true, dtype=int)
    return (
        float(roc_auc_score(y_true, scores))
        if len(np.unique(y_true)) >= 2
        else np.nan
    )


def run_regret_aware_routing(
    diagnostics,
    *,
    candidates=None,
    features=None,
    risk_levels=(0.05, 0.10, 0.20),
    underperformance_tolerance=0.0,
    primary_score="rf_regret",
    baseline_map=None,
    output_path=None,
):
    """Learn a deployable regret score, then calibrate a finite-sample router.

    Score models are fit on ``analysis_train``. CRC thresholds are selected on
    ``calibration``. Test outcomes are read only after both operations.
    """
    context_columns = [
        column for column in ("ticker", "scenario", "seed") if column in diagnostics
    ]
    baseline_map = baseline_map or variant_baseline_map()
    candidate_names = list(
        candidates
        or sorted(
            set(diagnostics["model"]).intersection(baseline_map)
        )
    )
    rows = []
    for key, group in diagnostics.groupby(context_columns, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        context = dict(zip(context_columns, values))
        for candidate in candidate_names:
            if candidate not in set(group["model"]):
                continue
            baseline = baseline_map.get(candidate, "proto_static")
            analysis = _paired_regret_frame(
                group, candidate, "analysis_train", baseline=baseline
            )
            calibration = _paired_regret_frame(
                group, candidate, "calibration", baseline=baseline
            )
            test = _paired_regret_frame(group, candidate, "test", baseline=baseline)
            calibration = _nonoverlapping_rows(calibration)
            test = _nonoverlapping_rows(test)
            if min(len(analysis), len(calibration), len(test)) < 10:
                continue
            used_features = available_initial_features(analysis, features)
            score_models = _router_score_models(
                analysis,
                calibration,
                test,
                used_features,
                random_state=int(context.get("seed", 0)),
            )
            for score_name, score_data in score_models.items():
                calibration_scored = calibration.copy()
                test_scored = test.copy()
                calibration_scored["routing_score"] = score_data["calibration"]
                test_scored["routing_score"] = score_data["test"]
                y_bad_test = (
                    test_scored["regret"].to_numpy(dtype=float)
                    > float(underperformance_tolerance)
                ).astype(int)
                predictive_auc = _safe_auc(y_bad_test, score_data["test"])
                probability_score = score_name in {"logistic_bad", "rf_bad"}
                predictive_brier = (
                    float(brier_score_loss(y_bad_test, score_data["test"]))
                    if probability_score
                    else np.nan
                )
                for risk_level in risk_levels:
                    calibrated = calibrate_policy_risk_control(
                        calibration_scored,
                        risk_level=float(risk_level),
                        underperformance_tolerance=underperformance_tolerance,
                    )
                    evaluated = evaluate_policy_risk_control(
                        test_scored,
                        routing_threshold=calibrated["routing_threshold"],
                        underperformance_tolerance=underperformance_tolerance,
                    )
                    rows.append(
                        {
                            **context,
                            "candidate": candidate,
                            "baseline": baseline,
                            "router_method": score_name,
                            "primary_router": score_name == primary_score,
                            "risk_level": float(risk_level),
                            "underperformance_tolerance": float(
                                underperformance_tolerance
                            ),
                            "n_features": len(used_features),
                            "features": "|".join(used_features),
                            "test_bad_moving_auc": predictive_auc,
                            "test_bad_moving_brier": predictive_brier,
                            **calibrated,
                            **evaluated,
                        }
                    )

            if "rf_regret" in score_models:
                predictions = score_models["rf_regret"]
                one_sided_scores = (
                    calibration["regret"].to_numpy(dtype=float)
                    - predictions["calibration"]
                )
                for risk_level in risk_levels:
                    qhat = conformal_quantile(one_sided_scores, float(risk_level))
                    upper_regret = predictions["test"] + qhat
                    test_scored = test.copy()
                    test_scored["routing_score"] = upper_regret
                    evaluated = evaluate_policy_risk_control(
                        test_scored,
                        routing_threshold=float(underperformance_tolerance),
                        underperformance_tolerance=underperformance_tolerance,
                    )
                    rows.append(
                        {
                            **context,
                            "candidate": candidate,
                            "baseline": baseline,
                            "router_method": "conformal_regret_upper",
                            "primary_router": False,
                            "risk_level": float(risk_level),
                            "underperformance_tolerance": float(
                                underperformance_tolerance
                            ),
                            "n_features": len(used_features),
                            "features": "|".join(used_features),
                            "regret_upper_qhat": float(qhat),
                            "calibration_authorization_rate": float(
                                np.mean(predictions["calibration"] + qhat <= underperformance_tolerance)
                            ),
                            "test_bad_moving_auc": _safe_auc(
                                (test["regret"].to_numpy(dtype=float) > underperformance_tolerance),
                                predictions["test"],
                            ),
                            "test_bad_moving_brier": np.nan,
                            **evaluated,
                        }
                    )
    result = pd.DataFrame(rows)
    if output_path is not None and not result.empty:
        _atomic_csv(result, output_path)
    return result


def _nonoverlapping_rows(frame):
    if not {"start_date", "end_date"}.issubset(frame.columns):
        return frame.copy()
    ordered = frame.assign(
        _start=pd.to_datetime(frame["start_date"]),
        _end=pd.to_datetime(frame["end_date"]),
    ).sort_values(["_start", "_end"])
    selected = []
    prior_end = None
    for index, row in ordered.iterrows():
        if prior_end is None or row["_start"] > prior_end:
            selected.append(index)
            prior_end = row["_end"]
    return frame.loc[selected].copy()


def _regime_labels(reference, target, source, labels):
    values = pd.to_numeric(reference[source], errors="coerce").dropna().to_numpy(dtype=float)
    target_values = pd.to_numeric(target[source], errors="coerce")
    if len(values) < 3:
        return pd.Series("all", index=target.index, dtype="object")
    cuts = np.quantile(values, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
    cuts[0], cuts[-1] = -np.inf, np.inf
    if len(np.unique(cuts)) < 4:
        return pd.Series("all", index=target.index, dtype="object")
    return pd.cut(target_values, bins=cuts, labels=labels, include_lowest=True).astype(str)


def assign_exante_regimes(reference, target):
    """Assign regimes using cut points learned before conformal calibration."""
    output = target.copy()
    specs = {
        "start_ivol": ("start_ivol_regime", ["low", "mid", "high"]),
        "trailing_vol_20": ("trailing_vol_regime", ["low", "mid", "high"]),
        "start_call_delta": ("start_delta_regime", ["low", "mid", "high"]),
    }
    for source, (destination, labels) in specs.items():
        if source in reference and source in target:
            output[destination] = _regime_labels(reference, target, source, labels)
    return output


def _loss_point_model(random_state):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=400,
                    min_samples_leaf=10,
                    max_features=0.8,
                    random_state=int(random_state),
                    n_jobs=-1,
                ),
            ),
        ]
    )


def run_exante_mondrian_conformal(
    diagnostics,
    *,
    models=None,
    features=None,
    alpha=0.10,
    min_group_calibration=20,
    calibration_sampling="nonoverlap",
    output_dir=None,
):
    """Compare marginal and ex-ante group-conditional residual intervals."""
    context_columns = [
        column for column in ("ticker", "scenario", "seed", "model") if column in diagnostics
    ]
    rows = []
    selected_models = set(models or diagnostics["model"].unique())
    for key, group in diagnostics.groupby(context_columns, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        context = dict(zip(context_columns, values))
        if context.get("model") not in selected_models:
            continue
        analysis = group[group["split"].eq("analysis_train")].copy()
        calibration = group[group["split"].eq("calibration")].copy()
        test = group[group["split"].eq("test")].copy()
        if calibration_sampling == "nonoverlap":
            calibration = _nonoverlapping_rows(calibration)
            test = _nonoverlapping_rows(test)
        elif calibration_sampling != "all":
            raise ValueError("calibration_sampling must be all or nonoverlap")
        if min(len(analysis), len(calibration), len(test)) < 10:
            continue
        used_features = available_initial_features(analysis, features)
        model = _loss_point_model(int(context.get("seed", 0))).fit(
            _numeric_matrix(analysis, used_features), analysis["loss"].to_numpy(dtype=float)
        )
        calibration_prediction = model.predict(_numeric_matrix(calibration, used_features))
        test_prediction = model.predict(_numeric_matrix(test, used_features))
        calibration_scores = np.abs(
            calibration["loss"].to_numpy(dtype=float) - calibration_prediction
        )
        pooled_qhat = conformal_quantile(calibration_scores, float(alpha))
        calibration_regimes = assign_exante_regimes(analysis, calibration)
        test_regimes = assign_exante_regimes(analysis, test)
        regime_columns = [
            column for column in test_regimes if column.endswith("_regime")
        ]
        if not regime_columns:
            regime_columns = ["all_regime"]
            calibration_regimes["all_regime"] = "all"
            test_regimes["all_regime"] = "all"

        y_test = test["loss"].to_numpy(dtype=float)
        for regime_column in regime_columns:
            for method in ("marginal", "mondrian_exante"):
                for position, (_, test_row) in enumerate(test_regimes.iterrows()):
                    regime = test_row[regime_column]
                    qhat = pooled_qhat
                    n_group_calibration = len(calibration)
                    used_pooled_fallback = False
                    if method == "mondrian_exante":
                        mask = calibration_regimes[regime_column].eq(regime).to_numpy()
                        n_group_calibration = int(mask.sum())
                        if n_group_calibration >= int(min_group_calibration):
                            qhat = conformal_quantile(calibration_scores[mask], float(alpha))
                        else:
                            used_pooled_fallback = True
                    lower = test_prediction[position] - qhat
                    upper = test_prediction[position] + qhat
                    rows.append(
                        {
                            **context,
                            "episode_index": test_row.get("episode_index", position),
                            "method": method,
                            "alpha": float(alpha),
                            "nominal_coverage": 1.0 - float(alpha),
                            "calibration_sampling": calibration_sampling,
                            "regime_type": regime_column,
                            "regime": regime,
                            "n_calibration": len(calibration),
                            "n_group_calibration": n_group_calibration,
                            "pooled_fallback": used_pooled_fallback,
                            "y_true": y_test[position],
                            "prediction": test_prediction[position],
                            "lower": lower,
                            "upper": upper,
                            "width": upper - lower,
                            "covered": bool(lower <= y_test[position] <= upper),
                        }
                    )
    details = pd.DataFrame(rows)
    if details.empty:
        return {"details": details, "summary": pd.DataFrame()}
    summary = (
        details.groupby(
            context_columns
            + [
                "method",
                "alpha",
                "calibration_sampling",
                "regime_type",
                "regime",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            n=("covered", "size"),
            empirical_coverage=("covered", "mean"),
            mean_width=("width", "mean"),
            n_calibration=("n_calibration", "first"),
            n_group_calibration=("n_group_calibration", "first"),
            pooled_fallback=("pooled_fallback", "max"),
        )
    )
    summary["nominal_coverage"] = 1.0 - summary["alpha"]
    summary["coverage_gap"] = (
        summary["empirical_coverage"] - summary["nominal_coverage"]
    )
    if output_dir is not None:
        output_dir = Path(output_dir)
        _atomic_csv(details, output_dir / "exante_mondrian_details.csv")
        _atomic_csv(summary, output_dir / "exante_mondrian_summary.csv")
    return {"details": details, "summary": summary}


def run_temporal_conformal(
    diagnostics,
    *,
    models=None,
    features=None,
    alpha=0.10,
    rolling_window=250,
    decay=0.99,
    sampling="nonoverlap",
    output_path=None,
):
    """Evaluate fixed, rolling, and exponentially decayed residual conformal."""
    context_columns = [
        column for column in ("ticker", "scenario", "seed", "model") if column in diagnostics
    ]
    selected_models = set(models or diagnostics["model"].unique())
    frames = []
    for key, group in diagnostics.groupby(context_columns, dropna=False):
        values = key if isinstance(key, tuple) else (key,)
        context = dict(zip(context_columns, values))
        if context.get("model") not in selected_models:
            continue
        analysis = group[group["split"].eq("analysis_train")].copy()
        calibration = group[group["split"].eq("calibration")].copy()
        test = group[group["split"].eq("test")].copy()
        if sampling == "nonoverlap":
            calibration = _nonoverlapping_rows(calibration)
            test = _nonoverlapping_rows(test)
        elif sampling != "all":
            raise ValueError("sampling must be nonoverlap or all")
        if "start_date" in test:
            test = test.assign(_date=pd.to_datetime(test["start_date"])).sort_values("_date")
        if min(len(analysis), len(calibration), len(test)) < 10:
            continue
        used_features = available_initial_features(analysis, features)
        point_model = _loss_point_model(int(context.get("seed", 0))).fit(
            _numeric_matrix(analysis, used_features), analysis["loss"].to_numpy(dtype=float)
        )
        calibration_prediction = point_model.predict(_numeric_matrix(calibration, used_features))
        calibration_scores = np.abs(
            calibration["loss"].to_numpy(dtype=float) - calibration_prediction
        )
        test_prediction = point_model.predict(_numeric_matrix(test, used_features))
        for method in ("fixed", "rolling", "decay"):
            detail = online_residual_conformal(
                calibration_scores,
                test_prediction,
                test["loss"].to_numpy(dtype=float),
                alpha=float(alpha),
                method=method,
                rolling_window=int(rolling_window),
                decay=float(decay),
            )
            for column, value in context.items():
                detail[column] = value
            detail["candidate_features"] = "|".join(used_features)
            frames.append(detail)
    result = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if output_path is not None and not result.empty:
        _atomic_csv(result, output_path)
    return result


def _correlation(left, right):
    left = np.asarray(left, dtype=float).reshape(-1)
    right = np.asarray(right, dtype=float).reshape(-1)
    if len(left) < 2 or np.std(left) == 0.0 or np.std(right) == 0.0:
        return np.nan
    return float(np.corrcoef(left, right)[0, 1])


def _latent_prototypes(agent):
    with torch.no_grad():
        prototypes = agent.prototypes
        weights = agent.feature_weights.reshape(1, -1)
        return agent.pre_mlp(prototypes * weights).detach().cpu().numpy()


def _pairwise_vector(points):
    points = np.asarray(points, dtype=float)
    if len(points) < 2:
        return np.empty(0)
    distances = np.linalg.norm(points[:, None, :] - points[None, :, :], axis=-1)
    return distances[np.triu_indices(len(points), k=1)]


def _mean_js_divergence(left, right):
    left = np.clip(np.asarray(left, dtype=float), 1e-12, 1.0)
    right = np.clip(np.asarray(right, dtype=float), 1e-12, 1.0)
    midpoint = 0.5 * (left + right)
    values = 0.5 * np.sum(left * np.log(left / midpoint), axis=-1)
    values += 0.5 * np.sum(right * np.log(right / midpoint), axis=-1)
    return float(values.mean())


def run_identifiability_audit(
    results,
    *,
    split="test",
    candidates=None,
    baseline_map=None,
    output_path=None,
):
    """Measure geometry changes relative to actual policy changes."""
    selected = results[results["split"].eq(split)].copy()
    baseline_map = baseline_map or variant_baseline_map()
    candidate_names = list(
        candidates
        or sorted(set(selected["model"]).intersection(baseline_map))
    )
    rows = []
    for (ticker, seed), group in selected.groupby(["ticker", "seed"]):
        for candidate in candidate_names:
            candidate_rows = group[group["model"].eq(candidate)]
            if candidate_rows.empty:
                continue
            baseline = baseline_map.get(candidate, "proto_static")
            static_rows = group[group["model"].eq(baseline)]
            if static_rows.empty:
                continue
            static_bundle = load_model_artifact(static_rows.iloc[0]["artifact_dir"])
            metadata = static_bundle["metadata"]
            indices = np.asarray(metadata["split_indices"][split], dtype=np.int64)
            _, static_result, _ = evaluate_gym(
                static_bundle["gym"],
                data_path=metadata["data_path"],
                indices=indices,
                label=f"identifiability {baseline} {ticker} {seed}",
                world_kwargs=dict(metadata["world_kwargs"]),
            )
            static_features = static_result["agent_features"]
            with torch.no_grad():
                static_similarity = static_bundle["gym"].agent.compute_similarity(
                    static_features
                ).detach().cpu().numpy()
            static_raw = static_bundle["gym"].agent.prototypes.detach().cpu().numpy()
            static_latent = _latent_prototypes(static_bundle["gym"].agent)
            candidate_bundle = load_model_artifact(candidate_rows.iloc[0]["artifact_dir"])
            _, candidate_result, _ = evaluate_gym(
                candidate_bundle["gym"],
                data_path=metadata["data_path"],
                indices=indices,
                label=f"identifiability {candidate} {ticker} {seed}",
                world_kwargs=dict(metadata["world_kwargs"]),
            )
            with torch.no_grad():
                candidate_similarity = candidate_bundle["gym"].agent.compute_similarity(
                    static_features
                ).detach().cpu().numpy()
            candidate_raw = candidate_bundle["gym"].agent.prototypes.detach().cpu().numpy()
            candidate_latent = _latent_prototypes(candidate_bundle["gym"].agent)

            raw_cost = np.linalg.norm(
                static_raw[:, None, :] - candidate_raw[None, :, :], axis=-1
            )
            static_match, candidate_match = linear_sum_assignment(raw_cost)
            candidate_order = np.empty(len(static_match), dtype=int)
            candidate_order[static_match] = candidate_match
            aligned_candidate_similarity = candidate_similarity[..., candidate_order]
            latent_cost = np.linalg.norm(
                static_latent[:, None, :] - candidate_latent[None, :, :], axis=-1
            )
            latent_static_match, latent_candidate_match = linear_sum_assignment(latent_cost)
            latent_candidate_order = np.empty(len(latent_static_match), dtype=int)
            latent_candidate_order[latent_static_match] = latent_candidate_match
            static_actions = static_result["actions"].detach().cpu().numpy()
            candidate_actions = candidate_result["actions"].detach().cpu().numpy()
            static_deltas = static_result["deltas"].detach().cpu().numpy()
            candidate_deltas = candidate_result["deltas"].detach().cpu().numpy()
            action_scale = max(float(np.mean(np.abs(static_actions))), 1e-12)
            delta_scale = max(float(np.mean(np.abs(static_deltas))), 1e-12)
            trace_path = Path(candidate_rows.iloc[0]["artifact_dir"]) / "training_trace.csv"
            trace = _read_csv(trace_path)

            rows.append(
                {
                    "ticker": ticker,
                    "seed": int(seed),
                    "split": split,
                    "candidate": candidate,
                    "baseline": baseline,
                    "n_paths": int(len(candidate_actions)),
                    "action_correlation": _correlation(static_actions, candidate_actions),
                    "delta_correlation": _correlation(static_deltas, candidate_deltas),
                    "action_relative_mae": float(
                        np.mean(np.abs(candidate_actions - static_actions)) / action_scale
                    ),
                    "delta_relative_mae": float(
                        np.mean(np.abs(candidate_deltas - static_deltas)) / delta_scale
                    ),
                    "top1_assignment_agreement": float(
                        np.mean(
                            static_similarity.argmax(axis=-1)
                            == aligned_candidate_similarity.argmax(axis=-1)
                        )
                    ),
                    "similarity_js_divergence": _mean_js_divergence(
                        static_similarity, aligned_candidate_similarity
                    ),
                    "raw_hungarian_distance_mean": float(
                        raw_cost[static_match, candidate_match].mean()
                    ),
                    "latent_hungarian_distance_mean": float(
                        latent_cost[latent_static_match, latent_candidate_match].mean()
                    ),
                    "raw_pairwise_geometry_correlation": _correlation(
                        _pairwise_vector(static_raw),
                        _pairwise_vector(candidate_raw[candidate_order]),
                    ),
                    "latent_pairwise_geometry_correlation": _correlation(
                        _pairwise_vector(static_latent),
                        _pairwise_vector(candidate_latent[latent_candidate_order]),
                    ),
                    "mean_prototype_gradient_norm": (
                        float(trace["optimization_prototype_gradient_norm"].mean())
                        if "optimization_prototype_gradient_norm" in trace
                        else np.nan
                    ),
                    "mean_projection_gradient_norm": (
                        float(trace["optimization_projection_gradient_norm"].mean())
                        if "optimization_projection_gradient_norm" in trace
                        else np.nan
                    ),
                }
            )
    audit = pd.DataFrame(rows)
    if output_path is not None and not audit.empty:
        _atomic_csv(audit, output_path)
    return audit


def _synthetic_evaluate(gym, config, label):
    world = SimpleWorld_Spot_ATM(config)
    gym.eval()
    with torch.no_grad():
        result = gym.forward(torchCast(world.torch_data), training=False, return_paths=True)
    result = {
        key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
        for key, value in result.items()
    }
    for key in ("gains", "actions", "deltas"):
        if not np.isfinite(result[key].detach().cpu().numpy()).all():
            raise ValueError(f"{label}: non-finite {key}")
    return world, result, summarize_result(result, market=world.data.market)


def synthetic_environment_grid(
    train_scenario,
    steps=20,
    *,
    include_bound_shifts=False,
):
    """Predeclared environments for shift stress or matched retraining.

    Bound changes are omitted from evaluation-only stress tests because a
    prototype agent stores its training bounds internally. They are included
    only when this grid is used to retrain the policy under each condition.
    """
    if int(steps) < 2:
        raise ValueError("Synthetic stress tests require at least two decision steps")
    shift_step = max(1, min(int(steps) - 1, int(steps) // 2))
    if train_scenario == "black_scholes":
        environments = {
            "matched": {},
            "low_vol": {"rvol": 0.10, "ivol": 0.10},
            "high_vol": {"rvol": 0.40, "ivol": 0.40},
            "midpoint_vol_regime_shift": {
                "regime_shift_step": shift_step,
                "regime_shift_rvol": 0.45,
                "regime_shift_ivol": 0.45,
            },
            "zero_cost": {"cost_s": 0.0, "cost_v": 0.0, "cost_p": 0.0},
            "high_cost": {"cost_s": 0.001, "cost_v": 0.04, "cost_p": 0.001},
        }
        if include_bound_shifts:
            environments.update({
                "tight_trade_bounds": {
                    "lbnd_as": -1.0,
                    "ubnd_as": 1.0,
                    "lbnd_av": -1.0,
                    "ubnd_av": 1.0,
                },
                "wide_trade_bounds": {
                    "lbnd_as": -10.0,
                    "ubnd_as": 10.0,
                    "lbnd_av": -10.0,
                    "ubnd_av": 10.0,
                },
            })
        return environments
    if train_scenario == "stochastic_vol":
        environments = {
            "matched": {},
            "low_initial_vol": {"rvol": 0.10, "ivol": 0.10},
            "high_initial_vol": {"rvol": 0.40, "ivol": 0.40},
            "low_vol_of_vol": {"volvol_rvol": 0.15, "volvol_ivol": 0.15},
            "high_vol_of_vol": {"volvol_rvol": 0.9, "volvol_ivol": 0.9},
            "midpoint_vol_regime_shift": {
                "regime_shift_step": shift_step,
                "regime_shift_rvol": 0.45,
                "regime_shift_ivol": 0.45,
            },
            "weak_leverage": {"corr_vs": -0.2},
            "positive_drift": {"drift": 0.10},
            "high_cost": {"cost_s": 0.001, "cost_v": 0.04, "cost_p": 0.001},
        }
        if include_bound_shifts:
            environments.update({
                "tight_trade_bounds": {
                    "lbnd_as": -1.0,
                    "ubnd_as": 1.0,
                    "lbnd_av": -1.0,
                    "ubnd_av": 1.0,
                },
                "wide_trade_bounds": {
                    "lbnd_as": -10.0,
                    "ubnd_as": 10.0,
                    "lbnd_av": -10.0,
                    "ubnd_av": 10.0,
                },
            })
        return environments
    raise ValueError(f"Unknown synthetic train_scenario '{train_scenario}'")


def run_phase2_synthetic_study(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_phase2_synthetic",
    scenarios=("black_scholes", "stochastic_vol"),
    seeds=(1234, 2025, 31415),
    variants=None,
    epochs=80,
    train_samples=4000,
    val_samples=1200,
    analysis_samples=1500,
    calibration_samples=1500,
    test_samples=5000,
    steps=20,
    batch_size=128,
    n_prototypes=96,
    prefix_steps=5,
    scenario_training_overrides=None,
    evaluation_grids=None,
):
    """Train selected variants and evaluate matched plus shifted synthetic worlds."""
    repo_root = find_repo_root(repo_root)
    output_root = (repo_root / output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    specs = phase2_variant_specs() if variants is None else copy.deepcopy(list(variants))
    if "proto_static" not in {spec["name"] for spec in specs}:
        raise ValueError("Synthetic study requires proto_static")
    scenario_training_overrides = copy.deepcopy(scenario_training_overrides or {})
    evaluation_grids = copy.deepcopy(evaluation_grids)
    config_record = {
        "scenarios": list(scenarios),
        "seeds": [int(seed) for seed in seeds],
        "variants": specs,
        "epochs": int(epochs),
        "train_samples": int(train_samples),
        "val_samples": int(val_samples),
        "analysis_samples": int(analysis_samples),
        "calibration_samples": int(calibration_samples),
        "test_samples": int(test_samples),
        "steps": int(steps),
        "batch_size": batch_size,
        "n_prototypes": int(n_prototypes),
        "scenario_training_overrides": scenario_training_overrides,
        "evaluation_grids": evaluation_grids,
        "code_sha256": code_fingerprint(repo_root),
    }
    _guard_config(config_record, output_root / "study_config.json")
    all_diagnostics = []
    metric_rows = []

    scenario_base = {
        "black_scholes": {"black_scholes": True, "drift": 0.0},
        "stochastic_vol": {"black_scholes": False, "drift": 0.0},
    }
    for scenario in scenarios:
        if scenario not in scenario_base:
            raise ValueError(f"Unknown scenario '{scenario}'")
        training_environment = {
            **scenario_base[scenario],
            **scenario_training_overrides.get(scenario, {}),
        }
        environments = (
            copy.deepcopy(evaluation_grids.get(scenario, {}))
            if evaluation_grids is not None
            else synthetic_environment_grid(scenario, steps=steps)
        )
        if not environments:
            raise ValueError(f"No synthetic evaluation environments for {scenario}")
        for seed_value in seeds:
            seed = int(seed_value)
            print(f"\n===== Phase 2 synthetic study: {scenario}, seed={seed} =====")
            train_world = {
                "world_type": "synthetic",
                "samples": int(train_samples),
                "steps": int(steps),
                "seed": seed,
                **training_environment,
                "val_world": {"samples": int(val_samples), "seed": seed + 1001},
            }
            root = output_root / scenario / f"seed_{seed}"
            vanilla_artifact = root / "vanilla"
            vanilla_result = None
            if not _synthetic_artifact_ready(vanilla_artifact):
                vanilla_training = training_cfg(
                    epochs=int(epochs),
                    lr=1e-3,
                    batch_size=batch_size,
                    epoch_refresh=max(1, min(10, int(epochs))),
                    selection_metric="val_loss",
                    selection_min_epoch=1,
                )
                vanilla_training["seed"] = seed
                vanilla_result = run_experiment(
                    override_world=train_world,
                    override_model=vanilla_model_cfg(),
                    override_objective=objective_cfg("cvar"),
                    override_training=vanilla_training,
                )
                _save_synthetic_artifact(
                    vanilla_artifact,
                    vanilla_result["gym"],
                    {"config": vanilla_result["config"], "model_name": "vanilla"},
                )
            prototype_path = root / f"prototypes_k{int(n_prototypes)}.pkl"
            if not prototype_path.exists():
                if vanilla_result is None:
                    with open(vanilla_artifact / ARTIFACT_META) as handle:
                        vanilla_metadata = json.load(handle)
                    from deephedging.run_train_torch import build_experiment_components

                    vanilla_components = build_experiment_components(
                        vanilla_metadata["config"]
                    )
                    vanilla_components["gym"].load_state_dict(
                        torch.load(vanilla_artifact / ARTIFACT_STATE, map_location="cpu")
                    )
                    vanilla_components["gym"].eval()
                    with torch.no_grad():
                        source_result = vanilla_components["gym"].forward(
                            vanilla_components["train_data"],
                            training=False,
                            return_paths=True,
                        )
                    prototype_world = vanilla_components["world"]
                else:
                    source_result = vanilla_result["training_result"]
                    prototype_world = vanilla_result["world"]
                payload = build_prototype_payload(
                    world=prototype_world,
                    result=source_result,
                    n_prototypes=int(n_prototypes),
                    feature_names=MODEL_FEATURES,
                    random_state=seed,
                    max_points=50000,
                )
                save_prototype_payload(payload, prototype_path)
            prototype_payload = _load_study_prototype_payload(prototype_path)

            for spec in specs:
                model_label = spec["name"]
                artifact = root / slugify_name(model_label)
                artifact_rebuilt = False
                if not _synthetic_artifact_ready(artifact):
                    print(f"Training synthetic {model_label}...")
                    trained = run_experiment(
                        override_world=train_world,
                        override_model=_model_configuration(spec, prototype_path),
                        override_objective=objective_cfg("cvar"),
                        override_training=_variant_training(spec, seed, epochs, batch_size),
                    )
                    _save_synthetic_artifact(
                        artifact,
                        trained["gym"],
                        {
                            "config": trained["config"],
                            "model_name": model_label,
                            "seed": seed,
                            "scenario": scenario,
                        },
                    )
                    artifact_rebuilt = True
                    _atomic_csv(
                        _history_trace(trained["history"]), artifact / "training_trace.csv"
                    )
                    gym = trained["gym"]
                else:
                    with open(artifact / ARTIFACT_META, "r") as handle:
                        artifact_metadata = json.load(handle)
                    from deephedging.run_train_torch import build_experiment_components

                    components = build_experiment_components(artifact_metadata["config"])
                    components["gym"].load_state_dict(
                        torch.load(artifact / ARTIFACT_STATE, map_location="cpu")
                    )
                    gym = components["gym"]

                split_specs = {
                    "analysis_train": (analysis_samples, seed + 10001),
                    "calibration": (calibration_samples, seed + 20001),
                }
                for environment, shift in environments.items():
                    environment_specs = dict(split_specs)
                    environment_specs["test"] = (test_samples, seed + 30001)
                    for split_name, (samples, evaluation_seed) in environment_specs.items():
                        if split_name != "test" and environment != "matched":
                            continue
                        diagnostic_path = artifact / f"{environment}_{split_name}_diagnostics.csv"
                        if diagnostic_path.exists() and not artifact_rebuilt:
                            frame = pd.read_csv(diagnostic_path)
                        else:
                            evaluation_config = dict(train_world)
                            evaluation_config.pop("val_world", None)
                            evaluation_config.update(
                                {
                                    "samples": int(samples),
                                    "seed": int(evaluation_seed),
                                    **shift,
                                }
                            )
                            world, evaluation, _ = _synthetic_evaluate(
                                gym,
                                evaluation_config,
                                f"{scenario} {environment} {model_label} {split_name}",
                            )
                            frame = episode_diagnostics(
                                gym=gym,
                                world=world,
                                result=evaluation,
                                model=model_label,
                                split=split_name,
                                seed=seed,
                                scenario=scenario,
                                prototype_payload=prototype_payload,
                                prefix_steps=prefix_steps,
                            )
                            frame["environment"] = environment
                            _atomic_csv(frame, diagnostic_path)
                        all_diagnostics.append(frame)
                        metric_rows.append(
                            {
                                "scenario": scenario,
                                "environment": environment,
                                "seed": seed,
                                "model": model_label,
                                "split": split_name,
                                **summarize_diagnostic_gains(frame),
                            }
                        )

    diagnostics = pd.concat(all_diagnostics, ignore_index=True)
    metrics = pd.DataFrame(metric_rows)
    _atomic_csv(
        diagnostics,
        output_root / "synthetic_episode_diagnostics.csv",
        dedupe=["scenario", "environment", "seed", "model", "split", "episode_index"],
    )
    _atomic_csv(
        metrics,
        output_root / "synthetic_model_results.csv",
        dedupe=["scenario", "environment", "seed", "model", "split"],
    )
    return diagnostics, metrics


def run_synthetic_training_condition_study(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_synthetic_retrained",
    scenarios=("black_scholes", "stochastic_vol"),
    seeds=(1234, 2025, 31415),
    variants=None,
    epochs=80,
    train_samples=4000,
    val_samples=1200,
    analysis_samples=1500,
    calibration_samples=1500,
    test_samples=5000,
    steps=20,
    batch_size=128,
    n_prototypes=96,
    prefix_steps=5,
):
    """Retrain every model under each synthetic data-generating condition.

    This is the controlled condition study. In contrast,
    ``run_phase2_synthetic_study`` trains once per base scenario and measures
    evaluation-shift robustness. Retraining is required for action-bound
    comparisons because prototype agents store their training bounds.
    """
    repo_root = find_repo_root(repo_root)
    root = (repo_root / output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    specs = phase2_variant_specs() if variants is None else copy.deepcopy(list(variants))
    all_diagnostics = []
    all_metrics = []
    for scenario in scenarios:
        conditions = synthetic_environment_grid(
            scenario,
            steps=steps,
            include_bound_shifts=True,
        )
        for condition, world_override in conditions.items():
            print(
                f"\n===== Synthetic matched-retraining condition: "
                f"{scenario}/{condition} ====="
            )
            diagnostics, metrics = run_phase2_synthetic_study(
                repo_root=repo_root,
                output_root=root / scenario / condition,
                scenarios=(scenario,),
                seeds=seeds,
                variants=specs,
                epochs=epochs,
                train_samples=train_samples,
                val_samples=val_samples,
                analysis_samples=analysis_samples,
                calibration_samples=calibration_samples,
                test_samples=test_samples,
                steps=steps,
                batch_size=batch_size,
                n_prototypes=n_prototypes,
                prefix_steps=prefix_steps,
                scenario_training_overrides={scenario: world_override},
                evaluation_grids={scenario: {"matched": {}}},
            )
            diagnostics = diagnostics.copy()
            metrics = metrics.copy()
            diagnostics["training_condition"] = condition
            metrics["training_condition"] = condition
            diagnostics["environment"] = condition
            metrics["environment"] = condition
            diagnostics["evaluation_mode"] = "matched_retrained"
            metrics["evaluation_mode"] = "matched_retrained"
            all_diagnostics.append(diagnostics)
            all_metrics.append(metrics)

    combined_diagnostics = pd.concat(all_diagnostics, ignore_index=True)
    combined_metrics = pd.concat(all_metrics, ignore_index=True)
    _atomic_csv(
        combined_diagnostics,
        root / "synthetic_retrained_episode_diagnostics.csv",
        dedupe=[
            "scenario",
            "training_condition",
            "seed",
            "model",
            "split",
            "episode_index",
        ],
    )
    _atomic_csv(
        combined_metrics,
        root / "synthetic_retrained_model_results.csv",
        dedupe=[
            "scenario",
            "training_condition",
            "seed",
            "model",
            "split",
        ],
    )
    return combined_diagnostics, combined_metrics


def run_synthetic_shift_conformal(
    diagnostics,
    *,
    models=None,
    features=None,
    alphas=(0.05, 0.10, 0.20),
    output_path=None,
):
    """Calibrate in the matched world and measure coverage under predeclared shifts."""
    selected_models = set(models or diagnostics["model"].unique())
    rows = []
    for (scenario, seed, model_name), group in diagnostics.groupby(
        ["scenario", "seed", "model"], dropna=False
    ):
        if model_name not in selected_models:
            continue
        analysis = group[
            group["split"].eq("analysis_train") & group["environment"].eq("matched")
        ].copy()
        calibration = group[
            group["split"].eq("calibration") & group["environment"].eq("matched")
        ].copy()
        if min(len(analysis), len(calibration)) < 10:
            continue
        used_features = available_initial_features(analysis, features)
        point_model = _loss_point_model(int(seed)).fit(
            _numeric_matrix(analysis, used_features), analysis["loss"].to_numpy(dtype=float)
        )
        calibration_prediction = point_model.predict(_numeric_matrix(calibration, used_features))
        scores = np.abs(calibration["loss"].to_numpy(dtype=float) - calibration_prediction)
        tests = group[group["split"].eq("test")]
        for environment, test in tests.groupby("environment", dropna=False):
            prediction = point_model.predict(_numeric_matrix(test, used_features))
            outcomes = test["loss"].to_numpy(dtype=float)
            for alpha in alphas:
                qhat = conformal_quantile(scores, float(alpha))
                covered = np.abs(outcomes - prediction) <= qhat
                rows.append(
                    {
                        "scenario": scenario,
                        "environment": environment,
                        "seed": int(seed),
                        "model": model_name,
                        "alpha": float(alpha),
                        "nominal_coverage": 1.0 - float(alpha),
                        "empirical_coverage": float(covered.mean()),
                        "coverage_gap": float(covered.mean() - (1.0 - float(alpha))),
                        "mean_width": float(2.0 * qhat),
                        "qhat": float(qhat),
                        "n_calibration": int(len(calibration)),
                        "n_test": int(len(test)),
                        "features": "|".join(used_features),
                    }
                )
    result = pd.DataFrame(rows)
    if output_path is not None and not result.empty:
        _atomic_csv(result, output_path)
    return result


def run_rolling_origin_study(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_phase2_rolling",
    endpoint_fractions=(0.70, 0.85, 1.0),
    tickers=("SPY",),
    seeds=(1234, 2025),
    variants=None,
    epochs=80,
    batch_size=64,
    n_prototypes=96,
):
    """Retrain at expanding historical endpoints for genuine rolling-origin evidence."""
    repo_root = find_repo_root(repo_root)
    root = (repo_root / output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    all_results = []
    all_diagnostics = []
    for index, endpoint in enumerate(endpoint_fractions, start=1):
        label = f"origin_{index}_end_{float(endpoint):.2f}".replace(".", "p")
        results, diagnostics = run_phase2_real_study(
            repo_root=repo_root,
            output_root=root / label,
            tickers=tickers,
            seeds=seeds,
            variants=variants,
            epochs=epochs,
            batch_size=batch_size,
            n_prototypes=n_prototypes,
            endpoint_fraction=float(endpoint),
            split_start_dates=False,
        )
        results["origin"] = label
        results["endpoint_fraction"] = float(endpoint)
        diagnostics["origin"] = label
        diagnostics["endpoint_fraction"] = float(endpoint)
        all_results.append(results)
        all_diagnostics.append(diagnostics)
    combined_results = pd.concat(all_results, ignore_index=True)
    combined_diagnostics = pd.concat(all_diagnostics, ignore_index=True)
    _atomic_csv(
        combined_results,
        root / "rolling_origin_results.csv",
        dedupe=["origin", "run_key"],
    )
    _atomic_csv(
        combined_diagnostics,
        root / "rolling_origin_diagnostics.csv",
        dedupe=["origin", "ticker", "seed", "model", "split", "episode_index"],
    )
    return combined_results, combined_diagnostics


def run_bound_sensitivity_study(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_phase2_bounds",
    tickers=("SPY",),
    seeds=(1234, 2025),
    variants=None,
    epochs=80,
    batch_size=64,
    n_prototypes=96,
):
    """Separate learned policy effects from clipping and turnover effects."""
    repo_root = find_repo_root(repo_root)
    root = (repo_root / output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    base_variants = phase2_variant_specs(
        ["proto_static", "moving_joint"]
    ) if variants is None else copy.deepcopy(list(variants))
    settings = {
        "tight_trade_1": {
            "world": {
                "position_bounds": False,
                "trade_bounds": {"lbnd_as": -1.0, "ubnd_as": 1.0},
            },
            "training": {},
        },
        "moderate_trade_2p5": {
            "world": {
                "position_bounds": False,
                "trade_bounds": {"lbnd_as": -2.5, "ubnd_as": 2.5},
            },
            "training": {},
        },
        "primary_trade_5": {
            "world": {
                "position_bounds": False,
                "trade_bounds": {"lbnd_as": -5.0, "ubnd_as": 5.0},
            },
            "training": {},
        },
        "wide_trade_10": {
            "world": {
                "position_bounds": False,
                "trade_bounds": {"lbnd_as": -10.0, "ubnd_as": 10.0},
            },
            "training": {},
        },
        "primary_trade_with_position_2": {
            "world": {
                "position_bounds": True,
                "trade_bounds": {"lbnd_as": -5.0, "ubnd_as": 5.0},
                "cumulative_bounds": {
                    "lbnd_delta_s": -2.0,
                    "ubnd_delta_s": 2.0,
                },
            },
            "training": {},
        },
    }
    all_results = []
    all_diagnostics = []
    for setting_name, setting in settings.items():
        adjusted_variants = copy.deepcopy(base_variants)
        for spec in adjusted_variants:
            spec.setdefault("training", {}).update(setting["training"])
        results, diagnostics = run_phase2_real_study(
            repo_root=repo_root,
            output_root=root / setting_name,
            tickers=tickers,
            seeds=seeds,
            variants=adjusted_variants,
            epochs=epochs,
            batch_size=batch_size,
            n_prototypes=n_prototypes,
            world_settings=setting["world"],
            include_vanilla=False,
        )
        results["bound_setting"] = setting_name
        diagnostics["bound_setting"] = setting_name
        all_results.append(results)
        all_diagnostics.append(diagnostics)
    combined_results = pd.concat(all_results, ignore_index=True)
    combined_diagnostics = pd.concat(all_diagnostics, ignore_index=True)
    _atomic_csv(
        combined_results,
        root / "bound_sensitivity_results.csv",
        dedupe=["bound_setting", "run_key"],
    )
    _atomic_csv(
        combined_diagnostics,
        root / "bound_sensitivity_diagnostics.csv",
        dedupe=[
            "bound_setting",
            "ticker",
            "seed",
            "model",
            "split",
            "episode_index",
        ],
    )
    return combined_results, combined_diagnostics


def run_prototype_count_sensitivity(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_phase2_prototype_counts",
    prototype_counts=(25, 50, 100, 200),
    tickers=("SPY", "QQQ"),
    seeds=(1234, 2025),
    variants=None,
    epochs=90,
    batch_size=64,
):
    """Test whether movement helps at fixed K or achieves parity with fewer prototypes."""
    repo_root = find_repo_root(repo_root)
    root = (repo_root / output_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    specs = phase2_variant_specs(
        ["proto_static", "moving_joint"]
    ) if variants is None else copy.deepcopy(list(variants))
    all_results = []
    all_diagnostics = []
    for count in prototype_counts:
        label = f"k_{int(count)}"
        results, diagnostics = run_phase2_real_study(
            repo_root=repo_root,
            output_root=root / label,
            tickers=tickers,
            seeds=seeds,
            variants=specs,
            epochs=epochs,
            batch_size=batch_size,
            n_prototypes=int(count),
            include_vanilla=False,
        )
        results["n_prototypes_study"] = int(count)
        diagnostics["n_prototypes_study"] = int(count)
        all_results.append(results)
        all_diagnostics.append(diagnostics)
    combined_results = pd.concat(all_results, ignore_index=True)
    combined_diagnostics = pd.concat(all_diagnostics, ignore_index=True)
    _atomic_csv(
        combined_results,
        root / "prototype_count_results.csv",
        dedupe=["n_prototypes_study", "run_key"],
    )
    _atomic_csv(
        combined_diagnostics,
        root / "prototype_count_diagnostics.csv",
        dedupe=[
            "n_prototypes_study",
            "ticker",
            "seed",
            "model",
            "split",
            "episode_index",
        ],
    )
    return combined_results, combined_diagnostics


def paired_effect_summary(
    diagnostics,
    *,
    candidates=None,
    baseline_map=None,
    split="test",
    nonoverlapping=True,
    bootstrap_repeats=5000,
    confidence=0.95,
    random_state=2026,
):
    """Cluster-bootstrap paired moving-minus-static effects across ticker-seeds."""
    baseline_map = baseline_map or variant_baseline_map()
    candidate_names = list(
        candidates
        or sorted(set(diagnostics["model"]).intersection(baseline_map))
    )
    cluster_rows = []
    for context, group in diagnostics[diagnostics["split"].eq(split)].groupby(
        [column for column in ("ticker", "scenario", "seed") if column in diagnostics],
        dropna=False,
    ):
        context_values = context if isinstance(context, tuple) else (context,)
        context_columns = [
            column for column in ("ticker", "scenario", "seed") if column in diagnostics
        ]
        context_dict = dict(zip(context_columns, context_values))
        for candidate in candidate_names:
            baseline = baseline_map.get(candidate, "proto_static")
            candidate_frame = group[group["model"].eq(candidate)].copy()
            static_frame = group[group["model"].eq(baseline)].copy()
            if candidate_frame.empty or static_frame.empty:
                continue
            if nonoverlapping:
                candidate_frame = _nonoverlapping_rows(candidate_frame)
            paired = candidate_frame[["episode_index", "gains"]].merge(
                static_frame[["episode_index", "gains"]],
                on="episode_index",
                suffixes=("_candidate", "_static"),
                validate="one_to_one",
            )
            if paired.empty:
                continue
            candidate_gains = paired["gains_candidate"].to_numpy(dtype=float)
            static_gains = paired["gains_static"].to_numpy(dtype=float)
            candidate_cvar = summarize_diagnostic_gains(
                pd.DataFrame({"gains": candidate_gains})
            )["gains_cvar05"]
            static_cvar = summarize_diagnostic_gains(
                pd.DataFrame({"gains": static_gains})
            )["gains_cvar05"]
            cluster_rows.append(
                {
                    **context_dict,
                    "candidate": candidate,
                    "baseline": baseline,
                    "n_episodes": len(paired),
                    "mean_gap": float(np.mean(candidate_gains - static_gains)),
                    "cvar05_gap": float(candidate_cvar - static_cvar),
                    "shortfall_gap": float(
                        np.mean(candidate_gains < 0.0) - np.mean(static_gains < 0.0)
                    ),
                }
            )
    clusters = pd.DataFrame(cluster_rows)
    if clusters.empty:
        return {"clusters": clusters, "summary": pd.DataFrame()}
    rng = np.random.default_rng(int(random_state))
    alpha = 1.0 - float(confidence)
    rows = []
    for (candidate, baseline), group in clusters.groupby(["candidate", "baseline"]):
        for metric in ("mean_gap", "cvar05_gap", "shortfall_gap"):
            values = group[metric].to_numpy(dtype=float)
            draws = rng.choice(values, size=(int(bootstrap_repeats), len(values)), replace=True)
            bootstrap = draws.mean(axis=1)
            observed = float(values.mean())
            if len(values) <= 16:
                patterns = (
                    (np.arange(2 ** len(values))[:, None] >> np.arange(len(values))) & 1
                )
                signs = 2.0 * patterns - 1.0
                null_statistics = np.mean(signs * values[None, :], axis=1)
            else:
                signs = rng.choice(
                    (-1.0, 1.0), size=(max(10000, int(bootstrap_repeats)), len(values))
                )
                null_statistics = np.mean(signs * values[None, :], axis=1)
            permutation_p = float(
                (1.0 + np.sum(np.abs(null_statistics) >= abs(observed)))
                / (1.0 + len(null_statistics))
            )
            rows.append(
                {
                    "candidate": candidate,
                    "baseline": baseline,
                    "metric": metric,
                    "n_clusters": len(values),
                    "estimate": observed,
                    "ci_low": float(np.quantile(bootstrap, alpha / 2.0)),
                    "ci_high": float(np.quantile(bootstrap, 1.0 - alpha / 2.0)),
                    "win_rate": float(
                        np.mean(values < 0.0) if metric == "shortfall_gap" else np.mean(values > 0.0)
                    ),
                    "nonoverlapping_episodes": bool(nonoverlapping),
                    "sign_flip_p_value": permutation_p,
                }
            )
    summary = pd.DataFrame(rows)
    summary["holm_p_value"] = np.nan
    for metric, indices in summary.groupby("metric").groups.items():
        ordered = summary.loc[list(indices)].sort_values("sign_flip_p_value").index.tolist()
        m = len(ordered)
        adjusted = []
        running = 0.0
        for rank, index in enumerate(ordered):
            value = min(1.0, (m - rank) * float(summary.loc[index, "sign_flip_p_value"]))
            running = max(running, value)
            adjusted.append((index, running))
        for index, value in adjusted:
            summary.loc[index, "holm_p_value"] = value
    return {"clusters": clusters, "summary": summary}


DEFAULT_FREEZE_CRITERIA = {
    "minimum_analysis_groups": 3,
    "minimum_analysis_cvar_win_rate": 0.50,
    "minimum_router_authorization_rate": 0.05,
    "router_risk_tolerance": 0.03,
    "minimum_90pct_coverage": 0.87,
    "maximum_prototype_bank_distance": 1.0,
}


def phase2_freeze_gate(
    *,
    candidate,
    analysis_selection,
    real_diagnostics,
    routing_results=None,
    conformal_summary=None,
    criteria=None,
):
    """Apply declared go/no-go criteria before expanding to the final panel."""
    criteria = {**DEFAULT_FREEZE_CRITERIA, **(criteria or {})}
    checks = []
    selected = analysis_selection[analysis_selection["model"].eq(candidate)]
    checks.append(
        {
            "criterion": "analysis_group_count",
            "value": float(selected["n_groups"].iloc[0]) if not selected.empty else 0.0,
            "threshold": float(criteria["minimum_analysis_groups"]),
            "passed": bool(
                not selected.empty
                and selected["n_groups"].iloc[0] >= criteria["minimum_analysis_groups"]
            ),
        }
    )
    checks.append(
        {
            "criterion": "analysis_cvar_win_rate",
            "value": float(selected["cvar05_win_rate"].iloc[0]) if not selected.empty else 0.0,
            "threshold": float(criteria["minimum_analysis_cvar_win_rate"]),
            "passed": bool(
                not selected.empty
                and selected["cvar05_win_rate"].iloc[0]
                >= criteria["minimum_analysis_cvar_win_rate"]
            ),
        }
    )
    candidate_test = real_diagnostics[
        real_diagnostics["model"].eq(candidate) & real_diagnostics["split"].eq("test")
    ]
    bank_distance = (
        float(candidate_test["prototype_bank_distance_mean"].mean())
        if "prototype_bank_distance_mean" in candidate_test
        else np.nan
    )
    checks.append(
        {
            "criterion": "prototype_bank_distance",
            "value": bank_distance,
            "threshold": float(criteria["maximum_prototype_bank_distance"]),
            "passed": bool(
                np.isfinite(bank_distance)
                and bank_distance <= criteria["maximum_prototype_bank_distance"]
            ),
        }
    )
    if routing_results is not None and not routing_results.empty:
        primary = routing_results[
            routing_results["candidate"].eq(candidate)
            & routing_results["primary_router"].astype(bool)
            & np.isclose(routing_results["risk_level"], 0.10)
        ]
        authorization = float(primary["test_authorization_rate"].mean()) if not primary.empty else 0.0
        unsafe = float(primary["test_unsafe_authorization_rate"].mean()) if not primary.empty else np.inf
        checks.extend(
            [
                {
                    "criterion": "router_authorization",
                    "value": authorization,
                    "threshold": float(criteria["minimum_router_authorization_rate"]),
                    "passed": authorization >= criteria["minimum_router_authorization_rate"],
                },
                {
                    "criterion": "router_unsafe_rate",
                    "value": unsafe,
                    "threshold": 0.10 + float(criteria["router_risk_tolerance"]),
                    "passed": unsafe <= 0.10 + criteria["router_risk_tolerance"],
                },
            ]
        )
    if conformal_summary is not None and not conformal_summary.empty:
        coverage_rows = conformal_summary[
            conformal_summary.get("model", pd.Series(index=conformal_summary.index)).eq(candidate)
            & np.isclose(conformal_summary["alpha"], 0.10)
        ]
        coverage = (
            float(coverage_rows["empirical_coverage"].mean())
            if not coverage_rows.empty
            else np.nan
        )
        checks.append(
            {
                "criterion": "conformal_90pct_coverage",
                "value": coverage,
                "threshold": float(criteria["minimum_90pct_coverage"]),
                "passed": bool(
                    np.isfinite(coverage)
                    and coverage >= criteria["minimum_90pct_coverage"]
                ),
            }
        )
    result = pd.DataFrame(checks)
    result["candidate"] = candidate
    result["all_passed"] = bool(result["passed"].all())
    return result


def publication_readiness(
    *,
    screen_results=None,
    confirmation_results=None,
    synthetic_results=None,
    rolling_results=None,
    bound_results=None,
    prototype_count_results=None,
    routing_results=None,
    conformal_results=None,
):
    """Return a compact empirical-readiness checklist; theory remains a manual item."""
    def count_unique(frame, columns):
        if frame is None or frame.empty or not set(columns).issubset(frame.columns):
            return 0
        return int(len(frame[list(columns)].drop_duplicates()))

    rows = [
        {
            "component": "mechanism_screen",
            "target": "at least 6 variants and 3 seeds",
            "observed": count_unique(screen_results, ["model", "seed"]),
            "complete": bool(
                screen_results is not None
                and count_unique(screen_results, ["model"]) >= 6
                and count_unique(screen_results, ["seed"]) >= 3
            ),
        },
        {
            "component": "panel_confirmation",
            "target": "10 tickers and at least 4 seeds",
            "observed": count_unique(confirmation_results, ["ticker", "seed"]),
            "complete": bool(
                confirmation_results is not None
                and count_unique(confirmation_results, ["ticker"]) >= 10
                and count_unique(confirmation_results, ["seed"]) >= 4
            ),
        },
        {
            "component": "synthetic_stress",
            "target": "2 worlds and at least 5 environments",
            "observed": count_unique(synthetic_results, ["scenario", "environment"]),
            "complete": bool(
                synthetic_results is not None
                and count_unique(synthetic_results, ["scenario"]) >= 2
                and count_unique(synthetic_results, ["environment"]) >= 5
            ),
        },
        {
            "component": "rolling_origin",
            "target": "3 expanding origins",
            "observed": count_unique(rolling_results, ["origin"]),
            "complete": count_unique(rolling_results, ["origin"]) >= 3,
        },
        {
            "component": "bound_sensitivity",
            "target": "4 bound/turnover settings",
            "observed": count_unique(bound_results, ["bound_setting"]),
            "complete": count_unique(bound_results, ["bound_setting"]) >= 4,
        },
        {
            "component": "prototype_count_sensitivity",
            "target": "at least 3 prototype counts",
            "observed": count_unique(
                prototype_count_results, ["n_prototypes_study"]
            ),
            "complete": count_unique(
                prototype_count_results, ["n_prototypes_study"]
            ) >= 3,
        },
        {
            "component": "regret_routing",
            "target": "analysis-trained, calibration-calibrated router",
            "observed": 0 if routing_results is None else len(routing_results),
            "complete": bool(routing_results is not None and not routing_results.empty),
        },
        {
            "component": "uncertainty_validation",
            "target": "marginal, conditional, and temporal coverage",
            "observed": 0 if conformal_results is None else len(conformal_results),
            "complete": bool(conformal_results is not None and not conformal_results.empty),
        },
        {
            "component": "theory_and_claims",
            "target": "formal estimand/guarantee and assumptions reviewed with supervisor",
            "observed": "manual",
            "complete": False,
        },
    ]
    return pd.DataFrame(rows)
