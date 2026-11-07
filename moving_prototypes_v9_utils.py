"""Simulation-first V9 study for moving ProtoHedge.

V9 reproduces the published ProtoHedge simulation protocol before testing the
moving-prototype extension. Expensive fits and evaluations are checkpointed so
the accompanying notebook can be restarted and run from the top.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import itertools
import json
import math
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.optimize import linear_sum_assignment
from scipy.stats import norm
from sklearn.metrics import normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

from deephedging.base_torch import torchCast
from deephedging.conformal_protohedge_utils import find_repo_root
from deephedging.prototype_extraction_torch import (
    build_prototype_payload,
    save_prototype_payload,
    validate_prototype_payload,
)
from deephedging.real_data_analysis_torch import sha256_file, slugify_name
from deephedging.run_train_torch import build_experiment_components, run_experiment
from deephedging.world_torch import SimpleWorld_Spot_ATM


V9_SCHEMA = "moving_protohedge.simulation.v9"
V9_OBJECTIVE = {"risk_measure": "cvar", "risk_aversion": 1.0}
V9_FEATURES = ["price", "delta", "time_left"]
V9_ANCHOR_GRID = (1e-4, 1e-3, 1e-2)
V9_PROTOTYPE_LR_GRID = (0.05, 0.10, 0.25)
V9_UNFREEZE_GRID = (10, 50, 100)
V9_CONFIRMATION_SEEDS = (1234, 2025, 27182, 31415, 4242, 9001)
V9_CONTROL_SEEDS = (1234, 2025, 31415)
V9_ARTIFACT_SCHEMA = "moving_protohedge.v9.model.v1"
V9_EVALUATION_SCHEMA = "moving_protohedge.v9.evaluation.v1"


V9_PROFILES = {
    "smoke": {
        "development": {
            "screen_seeds": [1234],
            "screen_epochs": 4,
            "screen_train_samples": 128,
            "screen_val_samples": 64,
            "promotion_seeds": [2025],
            "promotion_epochs": 5,
            "promotion_train_samples": 160,
            "promotion_val_samples": 80,
            "promote": 2,
            "grid_limit": 3,
        },
        "confirmation": {
            "seeds": [1234],
            "control_seeds": [1234],
            "epochs": 6,
            "train_samples": 192,
            "val_samples": 96,
            "test_samples": 256,
            "audit_samples": 64,
            "projection_epoch": 3,
            "batch_size": 32,
            "evaluation_batch_size": 128,
            "audit_batch_size": 64,
        },
        "bootstrap_repeats": 30,
    },
    "large": {
        "development": {
            "screen_seeds": [1234],
            "screen_epochs": 180,
            "screen_train_samples": 3000,
            "screen_val_samples": 1000,
            "promotion_seeds": [2025, 31415, 4242],
            "promotion_epochs": 320,
            "promotion_train_samples": 6000,
            "promotion_val_samples": 1500,
            "promote": 6,
            "grid_limit": None,
        },
        "confirmation": {
            "seeds": list(V9_CONFIRMATION_SEEDS),
            "control_seeds": list(V9_CONTROL_SEEDS),
            "epochs": 800,
            "train_samples": 10000,
            "val_samples": 1000,
            "test_samples": 50000,
            "audit_samples": 2500,
            "projection_epoch": 650,
            "batch_size": 32,
            "evaluation_batch_size": 2048,
            "audit_batch_size": 256,
        },
        "bootstrap_repeats": 1000,
    },
    "publication": {
        "development": {
            "screen_seeds": [1234, 2025],
            "screen_epochs": 240,
            "screen_train_samples": 5000,
            "screen_val_samples": 1500,
            "promotion_seeds": [27182, 31415, 4242, 9001],
            "promotion_epochs": 500,
            "promotion_train_samples": 10000,
            "promotion_val_samples": 2000,
            "promote": 6,
            "grid_limit": None,
        },
        "confirmation": {
            "seeds": [1234, 2025, 27182, 31415, 4242, 9001, 16180, 8675309],
            "control_seeds": list(V9_CONFIRMATION_SEEDS),
            "epochs": 800,
            "train_samples": 10000,
            "val_samples": 1000,
            "test_samples": 100000,
            "audit_samples": 5000,
            "projection_epoch": 650,
            "batch_size": 32,
            "evaluation_batch_size": 2048,
            "audit_batch_size": 256,
        },
        "bootstrap_repeats": 2000,
    },
}


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    return value


def _json_hash(value):
    encoded = json.dumps(
        _jsonable(value), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomic(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(_jsonable(value), indent=2, sort_keys=True))
    temporary.replace(path)
    return path


def _guard_json(value, path, label):
    path = Path(path)
    payload = _jsonable(value)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != payload:
            raise ValueError(f"{label} changed; use a new V9 output root")
    else:
        _write_json_atomic(payload, path)
    return path


def _atomic_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)
    return path


def _upsert_csv(rows, path, keys):
    path = Path(path)
    incoming = pd.DataFrame(rows)
    if incoming.empty:
        return pd.read_csv(path) if path.exists() else incoming
    current = pd.read_csv(path) if path.exists() else pd.DataFrame()
    combined = pd.concat([current, incoming], ignore_index=True, sort=False)
    combined = combined.drop_duplicates(list(keys), keep="last")
    _atomic_csv(combined, path)
    return combined


def v9_profile(name="large"):
    name = str(name).lower()
    if name not in V9_PROFILES:
        raise KeyError(f"Unknown V9 profile '{name}'; choose {sorted(V9_PROFILES)}")
    result = copy.deepcopy(V9_PROFILES[name])
    result["name"] = name
    return result


def v9_code_fingerprint(repo_root=None):
    repo_root = find_repo_root(repo_root)
    files = (
        "agents_torch.py",
        "base_torch.py",
        "gym_torch.py",
        "moving_prototypes_v9_utils.py",
        "objectives_torch.py",
        "prototype_extraction_torch.py",
        "prototype_loss_torch.py",
        "run_train_torch.py",
        "softclip_torch.py",
        "trainer_torch.py",
        "world_torch.py",
    )
    digest = hashlib.sha256()
    for name in files:
        path = repo_root / name
        if not path.exists():
            raise FileNotFoundError(f"V9 fingerprint source is missing: {path}")
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def v9_protocol(profile="large", *, include_encoder_controls=True,
                include_projection_frozen_controls=True):
    profile_cfg = v9_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    return {
        "schema": V9_SCHEMA,
        "profile": profile_cfg,
        "research_question": (
            "Does end-to-end prototype movement improve published ProtoHedge "
            "under its original simulations while preserving case-based traceability?"
        ),
        "primary_outcome": (
            "equal-seed paired moving-minus-schedule-static empirical CVaR50 "
            "on independent matched test paths"
        ),
        "secondary_outcomes": [
            "paired CVaR05 and CVaR01",
            "mean net gain",
            "gross replication-error RMSE",
            "transaction cost",
            "shortfall probability",
            "trade-bound behavior",
        ],
        "published_protocol": {
            "epochs": 800,
            "batch_size": 32,
            "training_samples": 10000,
            "validation_samples": 1000,
            "steps": 20,
            "dt": 0.02,
            "objective": "CVaR at 50% (lambda=1)",
            "learning_rate": 0.001,
            "black_scholes_prototypes": 100,
            "stochastic_volatility_prototypes": 500,
        },
        "development": {
            "grid": {
                "anchor_weight": list(V9_ANCHOR_GRID),
                "prototype_lr_scale": list(V9_PROTOTYPE_LR_GRID),
                "unfreeze_epoch": list(V9_UNFREEZE_GRID),
            },
            "selection": (
                "successive halving using validation CVaR50 gaps only: screen "
                "all settings, promote six, then lock the best equal-seed setting"
            ),
            "test_paths_opened": False,
        },
        "confirmation_models": [
            "unhedged",
            "analytical_black_scholes",
            "vanilla_deep_hedging",
            "proto_static_original",
            "proto_static_schedule",
            "moving_free_selected",
            "moving_projected_selected",
            "moving_convex_hull_selected",
        ],
        "controls": {
            "paper_single_encoder": bool(include_encoder_controls),
            "projection_frozen_pair": bool(include_projection_frozen_controls),
        },
        "interpretability_definition": {
            "required": [
                "exact action reconstruction from weights and prototype actions",
                "real, projected-real, local-convex-hull, or prespecified near-real cases",
                "routing that changes with state",
                "nontrivial actions among used prototypes",
                "financial coherence in Black-Scholes",
            ],
            "not_required": "balanced or uniform prototype usage",
        },
        "inference": (
            "paired path bootstrap nested inside seed-aware aggregation; CVaR is "
            "recomputed in every resample"
        ),
        "data_firewall": (
            "prototypes, scalers, projection banks, and model selection use "
            "training/validation simulations only; independent test seeds are "
            "used after hyperparameters are locked"
        ),
    }


def freeze_v9_protocol(output_root, profile="large", **kwargs):
    output_root = Path(output_root)
    payload = v9_protocol(profile, **kwargs)
    payload["protocol_sha256"] = _json_hash(payload)
    path = output_root / "frozen_v9_protocol.json"
    _guard_json(payload, path, "V9 protocol")
    return payload, path


def v9_workload(profile="large", *, include_encoder_controls=True,
                include_projection_frozen_controls=True):
    cfg = v9_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    dev = cfg["development"]
    confirm = cfg["confirmation"]
    grid_count = int(np.prod([
        len(V9_ANCHOR_GRID), len(V9_PROTOTYPE_LR_GRID), len(V9_UNFREEZE_GRID)
    ]))
    if dev.get("grid_limit") is not None:
        grid_count = min(grid_count, int(dev["grid_limit"]))
    control_models = 2 * int(include_encoder_controls) + 2 * int(
        include_projection_frozen_controls
    )
    rows = [
        {
            "stage": "development_screen",
            "seeds": len(dev["screen_seeds"]),
            "models_per_seed": 1 + len(V9_UNFREEZE_GRID) + grid_count,
            "epochs": dev["screen_epochs"],
        },
        {
            "stage": "development_promotion",
            "seeds": len(dev["promotion_seeds"]),
            "models_per_seed": 1 + len(V9_UNFREEZE_GRID) + dev["promote"],
            "epochs": dev["promotion_epochs"],
        },
        {
            "stage": "exact_confirmation_main",
            "seeds": 2 * len(confirm["seeds"]),
            "models_per_seed": 6,
            "epochs": confirm["epochs"],
        },
        {
            "stage": "architecture_controls",
            "seeds": 2 * len(confirm["control_seeds"]),
            "models_per_seed": control_models,
            "epochs": confirm["epochs"],
        },
    ]
    frame = pd.DataFrame(rows)
    frame["maximum_fits"] = frame["seeds"] * frame["models_per_seed"]
    return frame


def v9_scenario_config(scenario):
    scenario = str(scenario)
    common = {
        "world_type": "synthetic",
        "steps": 20,
        "dt": 0.02,
        "cost_s": 0.0002,
        "lbnd_as": -5.0,
        "ubnd_as": 5.0,
        "payoff": "atmcall",
        "rvol": 0.2,
        "ivol": 0.2,
    }
    if scenario == "black_scholes":
        return {**common, "black_scholes": True, "drift": 0.0}
    if scenario == "stochastic_volatility":
        return {
            **common,
            "black_scholes": False,
            "drift": 0.1,
            "meanrev_drift": 1.0,
            "drift_vol": 0.1,
            "meanrev_rvol": 2.0,
            "meanrev_ivol": 0.1,
            "volvol_rvol": 0.5,
            "volvol_ivol": 0.5,
            "corr_ms": 0.5,
            "corr_vs": -0.7,
            "corr_vi": 0.8,
            "rcorr_vs": -0.5,
            "strike": 1.0,
            "ttm_steps": 4,
            "cost_v": 0.02,
            "cost_p": 0.0005,
            "lbnd_av": -5.0,
            "ubnd_av": 5.0,
        }
    raise KeyError(f"Unknown V9 scenario '{scenario}'")


def v9_evaluation_grid(scenario):
    if scenario == "black_scholes":
        return {
            "matched": {},
            "low_volatility": {"rvol": 0.10, "ivol": 0.10},
            "high_volatility": {"rvol": 0.40, "ivol": 0.40},
            "midpoint_volatility_shift": {
                "regime_shift_step": 10,
                "regime_shift_rvol": 0.45,
                "regime_shift_ivol": 0.45,
            },
            "zero_transaction_cost": {
                "cost_s": 0.0,
                "cost_v": 0.0,
                "cost_p": 0.0,
            },
            "high_transaction_cost": {
                "cost_s": 0.001,
                "cost_v": 0.04,
                "cost_p": 0.001,
            },
        }
    if scenario == "stochastic_volatility":
        return {
            "matched": {},
            "low_initial_volatility": {"rvol": 0.10, "ivol": 0.10},
            "high_initial_volatility": {"rvol": 0.40, "ivol": 0.40},
            "low_volatility_of_volatility": {
                "volvol_rvol": 0.15,
                "volvol_ivol": 0.15,
            },
            "high_volatility_of_volatility": {
                "volvol_rvol": 0.90,
                "volvol_ivol": 0.90,
            },
            "midpoint_volatility_shift": {
                "regime_shift_step": 10,
                "regime_shift_rvol": 0.45,
                "regime_shift_ivol": 0.45,
            },
            "weak_leverage": {"corr_vs": -0.20},
            "zero_drift": {"drift": 0.0},
            "high_transaction_cost": {
                "cost_s": 0.001,
                "cost_v": 0.04,
                "cost_p": 0.001,
            },
        }
    raise KeyError(f"Unknown V9 scenario '{scenario}'")


def _training_world(scenario, seed, samples, val_samples, shifts=None):
    return {
        **v9_scenario_config(scenario),
        **copy.deepcopy(shifts or {}),
        "samples": int(samples),
        "seed": int(seed),
        "val_world": {"samples": int(val_samples), "seed": int(seed) + 1001},
    }


def _evaluation_world(scenario, seed, samples, shifts=None):
    return {
        **v9_scenario_config(scenario),
        **copy.deepcopy(shifts or {}),
        "samples": int(samples),
        "seed": int(seed),
    }


def _vanilla_model_config():
    return {
        "agent_type": "feed_forward",
        "feature_list": list(V9_FEATURES),
        "network_width": 20,
        "network_depth": 3,
        "activation": "softplus",
    }


def _prototype_model_config(
    prototype_path,
    *,
    learn_prototypes,
    proto_variant="standard",
    projection_mode="learned",
):
    return {
        "agent_type": "protopnet",
        "proto_variant": str(proto_variant),
        "prototype_path": str(Path(prototype_path).resolve()),
        "feature_list": list(V9_FEATURES),
        "learn_prototypes": bool(learn_prototypes),
        "projection_mode": str(projection_mode),
        "projection_hidden_width": 32,
        "projection_trainable": True,
        "similarity_temperature": 1.0,
        "weighted_similarity": False,
        "learn_distance_feature_weights": False,
        "anchor_neighbor_count": 64,
        "anchor_neighbor_chunk_size": 8192,
        "prototype_projection_chunk_size": 8192,
    }


def _training_config(
    seed,
    epochs,
    batch_size,
    *,
    selection_min_epoch=1,
    learn_prototypes=False,
    anchor_weight=0.0,
    prototype_lr_scale=1.0,
    unfreeze_epoch=0,
    projection_epoch=None,
    projection_freeze_epoch=None,
):
    moving_regularization = bool(learn_prototypes or anchor_weight)
    return {
        "epochs": int(epochs),
        "lr": 1e-3,
        "batch_size": int(batch_size),
        "epoch_refresh": max(1, min(25, int(epochs) // 10 or 1)),
        "seed": int(seed),
        "clipvalue": 1.0,
        "global_clipnorm": 1.0,
        "lr_decay_factor": None,
        "lr_decay_patience": None,
        "early_stopping_patience": None,
        "selection_metric": "val_loss",
        "selection_min_epoch": int(selection_min_epoch),
        "proto_anchor_weight": float(anchor_weight),
        "proto_diversity_weight": 1e-3 if moving_regularization else 0.0,
        "proto_l2_weight": 1e-4 if moving_regularization else 0.0,
        "prototype_lr_scale": float(prototype_lr_scale),
        "prototype_unfreeze_epoch": int(unfreeze_epoch),
        "prototype_projection_epoch": (
            None if projection_epoch is None else int(projection_epoch)
        ),
        "projection_freeze_epoch": (
            None if projection_freeze_epoch is None else int(projection_freeze_epoch)
        ),
    }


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


def _artifact_request(world, model, training, prototype_path):
    return {
        "world": copy.deepcopy(world),
        "model": copy.deepcopy(model),
        "training": copy.deepcopy(training),
        "objective": copy.deepcopy(V9_OBJECTIVE),
        "prototype_path": None if prototype_path is None else str(Path(prototype_path).resolve()),
        "prototype_sha256": (
            None if prototype_path is None else sha256_file(prototype_path)
        ),
    }


def _artifact_ready(path, request, repo_root):
    path = Path(path)
    metadata_path = path / "metadata.json"
    state_path = path / "gym_state.pt"
    if not metadata_path.exists() or not state_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text())
        return bool(
            metadata.get("schema") == V9_ARTIFACT_SCHEMA
            and metadata.get("request_sha256") == _json_hash(request)
            and metadata.get("state_sha256") == sha256_file(state_path)
            and metadata.get("code_sha256") == v9_code_fingerprint(repo_root)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _save_artifact(path, result, request, repo_root, model_name):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state_path = path / "gym_state.pt"
    temporary = state_path.with_suffix(".pt.tmp")
    torch.save(
        {
            key: value.detach().cpu().clone()
            for key, value in result["gym"].state_dict().items()
        },
        temporary,
    )
    temporary.replace(state_path)
    history = result["history"]
    _atomic_csv(_history_trace(history), path / "training_trace.csv")
    metadata = {
        "schema": V9_ARTIFACT_SCHEMA,
        "model_name": str(model_name),
        "request": request,
        "request_sha256": _json_hash(request),
        "config": result["config"],
        "state_sha256": sha256_file(state_path),
        "code_sha256": v9_code_fingerprint(repo_root),
        "selected_epoch": int(history.get("best_epoch", -1)),
        "selected_score": float(history.get("best_score", np.nan)),
        "completed_epochs": int(history.get("completed_epochs", 0)),
        "prototype_projection_event": history.get("prototype_projection_event"),
    }
    _write_json_atomic(metadata, path / "metadata.json")
    return metadata


def _torch_load_state(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _fit_or_load(
    *,
    artifact_dir,
    model_name,
    world,
    model,
    training,
    prototype_path=None,
    repo_root=None,
):
    repo_root = find_repo_root(repo_root)
    artifact_dir = Path(artifact_dir)
    request = _artifact_request(world, model, training, prototype_path)
    if _artifact_ready(artifact_dir, request, repo_root):
        metadata = json.loads((artifact_dir / "metadata.json").read_text())
        components = build_experiment_components(metadata["config"])
        components["gym"].load_state_dict(
            _torch_load_state(artifact_dir / "gym_state.pt"), strict=True
        )
        components["gym"].eval()
        return {**components, "metadata": metadata, "trained_now": False}

    print(f"Training V9 {model_name} -> {artifact_dir}")
    result = run_experiment(
        override_world=world,
        override_model=model,
        override_training=training,
        override_objective=V9_OBJECTIVE,
    )
    metadata = _save_artifact(
        artifact_dir, result, request, repo_root, model_name
    )
    return {
        "config": result["config"],
        "world": result["world"],
        "val_world": result["val_world"],
        "train_data": torchCast(result["world"].torch_data),
        "val_data": torchCast(result["val_world"].torch_data),
        "gym": result["gym"],
        "trainer": None,
        "feature_names": sorted(V9_FEATURES),
        "n_inst": result["world"].nInst,
        "training_result": result["training_result"],
        "val_result": result["val_result"],
        "history": result["history"],
        "metadata": metadata,
        "trained_now": True,
    }


def _slice_nested(value, indices):
    if isinstance(value, torch.Tensor):
        return value if value.ndim == 0 else value[indices]
    if isinstance(value, dict):
        return {key: _slice_nested(item, indices) for key, item in value.items()}
    if hasattr(value, "keys"):
        return value.__class__(
            {key: _slice_nested(value[key], indices) for key in value.keys()}
        )
    return value


def evaluate_gym_in_batches(gym, data, *, batch_size=2048, return_paths=False):
    n = int(data["market"]["hedges"].shape[0])
    collected = {}
    gym.eval()
    with torch.no_grad():
        for start in range(0, n, int(batch_size)):
            stop = min(start + int(batch_size), n)
            indices = torch.arange(start, stop, dtype=torch.long)
            result = gym.forward(
                _slice_nested(data, indices),
                training=False,
                return_paths=bool(return_paths),
            )
            for key, value in result.items():
                if (
                    isinstance(value, torch.Tensor)
                    and value.ndim >= 1
                    and int(value.shape[0]) == stop - start
                ):
                    collected.setdefault(key, []).append(value.detach().cpu())
    return {key: torch.cat(values, dim=0) for key, values in collected.items()}


def empirical_expected_shortfall(values, alpha):
    values = np.asarray(values, dtype=float).reshape(-1)
    if values.size == 0:
        return np.nan
    count = max(1, int(math.ceil(float(alpha) * values.size)))
    return float(np.partition(values, count - 1)[:count].mean())


def _as_numpy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def v9_result_metrics(result, market):
    gains = _as_numpy(result["gains"]).reshape(-1).astype(float)
    payoff = _as_numpy(result["payoff"]).reshape(-1).astype(float)
    pnl = _as_numpy(result["pnl"]).reshape(-1).astype(float)
    cost = _as_numpy(result["cost"]).reshape(-1).astype(float)
    error = payoff + pnl
    metrics = {
        "n_paths": int(len(gains)),
        "gains_mean": float(gains.mean()),
        "gains_std": float(gains.std(ddof=1)) if len(gains) > 1 else 0.0,
        "gains_cvar50": empirical_expected_shortfall(gains, 0.50),
        "gains_cvar05": empirical_expected_shortfall(gains, 0.05),
        "gains_cvar01": empirical_expected_shortfall(gains, 0.01),
        "shortfall_probability": float(np.mean(gains < 0.0)),
        "cost_mean": float(cost.mean()),
        "gross_hedging_error_rmse": float(np.sqrt(np.mean(np.square(error)))),
        "gross_hedging_error_mae": float(np.mean(np.abs(error))),
    }
    if "utility" in result:
        metrics["expected_training_utility"] = float(
            _as_numpy(result["utility"]).reshape(-1).mean()
        )
    if "actions" in result:
        actions = _as_numpy(result["actions"]).astype(float)
        upper = np.asarray(market.ubnd_a, dtype=float)
        lower = np.asarray(market.lbnd_a, dtype=float)
        scale = np.maximum(upper - lower, 1e-8)
        near = (np.abs(actions - upper) <= 0.05 * scale) | (
            np.abs(actions - lower) <= 0.05 * scale
        )
        metrics["trade_bound_occupancy"] = float(near.mean())
        metrics["path_touches_trade_bound"] = float(
            near.any(axis=(1, 2)).mean()
        )
        metrics["action_abs_mean"] = float(np.abs(actions).mean())
    return metrics


def analytical_black_scholes_result(world):
    if world.nInst != 1:
        raise ValueError("The analytical Black-Scholes baseline is spot-only")
    spot = np.asarray(world.details.spot_all[:, :-1], dtype=np.float64)
    terminal = np.asarray(world.details.spot_all[:, -1], dtype=np.float64)
    time_left = np.asarray(
        world.data.features.per_step.time_left, dtype=np.float64
    )
    volatility = np.asarray(world.details.rvol, dtype=np.float64)
    denominator = np.maximum(volatility * np.sqrt(time_left), 1e-12)
    d1 = (
        np.log(np.maximum(spot, 1e-12))
        + 0.5 * np.square(volatility) * time_left
    ) / denominator
    target = norm.cdf(d1)
    previous = np.concatenate(
        [np.zeros((target.shape[0], 1)), target[:, :-1]], axis=1
    )
    actions = target - previous
    actions = np.clip(actions, -5.0, 5.0)
    deltas = np.cumsum(actions, axis=1)
    hedges = np.asarray(world.data.market.hedges, dtype=np.float64)[:, :, 0]
    costs = np.asarray(world.data.market.cost, dtype=np.float64)[:, :, 0]
    pnl = np.sum(actions * hedges, axis=1)
    cost = np.sum(np.abs(actions) * costs, axis=1)
    payoff = np.asarray(world.data.market.payoff, dtype=np.float64).reshape(-1)
    gains = payoff + pnl - cost
    return {
        "payoff": torch.tensor(payoff, dtype=torch.float32),
        "pnl": torch.tensor(pnl, dtype=torch.float32),
        "cost": torch.tensor(cost, dtype=torch.float32),
        "gains": torch.tensor(gains, dtype=torch.float32),
        "actions": torch.tensor(actions[:, :, None], dtype=torch.float32),
        "deltas": torch.tensor(deltas[:, :, None], dtype=torch.float32),
    }


def unhedged_result(world):
    payoff = np.asarray(world.data.market.payoff, dtype=np.float32).reshape(-1)
    n, steps, instruments = np.asarray(world.data.market.hedges).shape
    zeros = np.zeros((n,), dtype=np.float32)
    paths = np.zeros((n, steps, instruments), dtype=np.float32)
    return {
        "payoff": torch.from_numpy(payoff),
        "pnl": torch.from_numpy(zeros),
        "cost": torch.from_numpy(zeros),
        "gains": torch.from_numpy(payoff.copy()),
        "actions": torch.from_numpy(paths),
        "deltas": torch.from_numpy(paths.copy()),
    }


def _prototype_count(scenario):
    return 100 if scenario == "black_scholes" else 500


def _ensure_vanilla_source(
    *, root, scenario, seed, world, training, n_prototypes, repo_root
):
    root = Path(root)
    source = _fit_or_load(
        artifact_dir=root / "vanilla_deep_hedging",
        model_name="vanilla_deep_hedging",
        world=world,
        model=_vanilla_model_config(),
        training=training,
        prototype_path=None,
        repo_root=repo_root,
    )
    source_state_path = root / "vanilla_deep_hedging" / "gym_state.pt"
    extraction_contract = {
        "schema": "moving_protohedge.v9.prototype_source.v1",
        "source_state_sha256": sha256_file(source_state_path),
        "scenario": str(scenario),
        "seed": int(seed),
        "n_prototypes": int(n_prototypes),
        "feature_names": sorted(V9_FEATURES),
        "code_sha256": v9_code_fingerprint(repo_root),
    }
    extraction_hash = _json_hash(extraction_contract)
    prototype_path = root / f"training_only_prototypes_k{int(n_prototypes)}.pkl"
    payload = None
    if prototype_path.exists():
        try:
            with open(prototype_path, "rb") as handle:
                candidate = pickle.load(handle)
            validate_prototype_payload(candidate)
            if candidate.get("v9_extraction_contract_sha256") == extraction_hash:
                payload = candidate
        except (OSError, EOFError, ValueError, TypeError, pickle.UnpicklingError):
            payload = None

    if payload is None:
        if source.get("training_result") is not None:
            source_result = source["training_result"]
        else:
            source_result = evaluate_gym_in_batches(
                source["gym"], source["train_data"], batch_size=2048,
                return_paths=True,
            )
        payload = build_prototype_payload(
            world=source["world"],
            result=source_result,
            n_prototypes=int(n_prototypes),
            feature_names=V9_FEATURES,
            random_state=int(seed),
            max_points=None,
        )
        payload["v9_source_partition"] = "training_only"
        payload["v9_scenario"] = str(scenario)
        payload["v9_seed"] = int(seed)
        payload["v9_extraction_contract"] = extraction_contract
        payload["v9_extraction_contract_sha256"] = extraction_hash
        save_prototype_payload(payload, prototype_path)
    validate_prototype_payload(payload)
    return source, prototype_path, payload


def _validation_result(fitted, batch_size=1024):
    if fitted.get("val_result") is not None:
        return fitted["val_result"]
    return evaluate_gym_in_batches(
        fitted["gym"], fitted["val_data"], batch_size=batch_size,
        return_paths=True,
    )


def _prototype_training_metrics(agent):
    if not hasattr(agent, "prototypes"):
        return {}
    prototypes = agent.prototypes.detach().cpu().numpy()
    initial = agent.initial_prototypes.detach().cpu().numpy()
    drift = np.linalg.norm(prototypes - initial, axis=1)
    actions = agent.prototype_actions.detach().cpu().numpy()
    return {
        "prototype_drift_mean": float(drift.mean()),
        "prototype_drift_max": float(drift.max()),
        "prototype_action_std": float(actions.std()),
    }


def v9_development_grid(limit=None):
    rows = []
    for anchor, lr_scale, unfreeze in itertools.product(
        V9_ANCHOR_GRID, V9_PROTOTYPE_LR_GRID, V9_UNFREEZE_GRID
    ):
        identifier = (
            f"a{anchor:.0e}_lr{lr_scale:.2f}_u{int(unfreeze):03d}"
            .replace("+", "")
            .replace(".", "p")
        )
        rows.append(
            {
                "config_id": identifier,
                "anchor_weight": float(anchor),
                "prototype_lr_scale": float(lr_scale),
                "unfreeze_epoch": int(unfreeze),
            }
        )
    if limit is not None:
        rows = rows[: int(limit)]
    return rows


def _run_development_stage(
    *,
    output_root,
    stage,
    seeds,
    specs,
    epochs,
    train_samples,
    val_samples,
    repo_root,
):
    output_root = Path(output_root)
    result_path = output_root / f"{stage}_validation_results.csv"
    for seed_value in seeds:
        seed = int(seed_value)
        context_root = output_root / stage / f"seed_{seed}"
        world = _training_world(
            "black_scholes", seed, train_samples, val_samples
        )
        vanilla_training = _training_config(
            seed, epochs, 32, selection_min_epoch=1
        )
        source, prototype_path, _ = _ensure_vanilla_source(
            root=context_root,
            scenario="black_scholes",
            seed=seed,
            world=world,
            training=vanilla_training,
            n_prototypes=100,
            repo_root=repo_root,
        )
        vanilla_val = _validation_result(source)
        rows = [{
            "stage": stage,
            "seed": seed,
            "model": "vanilla_deep_hedging",
            "config_id": "vanilla",
            "baseline": "",
            **v9_result_metrics(vanilla_val, source["val_world"].data.market),
            "selected_epoch": source["metadata"]["selected_epoch"],
        }]
        _upsert_csv(rows, result_path, ["stage", "seed", "model", "config_id"])

        unfreeze_values = sorted({int(spec["unfreeze_epoch"]) for spec in specs})
        for unfreeze in unfreeze_values:
            name = f"proto_static_schedule_u{unfreeze:03d}"
            training = _training_config(
                seed,
                epochs,
                32,
                selection_min_epoch=unfreeze + 1,
                anchor_weight=1e-3,
            )
            fitted = _fit_or_load(
                artifact_dir=context_root / name,
                model_name=name,
                world=world,
                model=_prototype_model_config(
                    prototype_path, learn_prototypes=False
                ),
                training=training,
                prototype_path=prototype_path,
                repo_root=repo_root,
            )
            validation = _validation_result(fitted)
            row = {
                "stage": stage,
                "seed": seed,
                "model": name,
                "config_id": f"static_u{unfreeze:03d}",
                "baseline": "",
                "unfreeze_epoch": unfreeze,
                **v9_result_metrics(validation, fitted["val_world"].data.market),
                **_prototype_training_metrics(fitted["gym"].agent),
                "selected_epoch": fitted["metadata"]["selected_epoch"],
            }
            _upsert_csv([row], result_path, ["stage", "seed", "model", "config_id"])
            del fitted, validation
            gc.collect()

        for spec in specs:
            name = f"moving_{spec['config_id']}"
            baseline = f"proto_static_schedule_u{int(spec['unfreeze_epoch']):03d}"
            training = _training_config(
                seed,
                epochs,
                32,
                selection_min_epoch=int(spec["unfreeze_epoch"]) + 1,
                learn_prototypes=True,
                anchor_weight=float(spec["anchor_weight"]),
                prototype_lr_scale=float(spec["prototype_lr_scale"]),
                unfreeze_epoch=int(spec["unfreeze_epoch"]),
            )
            fitted = _fit_or_load(
                artifact_dir=context_root / name,
                model_name=name,
                world=world,
                model=_prototype_model_config(
                    prototype_path, learn_prototypes=True
                ),
                training=training,
                prototype_path=prototype_path,
                repo_root=repo_root,
            )
            validation = _validation_result(fitted)
            row = {
                "stage": stage,
                "seed": seed,
                "model": name,
                "config_id": spec["config_id"],
                "baseline": baseline,
                **spec,
                **v9_result_metrics(validation, fitted["val_world"].data.market),
                **_prototype_training_metrics(fitted["gym"].agent),
                "selected_epoch": fitted["metadata"]["selected_epoch"],
            }
            _upsert_csv([row], result_path, ["stage", "seed", "model", "config_id"])
            del fitted, validation
            gc.collect()
        del source
        gc.collect()
    return pd.read_csv(result_path)


def rank_v9_development(results, *, expected_seeds=None):
    moving = results[
        results["model"].astype(str).str.startswith("moving_")
    ].copy()
    static = results[results["model"].astype(str).str.startswith(
        "proto_static_schedule"
    )][["seed", "model", "gains_cvar50", "gains_cvar05"]].copy()
    paired = moving.merge(
        static,
        left_on=["seed", "baseline"],
        right_on=["seed", "model"],
        suffixes=("", "_static"),
        validate="many_to_one",
    )
    paired["paired_cvar50_gap"] = (
        paired["gains_cvar50"] - paired["gains_cvar50_static"]
    )
    paired["paired_cvar05_gap"] = (
        paired["gains_cvar05"] - paired["gains_cvar05_static"]
    )
    ranking = (
        paired.groupby(
            ["config_id", "anchor_weight", "prototype_lr_scale", "unfreeze_epoch"],
            as_index=False,
        )
        .agg(
            n_seeds=("seed", "nunique"),
            mean_paired_cvar50_gap=("paired_cvar50_gap", "mean"),
            median_paired_cvar50_gap=("paired_cvar50_gap", "median"),
            minimum_paired_cvar50_gap=("paired_cvar50_gap", "min"),
            cvar50_win_rate=("paired_cvar50_gap", lambda x: float(np.mean(x > 0.0))),
            mean_paired_cvar05_gap=("paired_cvar05_gap", "mean"),
            mean_prototype_drift=("prototype_drift_mean", "mean"),
        )
    )
    if expected_seeds is not None:
        ranking = ranking[ranking["n_seeds"].eq(len(tuple(expected_seeds)))]
    return ranking.sort_values(
        ["mean_paired_cvar50_gap", "median_paired_cvar50_gap", "mean_paired_cvar05_gap", "config_id"],
        ascending=[False, False, False, True],
    ).reset_index(drop=True)


def run_v9_development(*, output_root, profile="large", repo_root=None):
    repo_root = find_repo_root(repo_root)
    output_root = Path(output_root).resolve() / "development"
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = v9_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    dev = cfg["development"]
    grid = v9_development_grid(dev.get("grid_limit"))
    if cfg["name"] == "smoke":
        # Smoke runs exercise movement and projection within a few epochs; the
        # scientific profiles retain the preregistered 10/50/100 epoch grid.
        for index, spec in enumerate(grid):
            spec["unfreeze_epoch"] = 1
            spec["config_id"] = f"smoke_{index:02d}"
    _guard_json(
        {"profile": cfg["name"], "grid": grid, "code_sha256": v9_code_fingerprint(repo_root)},
        output_root / "development_contract.json",
        "V9 development contract",
    )

    screen = _run_development_stage(
        output_root=output_root,
        stage="screen",
        seeds=dev["screen_seeds"],
        specs=grid,
        epochs=dev["screen_epochs"],
        train_samples=dev["screen_train_samples"],
        val_samples=dev["screen_val_samples"],
        repo_root=repo_root,
    )
    screen_ranking = rank_v9_development(
        screen, expected_seeds=dev["screen_seeds"]
    )
    if len(screen_ranking) < int(dev["promote"]):
        raise RuntimeError("The V9 screen is incomplete; not enough settings can be promoted")
    promoted = screen_ranking.head(int(dev["promote"]))[
        ["config_id", "anchor_weight", "prototype_lr_scale", "unfreeze_epoch"]
    ].to_dict("records")
    _guard_json(
        promoted,
        output_root / "promoted_settings.json",
        "V9 promoted setting list",
    )
    _atomic_csv(screen_ranking, output_root / "screen_ranking.csv")

    promotion = _run_development_stage(
        output_root=output_root,
        stage="promotion",
        seeds=dev["promotion_seeds"],
        specs=promoted,
        epochs=dev["promotion_epochs"],
        train_samples=dev["promotion_train_samples"],
        val_samples=dev["promotion_val_samples"],
        repo_root=repo_root,
    )
    promotion_ranking = rank_v9_development(
        promotion, expected_seeds=dev["promotion_seeds"]
    )
    if promotion_ranking.empty:
        raise RuntimeError("The V9 promotion stage is incomplete")
    _atomic_csv(promotion_ranking, output_root / "promotion_ranking.csv")
    winner = promotion_ranking.iloc[0].to_dict()
    selection = {
        "schema": "moving_protohedge.v9.selection.v1",
        "selected_config_id": winner["config_id"],
        "anchor_weight": float(winner["anchor_weight"]),
        "prototype_lr_scale": float(winner["prototype_lr_scale"]),
        "unfreeze_epoch": int(winner["unfreeze_epoch"]),
        "selection_metric": "equal-seed mean paired validation CVaR50 gap",
        "mean_paired_cvar50_gap": float(winner["mean_paired_cvar50_gap"]),
        "median_paired_cvar50_gap": float(winner["median_paired_cvar50_gap"]),
        "n_promotion_seeds": int(winner["n_seeds"]),
    }
    _guard_json(selection, output_root / "locked_selection.json", "V9 selection")
    return {
        "screen_results": screen,
        "screen_ranking": screen_ranking,
        "promotion_results": promotion,
        "promotion_ranking": promotion_ranking,
        "selection": selection,
    }


def v9_confirmation_model_specs(
    selection,
    confirmation,
    *,
    include_encoder_controls=True,
    include_projection_frozen_controls=True,
):
    """Return architecture-matched confirmation and sensitivity controls."""
    epochs = int(confirmation["epochs"])
    batch_size = int(confirmation["batch_size"])
    unfreeze = int(selection["unfreeze_epoch"])
    projection_epoch = int(confirmation["projection_epoch"])
    if projection_epoch <= unfreeze or projection_epoch >= epochs:
        raise ValueError(
            "The confirmation projection epoch must be after unfreezing and before training ends"
        )
    anchor = float(selection["anchor_weight"])
    lr_scale = float(selection["prototype_lr_scale"])

    def training(*, moving, selection_epoch=projection_epoch,
                 project_epoch=None, freeze_projection=None):
        return _training_config(
            0,
            epochs,
            batch_size,
            selection_min_epoch=int(selection_epoch),
            learn_prototypes=bool(moving),
            anchor_weight=anchor,
            prototype_lr_scale=lr_scale if moving else 1.0,
            unfreeze_epoch=unfreeze if moving else 0,
            projection_epoch=project_epoch,
            projection_freeze_epoch=freeze_projection,
        )

    specs = [
        {
            "name": "proto_static_original",
            "baseline": "vanilla_deep_hedging",
            "model": {"variant": "standard", "moving": False, "projection": "learned"},
            "training": _training_config(
                0, epochs, batch_size, selection_min_epoch=1
            ),
            "role": "published_static_parity",
            "control_only": False,
        },
        {
            "name": "proto_static_schedule",
            "baseline": "proto_static_original",
            "model": {"variant": "standard", "moving": False, "projection": "learned"},
            "training": training(moving=False),
            "role": "architecture_and_schedule_matched_static",
            "control_only": False,
        },
        {
            "name": "moving_free_selected",
            "baseline": "proto_static_schedule",
            "model": {"variant": "standard", "moving": True, "projection": "learned"},
            "training": training(moving=True),
            "role": "primary_moving_candidate",
            "control_only": False,
        },
        {
            "name": "moving_projected_selected",
            "baseline": "proto_static_schedule",
            "model": {"variant": "projected", "moving": True, "projection": "learned"},
            "training": training(
                moving=True, project_epoch=projection_epoch
            ),
            "role": "observed_state_projection_candidate",
            "control_only": False,
        },
        {
            "name": "moving_convex_hull_selected",
            "baseline": "proto_static_schedule",
            "model": {"variant": "manifold", "moving": True, "projection": "learned"},
            "training": training(moving=True),
            "role": "local_convex_hull_candidate",
            "control_only": False,
        },
    ]
    if include_encoder_controls:
        specs.extend(
            [
                {
                    "name": "proto_static_paper_encoder",
                    "baseline": "proto_static_schedule",
                    "model": {"variant": "standard", "moving": False, "projection": "paper_single"},
                    "training": training(moving=False),
                    "role": "paper_stated_single_encoder_control",
                    "control_only": True,
                },
                {
                    "name": "moving_paper_encoder",
                    "baseline": "proto_static_paper_encoder",
                    "model": {"variant": "standard", "moving": True, "projection": "paper_single"},
                    "training": training(moving=True),
                    "role": "paper_stated_single_encoder_movement",
                    "control_only": True,
                },
            ]
        )
    if include_projection_frozen_controls:
        specs.extend(
            [
                {
                    "name": "proto_static_projection_frozen",
                    "baseline": "proto_static_schedule",
                    "model": {"variant": "standard", "moving": False, "projection": "learned"},
                    "training": training(
                        moving=False, freeze_projection=unfreeze
                    ),
                    "role": "projection_frozen_static_control",
                    "control_only": True,
                },
                {
                    "name": "moving_projection_frozen",
                    "baseline": "proto_static_projection_frozen",
                    "model": {"variant": "standard", "moving": True, "projection": "learned"},
                    "training": training(
                        moving=True, freeze_projection=unfreeze
                    ),
                    "role": "projection_frozen_movement_control",
                    "control_only": True,
                },
            ]
        )
    return specs


def _with_training_seed(training, seed):
    result = copy.deepcopy(training)
    result["seed"] = int(seed)
    return result


def _evaluation_ready(root, contract):
    root = Path(root)
    metadata_path = root / "metadata.json"
    metrics_path = root / "metrics.json"
    paths_path = root / "paths.npz"
    if not (metadata_path.exists() and metrics_path.exists() and paths_path.exists()):
        return False
    try:
        metadata = json.loads(metadata_path.read_text())
        return bool(
            metadata.get("schema") == V9_EVALUATION_SCHEMA
            and metadata.get("contract_sha256") == _json_hash(contract)
            and metadata.get("paths_sha256") == sha256_file(paths_path)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _compact_path_arrays(result):
    payoff = _as_numpy(result["payoff"]).reshape(-1).astype(np.float32)
    pnl = _as_numpy(result["pnl"]).reshape(-1).astype(np.float32)
    cost = _as_numpy(result["cost"]).reshape(-1).astype(np.float32)
    gains = _as_numpy(result["gains"]).reshape(-1).astype(np.float32)
    return {
        "gains": gains,
        "cost": cost,
        "gross_hedging_error": (payoff + pnl).astype(np.float32),
    }


def _evaluate_cached(
    *,
    root,
    model_name,
    scenario,
    environment,
    world_config,
    state_sha256,
    strategy,
    gym=None,
    batch_size=2048,
    repo_root=None,
):
    root = Path(root)
    contract = {
        "model": model_name,
        "scenario": scenario,
        "environment": environment,
        "world": world_config,
        "state_sha256": state_sha256,
        "strategy": strategy,
        "code_sha256": v9_code_fingerprint(repo_root),
    }
    if _evaluation_ready(root, contract):
        metrics = json.loads((root / "metrics.json").read_text())
        return metrics, root / "paths.npz"

    world = SimpleWorld_Spot_ATM(world_config)
    if strategy == "neural":
        if gym is None:
            raise ValueError("Neural evaluation requires a fitted gym")
        result = evaluate_gym_in_batches(
            gym,
            torchCast(world.torch_data),
            batch_size=int(batch_size),
            return_paths=False,
        )
    elif strategy == "unhedged":
        result = unhedged_result(world)
    elif strategy == "analytical_black_scholes":
        result = analytical_black_scholes_result(world)
    else:
        raise KeyError(f"Unknown V9 evaluation strategy '{strategy}'")
    metrics = v9_result_metrics(result, world.data.market)
    arrays = _compact_path_arrays(result)
    root.mkdir(parents=True, exist_ok=True)
    paths_path = root / "paths.npz"
    temporary = root / "paths.npz.tmp"
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(paths_path)
    _write_json_atomic(metrics, root / "metrics.json")
    _write_json_atomic(
        {
            "schema": V9_EVALUATION_SCHEMA,
            "contract": contract,
            "contract_sha256": _json_hash(contract),
            "paths_sha256": sha256_file(paths_path),
        },
        root / "metadata.json",
    )
    del result, world
    gc.collect()
    return metrics, paths_path


def _quantile_bins(values, bins=5):
    values = np.asarray(values, dtype=float).reshape(-1)
    if np.unique(values).size < 2:
        return np.zeros(values.size, dtype=np.int64)
    ranks = pd.Series(values).rank(method="average", pct=True).to_numpy()
    return np.minimum((ranks * int(bins)).astype(np.int64), int(bins) - 1)


def _safe_correlation(left, right):
    left = np.asarray(left, dtype=float).reshape(-1)
    right = np.asarray(right, dtype=float).reshape(-1)
    valid = np.isfinite(left) & np.isfinite(right)
    if valid.sum() < 3 or np.std(left[valid]) < 1e-12 or np.std(right[valid]) < 1e-12:
        return np.nan
    return float(np.corrcoef(left[valid], right[valid])[0, 1])


def _mechanism_contract(model_name, scenario, seed, state_sha, world_config,
                        prototype_path, repo_root):
    return {
        "model": model_name,
        "scenario": scenario,
        "seed": int(seed),
        "state_sha256": state_sha,
        "world": world_config,
        "prototype_sha256": sha256_file(prototype_path),
        "code_sha256": v9_code_fingerprint(repo_root),
    }


def _mechanism_audit(
    *,
    root,
    model_name,
    scenario,
    seed,
    gym,
    prototype_payload,
    prototype_path,
    state_sha256,
    samples,
    batch_size,
    repo_root,
):
    root = Path(root)
    world_config = _evaluation_world(
        scenario, int(seed) + 40001, int(samples)
    )
    contract = _mechanism_contract(
        model_name, scenario, seed, state_sha256, world_config,
        prototype_path, repo_root,
    )
    metrics_path = root / "mechanism_metrics.json"
    contract_path = root / "mechanism_contract.json"
    if metrics_path.exists() and contract_path.exists():
        previous = json.loads(contract_path.read_text())
        if previous == _jsonable(contract):
            return json.loads(metrics_path.read_text())

    world = SimpleWorld_Spot_ATM(world_config)
    result = evaluate_gym_in_batches(
        gym,
        torchCast(world.torch_data),
        batch_size=int(batch_size),
        return_paths=True,
    )
    weights = _as_numpy(result["prototype_weights"]).astype(np.float64)
    actions = _as_numpy(result["actions"]).astype(np.float64)
    features = _as_numpy(result["agent_features"]).astype(np.float32)
    prototype_actions = _as_numpy(gym.agent.prototype_actions).astype(np.float64)
    reconstruction = np.einsum("ntk,ka->nta", weights, prototype_actions)
    decomposition_error = float(np.max(np.abs(actions - reconstruction)))

    global_usage = weights.mean(axis=(0, 1))
    usage_hhi = float(np.square(global_usage).sum())
    assignments = weights.argmax(axis=2)
    routing_total_variation = float(
        0.5 * np.abs(weights - global_usage.reshape(1, 1, -1)).sum(axis=2).mean()
    )
    flat_assignments = assignments.reshape(-1)
    nmis = []
    for column in range(features.shape[-1]):
        nmis.append(
            float(
                normalized_mutual_info_score(
                    _quantile_bins(features[:, :, column].reshape(-1)),
                    flat_assignments,
                )
            )
        )
    centered_actions = prototype_actions - np.sum(
        global_usage[:, None] * prototype_actions, axis=0, keepdims=True
    )
    used_action_std = float(
        np.sqrt(np.sum(global_usage[:, None] * np.square(centered_actions)))
    )

    prototypes = _as_numpy(gym.agent.prototypes).astype(np.float32)
    initial = _as_numpy(gym.agent.initial_prototypes).astype(np.float32)
    bank = np.asarray(prototype_payload["feature_bank"], dtype=np.float32)
    nearest = NearestNeighbors(n_neighbors=1).fit(bank)
    bank_distances, bank_indices = nearest.kneighbors(prototypes)
    bank_distances = bank_distances.reshape(-1)
    bank_indices = bank_indices.reshape(-1)
    drift = np.linalg.norm(prototypes - initial, axis=1)

    manifold_error = np.nan
    manifold_gate_min = np.nan
    manifold_gate_max = np.nan
    if getattr(gym.agent, "variant_name", "") == "manifold":
        local_bank = _as_numpy(gym.agent.anchor_bank)[
            _as_numpy(gym.agent.prototype_anchor_indices).astype(int)
        ]
        logits = _as_numpy(gym.agent.prototype_anchor_logits)
        logits = logits / float(gym.agent.anchor_temperature)
        logits = logits - logits.max(axis=1, keepdims=True)
        local_weights = np.exp(logits)
        local_weights /= local_weights.sum(axis=1, keepdims=True)
        mixture = np.sum(local_weights[:, :, None] * local_bank, axis=1)
        gate = np.clip(
            _as_numpy(gym.agent.prototype_movement_gate), 0.0, 1.0
        )[:, None]
        reconstructed = (1.0 - gate) * initial + gate * mixture
        manifold_error = float(np.max(np.abs(reconstructed - prototypes)))
        manifold_gate_min = float(gate.min())
        manifold_gate_max = float(gate.max())

    financial_delta_correlation = np.nan
    financial_delta_rmse = np.nan
    prototype_trade_correlation = np.nan
    if scenario == "black_scholes":
        spot = np.asarray(world.details.spot_all[:, :-1], dtype=float)
        time_left = np.asarray(world.data.features.per_step.time_left, dtype=float)
        volatility = np.asarray(world.details.rvol, dtype=float)
        d1 = (
            np.log(np.maximum(spot, 1e-12))
            + 0.5 * np.square(volatility) * time_left
        ) / np.maximum(volatility * np.sqrt(time_left), 1e-12)
        target = norm.cdf(d1)
        learned_delta = _as_numpy(result["deltas"])[:, :, 0]
        financial_delta_correlation = _safe_correlation(learned_delta, target)
        financial_delta_rmse = float(
            np.sqrt(np.mean(np.square(learned_delta - target)))
        )
        scaler = prototype_payload["scaler"]
        prototypes_raw = scaler.inverse_transform(prototypes)
        current_delta = prototypes_raw[:, 0]
        prototype_spot = prototypes_raw[:, 1]
        prototype_time = np.maximum(prototypes_raw[:, 2], 1e-12)
        vol = 0.2
        prototype_d1 = (
            np.log(np.maximum(prototype_spot, 1e-12))
            + 0.5 * vol * vol * prototype_time
        ) / (vol * np.sqrt(prototype_time))
        expected_trade = norm.cdf(prototype_d1) - current_delta
        prototype_trade_correlation = _safe_correlation(
            prototype_actions[:, 0], expected_trade
        )

    is_static = "static" in model_name
    is_projected = "projected" in model_name
    is_manifold = "convex_hull" in model_name
    if is_static or is_projected:
        realism_pass = bool(bank_distances.max() <= 1e-5)
    elif is_manifold:
        realism_pass = bool(
            np.isfinite(manifold_error)
            and manifold_error <= 1e-6
            and manifold_gate_min >= -1e-8
            and manifold_gate_max <= 1.0 + 1e-8
        )
    else:
        realism_pass = bool(
            bank_distances.mean() <= 0.25 and bank_distances.max() <= 1.0
        )
    traceability_pass = bool(decomposition_error <= 1e-6)
    state_dependent_pass = bool(routing_total_variation > 1e-3)
    nontrivial_actions_pass = bool(used_action_std > 1e-4)
    financial_coherence_pass = bool(
        scenario != "black_scholes"
        or (
            np.isfinite(financial_delta_correlation)
            and financial_delta_correlation >= 0.50
        )
    )

    metrics = {
        "scenario": scenario,
        "seed": int(seed),
        "model": model_name,
        "n_audit_paths": int(samples),
        "exact_decomposition_error_max": decomposition_error,
        "prototype_drift_mean": float(drift.mean()),
        "prototype_drift_max": float(drift.max()),
        "prototype_bank_distance_mean": float(bank_distances.mean()),
        "prototype_bank_distance_max": float(bank_distances.max()),
        "global_effective_prototypes": float(1.0 / max(usage_hhi, 1e-12)),
        "global_max_prototype_share": float(global_usage.max()),
        "global_hard_active_prototypes": int(np.unique(assignments).size),
        "episode_active_prototypes_mean": float(
            np.mean([np.unique(path).size for path in assignments])
        ),
        "prototype_switch_rate": float(
            np.mean(assignments[:, 1:] != assignments[:, :-1])
        ),
        "routing_total_variation_from_global": routing_total_variation,
        "routing_feature_nmi_mean": float(np.mean(nmis)),
        "routing_feature_nmi_max": float(np.max(nmis)),
        "usage_weighted_prototype_action_std": used_action_std,
        "prototype_action_std": float(prototype_actions.std()),
        "manifold_reconstruction_error_max": manifold_error,
        "manifold_gate_min": manifold_gate_min,
        "manifold_gate_max": manifold_gate_max,
        "financial_delta_correlation": financial_delta_correlation,
        "financial_delta_rmse": financial_delta_rmse,
        "prototype_trade_correlation": prototype_trade_correlation,
        "traceability_pass": traceability_pass,
        "case_realism_pass": realism_pass,
        "state_dependent_routing_pass": state_dependent_pass,
        "nontrivial_used_actions_pass": nontrivial_actions_pass,
        "financial_coherence_pass": financial_coherence_pass,
        "interpretability_preserved": bool(
            traceability_pass
            and realism_pass
            and state_dependent_pass
            and nontrivial_actions_pass
            and financial_coherence_pass
        ),
    }

    scaler = prototype_payload["scaler"]
    prototypes_raw = scaler.inverse_transform(prototypes)
    nearest_raw = scaler.inverse_transform(bank[bank_indices])
    top_indices = np.argsort(-global_usage)[: min(20, len(global_usage))]
    case_rows = []
    for rank, index in enumerate(top_indices, start=1):
        row = {
            "scenario": scenario,
            "seed": int(seed),
            "model": model_name,
            "rank": rank,
            "prototype_index": int(index),
            "usage": float(global_usage[index]),
            "nearest_training_state_index": int(bank_indices[index]),
            "nearest_training_state_distance": float(bank_distances[index]),
        }
        for column, value in enumerate(prototypes_raw[index]):
            row[f"prototype_raw_feature_{column}"] = float(value)
        for column, value in enumerate(nearest_raw[index]):
            row[f"nearest_raw_feature_{column}"] = float(value)
        for instrument, value in enumerate(prototype_actions[index]):
            row[f"prototype_action_{instrument}"] = float(value)
        case_rows.append(row)

    explanation_rows = []
    for path_index in range(min(3, weights.shape[0])):
        for step in (0, weights.shape[1] // 2, weights.shape[1] - 1):
            top = np.argsort(-weights[path_index, step])[:5]
            for rank, index in enumerate(top, start=1):
                explanation_rows.append(
                    {
                        "scenario": scenario,
                        "seed": int(seed),
                        "model": model_name,
                        "path": path_index,
                        "step": int(step),
                        "rank": rank,
                        "prototype_index": int(index),
                        "weight": float(weights[path_index, step, index]),
                        "prototype_action": json.dumps(
                            prototype_actions[index].tolist()
                        ),
                        "model_action": json.dumps(
                            actions[path_index, step].tolist()
                        ),
                        "reconstructed_action": json.dumps(
                            reconstruction[path_index, step].tolist()
                        ),
                    }
                )

    root.mkdir(parents=True, exist_ok=True)
    _atomic_csv(pd.DataFrame(case_rows), root / "top_prototype_cases.csv")
    _atomic_csv(pd.DataFrame(explanation_rows), root / "decision_traces.csv")
    snapshot_path = root / "prototype_snapshot.npz"
    with open(snapshot_path.with_suffix(".npz.tmp"), "wb") as handle:
        np.savez_compressed(
            handle,
            prototypes=prototypes,
            prototype_actions=prototype_actions.astype(np.float32),
            global_usage=global_usage.astype(np.float32),
        )
    snapshot_path.with_suffix(".npz.tmp").replace(snapshot_path)
    _write_json_atomic(metrics, metrics_path)
    _write_json_atomic(contract, contract_path)
    del result, world, weights, features
    gc.collect()
    return metrics


def _confirmation_contract(profile_cfg, selection, include_encoder_controls,
                           include_projection_frozen_controls, repo_root):
    return {
        "schema": "moving_protohedge.v9.confirmation_contract.v1",
        "profile": profile_cfg,
        "selection": selection,
        "include_encoder_controls": bool(include_encoder_controls),
        "include_projection_frozen_controls": bool(
            include_projection_frozen_controls
        ),
        "scenarios": ["black_scholes", "stochastic_volatility"],
        "evaluation_grids": {
            name: v9_evaluation_grid(name)
            for name in ("black_scholes", "stochastic_volatility")
        },
        "code_sha256": v9_code_fingerprint(repo_root),
    }


def run_v9_confirmation(
    *,
    output_root,
    selection=None,
    profile="large",
    repo_root=None,
    include_encoder_controls=True,
    include_projection_frozen_controls=True,
):
    repo_root = find_repo_root(repo_root)
    output_root = Path(output_root).resolve()
    confirmation_root = output_root / "confirmation"
    confirmation_root.mkdir(parents=True, exist_ok=True)
    profile_cfg = v9_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    confirmation = profile_cfg["confirmation"]
    if selection is None:
        selection_path = output_root / "development" / "locked_selection.json"
        if not selection_path.exists():
            raise FileNotFoundError("Run V9 development before confirmation")
        selection = json.loads(selection_path.read_text())
    contract = _confirmation_contract(
        profile_cfg,
        selection,
        include_encoder_controls,
        include_projection_frozen_controls,
        repo_root,
    )
    _guard_json(
        contract,
        confirmation_root / "confirmation_contract.json",
        "V9 confirmation contract",
    )
    specs = v9_confirmation_model_specs(
        selection,
        confirmation,
        include_encoder_controls=include_encoder_controls,
        include_projection_frozen_controls=include_projection_frozen_controls,
    )
    result_path = confirmation_root / "confirmation_results.csv"
    mechanism_path = confirmation_root / "mechanism_results.csv"

    for scenario in ("black_scholes", "stochastic_volatility"):
        n_prototypes = _prototype_count(scenario)
        environments = v9_evaluation_grid(scenario)
        for seed_value in confirmation["seeds"]:
            seed = int(seed_value)
            context_root = confirmation_root / scenario / f"seed_{seed}"
            world = _training_world(
                scenario,
                seed,
                confirmation["train_samples"],
                confirmation["val_samples"],
            )
            vanilla_training = _training_config(
                seed,
                confirmation["epochs"],
                confirmation["batch_size"],
                selection_min_epoch=1,
            )
            source, prototype_path, prototype_payload = _ensure_vanilla_source(
                root=context_root,
                scenario=scenario,
                seed=seed,
                world=world,
                training=vanilla_training,
                n_prototypes=n_prototypes,
                repo_root=repo_root,
            )

            for environment, shift in environments.items():
                test_world = _evaluation_world(
                    scenario,
                    seed + 30001,
                    confirmation["test_samples"],
                    shift,
                )
                baseline_names = ["unhedged"]
                if scenario == "black_scholes":
                    baseline_names.append("analytical_black_scholes")
                for baseline_name in baseline_names:
                    strategy = (
                        "unhedged"
                        if baseline_name == "unhedged"
                        else "analytical_black_scholes"
                    )
                    metrics, path_file = _evaluate_cached(
                        root=context_root / "evaluations" / environment / baseline_name,
                        model_name=baseline_name,
                        scenario=scenario,
                        environment=environment,
                        world_config=test_world,
                        state_sha256="deterministic_baseline",
                        strategy=strategy,
                        batch_size=confirmation["evaluation_batch_size"],
                        repo_root=repo_root,
                    )
                    _upsert_csv(
                        [{
                            "scenario": scenario,
                            "environment": environment,
                            "seed": seed,
                            "model": baseline_name,
                            "baseline": "",
                            "role": "classical_baseline",
                            "n_prototypes": 0,
                            "selected_epoch": np.nan,
                            "artifact_dir": "",
                            "path_file": str(path_file),
                            **metrics,
                        }],
                        result_path,
                        ["scenario", "environment", "seed", "model"],
                    )

            neural_contexts = [
                {
                    "name": "vanilla_deep_hedging",
                    "baseline": "unhedged",
                    "role": "black_box_benchmark",
                    "fitted": source,
                    "artifact_dir": context_root / "vanilla_deep_hedging",
                    "is_proto": False,
                }
            ]
            for spec in specs:
                if (
                    spec["control_only"]
                    and seed not in set(map(int, confirmation["control_seeds"]))
                ):
                    continue
                model = _prototype_model_config(
                    prototype_path,
                    learn_prototypes=spec["model"]["moving"],
                    proto_variant=spec["model"]["variant"],
                    projection_mode=spec["model"]["projection"],
                )
                training = _with_training_seed(spec["training"], seed)
                artifact_dir = context_root / spec["name"]
                fitted = _fit_or_load(
                    artifact_dir=artifact_dir,
                    model_name=spec["name"],
                    world=world,
                    model=model,
                    training=training,
                    prototype_path=prototype_path,
                    repo_root=repo_root,
                )
                neural_contexts.append(
                    {
                        **spec,
                        "fitted": fitted,
                        "artifact_dir": artifact_dir,
                        "is_proto": True,
                    }
                )

            for context in neural_contexts:
                fitted = context["fitted"]
                state_path = Path(context["artifact_dir"]) / "gym_state.pt"
                state_hash = sha256_file(state_path)
                for environment, shift in environments.items():
                    test_world = _evaluation_world(
                        scenario,
                        seed + 30001,
                        confirmation["test_samples"],
                        shift,
                    )
                    metrics, path_file = _evaluate_cached(
                        root=context_root / "evaluations" / environment / context["name"],
                        model_name=context["name"],
                        scenario=scenario,
                        environment=environment,
                        world_config=test_world,
                        state_sha256=state_hash,
                        strategy="neural",
                        gym=fitted["gym"],
                        batch_size=confirmation["evaluation_batch_size"],
                        repo_root=repo_root,
                    )
                    _upsert_csv(
                        [{
                            "scenario": scenario,
                            "environment": environment,
                            "seed": seed,
                            "model": context["name"],
                            "baseline": context["baseline"],
                            "role": context["role"],
                            "n_prototypes": n_prototypes if context["is_proto"] else 0,
                            "selected_epoch": fitted["metadata"]["selected_epoch"],
                            "completed_epochs": fitted["metadata"]["completed_epochs"],
                            "artifact_dir": str(context["artifact_dir"]),
                            "path_file": str(path_file),
                            **metrics,
                        }],
                        result_path,
                        ["scenario", "environment", "seed", "model"],
                    )

                if context["is_proto"]:
                    mechanism_root = context_root / "mechanism" / context["name"]
                    mechanism = _mechanism_audit(
                        root=mechanism_root,
                        model_name=context["name"],
                        scenario=scenario,
                        seed=seed,
                        gym=fitted["gym"],
                        prototype_payload=prototype_payload,
                        prototype_path=prototype_path,
                        state_sha256=state_hash,
                        samples=confirmation["audit_samples"],
                        batch_size=confirmation["audit_batch_size"],
                        repo_root=repo_root,
                    )
                    mechanism["snapshot_path"] = str(
                        mechanism_root / "prototype_snapshot.npz"
                    )
                    _upsert_csv(
                        [mechanism],
                        mechanism_path,
                        ["scenario", "seed", "model"],
                    )
                if context["name"] != "vanilla_deep_hedging":
                    del fitted
                    gc.collect()
            del source
            gc.collect()

    return {
        "results": pd.read_csv(result_path),
        "mechanism": pd.read_csv(mechanism_path),
        "specs": specs,
        "selection": selection,
    }


def v9_context_effects(results):
    """Pair every candidate with its prespecified architecture-matched baseline."""
    rows = []
    metric_columns = (
        "gains_cvar50",
        "gains_cvar05",
        "gains_cvar01",
        "gains_mean",
        "gross_hedging_error_rmse",
        "cost_mean",
        "shortfall_probability",
        "trade_bound_occupancy",
    )
    for candidate_row in (
        results[["model", "baseline"]].drop_duplicates().itertuples(index=False)
    ):
        candidate = str(candidate_row.model)
        baseline = str(candidate_row.baseline)
        if not baseline or baseline == "nan":
            continue
        left = results[results["model"].eq(candidate)]
        right = results[results["model"].eq(baseline)]
        keys = ["scenario", "environment", "seed"]
        available = [column for column in metric_columns if column in results]
        paired = left[keys + available].merge(
            right[keys + available],
            on=keys,
            suffixes=("_candidate", "_baseline"),
            validate="one_to_one",
        )
        for row in paired.itertuples(index=False):
            values = row._asdict()
            record = {
                "scenario": row.scenario,
                "environment": row.environment,
                "seed": int(row.seed),
                "candidate": candidate,
                "baseline": baseline,
            }
            for metric in available:
                raw_gap = float(
                    values[f"{metric}_candidate"] - values[f"{metric}_baseline"]
                )
                record[f"{metric}_gap"] = raw_gap
                if metric in {
                    "gross_hedging_error_rmse",
                    "cost_mean",
                    "shortfall_probability",
                    "trade_bound_occupancy",
                }:
                    record[f"{metric}_favorable_gap"] = -raw_gap
                else:
                    record[f"{metric}_favorable_gap"] = raw_gap
            rows.append(record)
    return pd.DataFrame(rows)


def summarize_v9_effects(results, *, output_root=None):
    contexts = v9_context_effects(results)
    if contexts.empty:
        return {"contexts": contexts, "aggregate": pd.DataFrame()}
    metrics = [
        column
        for column in contexts.columns
        if column.endswith("_gap") and not column.endswith("_favorable_gap")
    ]
    rows = []
    keys = ["scenario", "environment", "candidate", "baseline"]
    for values, frame in contexts.groupby(keys, sort=True):
        record = {
            **dict(zip(keys, values)),
            "n_seeds": int(frame["seed"].nunique()),
        }
        for metric in metrics:
            data = frame[metric].to_numpy(float)
            record[f"mean_{metric}"] = float(np.mean(data))
            record[f"median_{metric}"] = float(np.median(data))
            record[f"minimum_{metric}"] = float(np.min(data))
            favorable = (
                -data
                if metric.startswith(
                    (
                        "gross_hedging_error_rmse",
                        "cost_mean",
                        "shortfall_probability",
                        "trade_bound_occupancy",
                    )
                )
                else data
            )
            record[f"{metric}_favorable_win_rate"] = float(
                np.mean(favorable > 0.0)
            )
        rows.append(record)
    aggregate = pd.DataFrame(rows)
    tables = {"contexts": contexts, "aggregate": aggregate}
    if output_root is not None:
        root = Path(output_root)
        _atomic_csv(contexts, root / "effect_contexts.csv")
        _atomic_csv(aggregate, root / "effect_aggregate.csv")
    return tables


def _expected_shortfall_from_counts(values, counts, alpha):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    counts = np.asarray(counts)
    n = values.size
    tail = max(1, int(math.ceil(float(alpha) * n)))
    order = np.argsort(values)
    sorted_values = values[order]
    ordered_counts = counts[:, order]
    cumulative = np.cumsum(ordered_counts, axis=1)
    before = cumulative - ordered_counts
    take = np.minimum(
        ordered_counts,
        np.maximum(tail - before, 0),
    )
    return np.sum(take * sorted_values.reshape(1, -1), axis=1) / float(tail)


def _paired_path_bootstrap(candidate, baseline, repeats, rng, chunk_size=20):
    candidate = np.asarray(candidate, dtype=np.float64).reshape(-1)
    baseline = np.asarray(baseline, dtype=np.float64).reshape(-1)
    if candidate.shape != baseline.shape:
        raise ValueError("Paired V9 path arrays do not align")
    n = candidate.size
    probability = np.full(n, 1.0 / float(n), dtype=np.float64)
    output = {
        "gains_cvar50_gap": np.empty(int(repeats), dtype=np.float64),
        "gains_cvar05_gap": np.empty(int(repeats), dtype=np.float64),
        "gains_cvar01_gap": np.empty(int(repeats), dtype=np.float64),
        "gains_mean_gap": np.empty(int(repeats), dtype=np.float64),
    }
    for start in range(0, int(repeats), int(chunk_size)):
        stop = min(start + int(chunk_size), int(repeats))
        counts = rng.multinomial(n, probability, size=stop - start)
        output["gains_mean_gap"][start:stop] = (
            counts @ (candidate - baseline)
        ) / float(n)
        for alpha, name in (
            (0.50, "gains_cvar50_gap"),
            (0.05, "gains_cvar05_gap"),
            (0.01, "gains_cvar01_gap"),
        ):
            output[name][start:stop] = (
                _expected_shortfall_from_counts(candidate, counts, alpha)
                - _expected_shortfall_from_counts(baseline, counts, alpha)
            )
    return output


def _load_path_gains(path):
    with np.load(path) as payload:
        return np.asarray(payload["gains"], dtype=np.float64)


def run_v9_paired_inference(
    results,
    *,
    output_root,
    repeats=1000,
    random_state=20260815,
    environments=("matched",),
):
    """Nested path/seed bootstrap that recomputes nonlinear CVaR outcomes."""
    selected = results[results["environment"].isin(tuple(environments))].copy()
    output_root = Path(output_root)
    contract_rows = selected[
        ["scenario", "environment", "seed", "model", "baseline", "path_file"]
    ].sort_values(["scenario", "environment", "seed", "model"])
    contract = {
        "repeats": int(repeats),
        "random_state": int(random_state),
        "environments": list(environments),
        "paths": [
            {
                **row._asdict(),
                "path_sha256": sha256_file(row.path_file),
            }
            for row in contract_rows.itertuples(index=False)
        ],
    }
    contract_path = output_root / "paired_inference_contract.json"
    summary_path = output_root / "paired_inference_summary.csv"
    contexts_path = output_root / "paired_inference_contexts.csv"
    if contract_path.exists() and summary_path.exists() and contexts_path.exists():
        if json.loads(contract_path.read_text()) == _jsonable(contract):
            return {
                "summary": pd.read_csv(summary_path),
                "contexts": pd.read_csv(contexts_path),
            }
    pairs = selected[["model", "baseline"]].drop_duplicates()
    summary_rows = []
    context_rows = []
    rng = np.random.default_rng(int(random_state))

    for pair in pairs.itertuples(index=False):
        candidate = str(pair.model)
        baseline = str(pair.baseline)
        if not baseline or baseline == "nan":
            continue
        for (scenario, environment), candidate_frame in selected[
            selected["model"].eq(candidate)
        ].groupby(["scenario", "environment"], sort=True):
            baseline_frame = selected[
                selected["model"].eq(baseline)
                & selected["scenario"].eq(scenario)
                & selected["environment"].eq(environment)
            ]
            paired = candidate_frame[["seed", "path_file"]].merge(
                baseline_frame[["seed", "path_file"]],
                on="seed",
                suffixes=("_candidate", "_baseline"),
                validate="one_to_one",
            )
            if paired.empty:
                continue
            seed_bootstraps = {}
            for row in paired.itertuples(index=False):
                candidate_gain = _load_path_gains(row.path_file_candidate)
                baseline_gain = _load_path_gains(row.path_file_baseline)
                estimates = {
                    "gains_cvar50_gap": empirical_expected_shortfall(candidate_gain, 0.50)
                    - empirical_expected_shortfall(baseline_gain, 0.50),
                    "gains_cvar05_gap": empirical_expected_shortfall(candidate_gain, 0.05)
                    - empirical_expected_shortfall(baseline_gain, 0.05),
                    "gains_cvar01_gap": empirical_expected_shortfall(candidate_gain, 0.01)
                    - empirical_expected_shortfall(baseline_gain, 0.01),
                    "gains_mean_gap": float(np.mean(candidate_gain - baseline_gain)),
                }
                boot = _paired_path_bootstrap(
                    candidate_gain, baseline_gain, int(repeats), rng
                )
                seed_bootstraps[int(row.seed)] = boot
                for metric, estimate in estimates.items():
                    context_rows.append(
                        {
                            "scenario": scenario,
                            "environment": environment,
                            "candidate": candidate,
                            "baseline": baseline,
                            "seed": int(row.seed),
                            "metric": metric,
                            "estimate": float(estimate),
                            "path_bootstrap_ci_low": float(
                                np.quantile(boot[metric], 0.025)
                            ),
                            "path_bootstrap_ci_high": float(
                                np.quantile(boot[metric], 0.975)
                            ),
                            "n_paths": int(candidate_gain.size),
                        }
                    )

            seeds = sorted(seed_bootstraps)
            seed_choices = rng.integers(
                0, len(seeds), size=(int(repeats), len(seeds))
            )
            for metric in (
                "gains_cvar50_gap",
                "gains_cvar05_gap",
                "gains_cvar01_gap",
                "gains_mean_gap",
            ):
                context_estimates = np.asarray(
                    [
                        next(
                            row["estimate"]
                            for row in context_rows
                            if row["scenario"] == scenario
                            and row["environment"] == environment
                            and row["candidate"] == candidate
                            and row["seed"] == seed
                            and row["metric"] == metric
                        )
                        for seed in seeds
                    ],
                    dtype=float,
                )
                bootstrap_matrix = np.stack(
                    [seed_bootstraps[seed][metric] for seed in seeds], axis=0
                )
                aggregate_bootstrap = np.empty(int(repeats), dtype=float)
                for repeat in range(int(repeats)):
                    aggregate_bootstrap[repeat] = float(
                        np.mean(
                            bootstrap_matrix[
                                seed_choices[repeat],
                                np.repeat(repeat, len(seeds)),
                            ]
                        )
                    )
                summary_rows.append(
                    {
                        "scenario": scenario,
                        "environment": environment,
                        "candidate": candidate,
                        "baseline": baseline,
                        "metric": metric,
                        "estimate": float(context_estimates.mean()),
                        "ci_low": float(np.quantile(aggregate_bootstrap, 0.025)),
                        "ci_high": float(np.quantile(aggregate_bootstrap, 0.975)),
                        "n_seeds": len(seeds),
                        "seed_win_rate": float(np.mean(context_estimates > 0.0)),
                        "minimum_seed_effect": float(context_estimates.min()),
                        "bootstrap_repeats": int(repeats),
                    }
                )

    summary = pd.DataFrame(summary_rows)
    contexts = pd.DataFrame(context_rows)
    _atomic_csv(summary, summary_path)
    _atomic_csv(contexts, contexts_path)
    _write_json_atomic(contract, contract_path)
    return {"summary": summary, "contexts": contexts}


def run_v9_seed_stability(mechanism, *, output_root):
    """Align prototype banks across seeds and report geometry/action stability."""
    rows = []
    for (scenario, model), frame in mechanism.groupby(
        ["scenario", "model"], sort=True
    ):
        records = list(frame.sort_values("seed").itertuples(index=False))
        for left, right in itertools.combinations(records, 2):
            with np.load(left.snapshot_path) as payload:
                left_prototypes = np.asarray(payload["prototypes"], dtype=float)
                left_actions = np.asarray(payload["prototype_actions"], dtype=float)
                left_usage = np.asarray(payload["global_usage"], dtype=float)
            with np.load(right.snapshot_path) as payload:
                right_prototypes = np.asarray(payload["prototypes"], dtype=float)
                right_actions = np.asarray(payload["prototype_actions"], dtype=float)
                right_usage = np.asarray(payload["global_usage"], dtype=float)
            if left_prototypes.shape != right_prototypes.shape:
                continue
            distances = np.linalg.norm(
                left_prototypes[:, None, :] - right_prototypes[None, :, :],
                axis=2,
            )
            left_index, right_index = linear_sum_assignment(distances)
            action_left = left_actions[left_index]
            action_right = right_actions[right_index]
            usage_left = left_usage[left_index]
            usage_right = right_usage[right_index]
            rows.append(
                {
                    "scenario": scenario,
                    "model": model,
                    "seed_left": int(left.seed),
                    "seed_right": int(right.seed),
                    "matched_prototype_distance_mean": float(
                        distances[left_index, right_index].mean()
                    ),
                    "matched_prototype_distance_max": float(
                        distances[left_index, right_index].max()
                    ),
                    "matched_action_rmse": float(
                        np.sqrt(np.mean(np.square(action_left - action_right)))
                    ),
                    "matched_action_correlation": _safe_correlation(
                        action_left, action_right
                    ),
                    "matched_usage_correlation": _safe_correlation(
                        usage_left, usage_right
                    ),
                }
            )
    contexts = pd.DataFrame(rows)
    numeric = [
        column
        for column in contexts.columns
        if column not in {"scenario", "model", "seed_left", "seed_right"}
    ]
    summary = (
        contexts.groupby(["scenario", "model"], as_index=False)[numeric].mean()
        if not contexts.empty
        else pd.DataFrame()
    )
    output_root = Path(output_root)
    _atomic_csv(contexts, output_root / "prototype_seed_stability_contexts.csv")
    _atomic_csv(summary, output_root / "prototype_seed_stability_summary.csv")
    return {"contexts": contexts, "summary": summary}


def v9_interpretability_summary(mechanism, *, output_root=None):
    boolean_columns = [
        "traceability_pass",
        "case_realism_pass",
        "state_dependent_routing_pass",
        "nontrivial_used_actions_pass",
        "financial_coherence_pass",
        "interpretability_preserved",
    ]
    numeric_columns = [
        "exact_decomposition_error_max",
        "prototype_drift_mean",
        "prototype_bank_distance_mean",
        "prototype_bank_distance_max",
        "global_effective_prototypes",
        "global_max_prototype_share",
        "global_hard_active_prototypes",
        "episode_active_prototypes_mean",
        "prototype_switch_rate",
        "routing_total_variation_from_global",
        "routing_feature_nmi_max",
        "usage_weighted_prototype_action_std",
        "financial_delta_correlation",
        "financial_delta_rmse",
        "prototype_trade_correlation",
    ]
    available_numeric = [c for c in numeric_columns if c in mechanism]
    available_boolean = [c for c in boolean_columns if c in mechanism]
    numeric = mechanism.groupby(["scenario", "model"], as_index=False)[
        available_numeric
    ].mean()
    rates = mechanism.groupby(["scenario", "model"], as_index=False)[
        available_boolean
    ].mean()
    summary = numeric.merge(rates, on=["scenario", "model"], validate="one_to_one")
    if output_root is not None:
        _atomic_csv(summary, Path(output_root) / "interpretability_summary.csv")
    return summary


def v9_decision_audit(results, mechanism, inference, *, output_root=None):
    """Apply prespecified evidence gates without declaring null results failures."""
    matched_inference = inference[
        inference["environment"].eq("matched")
        & inference["metric"].eq("gains_cvar50_gap")
    ].copy()
    interpretation = v9_interpretability_summary(mechanism)
    interpretation_rates = (
        interpretation.groupby("model", as_index=False)["interpretability_preserved"]
        .min()
        .rename(columns={"interpretability_preserved": "minimum_interpretability_pass_rate"})
    )
    audit = matched_inference.merge(
        interpretation_rates,
        left_on="candidate",
        right_on="model",
        how="left",
    ).drop(columns="model", errors="ignore")
    audit["positive_point_estimate"] = audit["estimate"] > 0.0
    audit["positive_interval"] = audit["ci_low"] > 0.0
    audit["seed_robust"] = audit["seed_win_rate"] >= (2.0 / 3.0)
    audit["interpretability_preserved_all_contexts"] = (
        audit["minimum_interpretability_pass_rate"].fillna(0.0) >= 1.0
    )
    audit["strong_confirmatory_result"] = (
        audit["positive_interval"]
        & audit["seed_robust"]
        & audit["interpretability_preserved_all_contexts"]
    )
    audit["methodologically_informative_result"] = (
        audit["interpretability_preserved_all_contexts"]
        & (audit["positive_point_estimate"] | (audit["ci_high"] >= 0.0))
    )

    parity = audit[
        audit["candidate"].eq("proto_static_original")
        & audit["baseline"].eq("vanilla_deep_hedging")
    ].copy()
    if not parity.empty:
        parity["published_parity_tolerance"] = np.abs(parity["estimate"]) <= 0.002
    if output_root is not None:
        root = Path(output_root)
        _atomic_csv(audit, root / "decision_audit.csv")
        _atomic_csv(parity, root / "published_parity_audit.csv")
    return {"audit": audit, "parity": parity}


def summarize_v9(
    confirmation,
    *,
    output_root,
    bootstrap_repeats=1000,
    random_state=20260815,
):
    """Create all V9 paper tables from completed confirmation artifacts."""
    results = confirmation["results"] if isinstance(confirmation, dict) else confirmation
    mechanism = (
        confirmation["mechanism"]
        if isinstance(confirmation, dict)
        else pd.read_csv(Path(output_root) / "confirmation" / "mechanism_results.csv")
    )
    output_root = Path(output_root) / "analysis"
    output_root.mkdir(parents=True, exist_ok=True)
    effects = summarize_v9_effects(results, output_root=output_root)
    inference = run_v9_paired_inference(
        results,
        output_root=output_root,
        repeats=int(bootstrap_repeats),
        random_state=int(random_state),
    )
    interpretation = v9_interpretability_summary(
        mechanism, output_root=output_root
    )
    stability = run_v9_seed_stability(mechanism, output_root=output_root)
    decision = v9_decision_audit(
        results,
        mechanism,
        inference["summary"],
        output_root=output_root,
    )
    return {
        "effects": effects,
        "inference": inference,
        "interpretability": interpretation,
        "stability": stability,
        "decision": decision,
    }
