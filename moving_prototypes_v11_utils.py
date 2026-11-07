"""Controlled-movement V11 study for interpretable ProtoHedge.

V10 showed that unconstrained Euclidean prototype movement did not improve the
matched static continuation and became harmful as displacement increased in the
stochastic-volatility world.  V11 turns that diagnosis into a prespecified
method study.  It compares hard trust regions, matched alternating updates,
mild routing balance, and local-convex-hull movement while freezing the learned
projection in every continuation.

Development and confirmation remain separated.  Confirmation paths are not
generated unless a candidate clears the frozen multi-seed development gate.
All expensive model and evaluation artifacts are resumable.
"""

from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr

from deephedging import moving_prototypes_v9_utils as v9
from deephedging import moving_prototypes_v10_utils as v10
from deephedging.base_torch import torchCast
from deephedging.conformal_protohedge_utils import find_repo_root
from deephedging.real_data_analysis_torch import sha256_file
from deephedging.run_train_torch import (
    _merged_config,
    build_experiment_components,
    run_experiment,
)


V11_SCHEMA = "moving_protohedge.controlled_movement.v11"
V11_ARTIFACT_SCHEMA = "moving_protohedge.v11.model.v1"
V11_SCENARIOS = tuple(v10.V10_SCENARIOS)
V11_FEATURES = list(v10.V10_FEATURES)
V11_OBJECTIVE = copy.deepcopy(v10.V10_OBJECTIVE)
V11_FAMILIES = (
    "trust_joint",
    "trust_alternating",
    "trust_balanced",
    "convex_hull_alternating",
)


V11_PROFILES = {
    "smoke": {
        "development": {
            "screen_seeds": [611],
            "promotion_seeds": [621],
            "base_epochs": 4,
            "continuation_epochs": 4,
            "train_samples": 128,
            "val_samples": 64,
            "batch_size": 32,
            "grid_limit": 4,
            "promote": 4,
            "minimum_effect": -1.0,
            "minimum_win_rate": 0.0,
            "minimum_movement_rate": 0.0,
        },
        "confirmation": {
            "seeds": [731],
            "reference_control_seeds": [731],
            "base_epochs": 5,
            "continuation_epochs": 4,
            "train_samples": 160,
            "val_samples": 80,
            "test_samples": 256,
            "audit_samples": 64,
            "batch_size": 32,
            "evaluation_batch_size": 128,
            "audit_batch_size": 64,
            "evaluate_stress_environments": False,
        },
        "bootstrap_repeats": 30,
    },
    "large": {
        "development": {
            "screen_seeds": [61001],
            "promotion_seeds": [62001, 62003, 62007, 62011, 62017],
            "base_epochs": 800,
            "continuation_epochs": 200,
            "train_samples": 10000,
            "val_samples": 1500,
            "batch_size": 32,
            "grid_limit": None,
            "promote": 5,
            "minimum_effect": 5e-5,
            "minimum_win_rate": 0.60,
            "minimum_movement_rate": 0.60,
        },
        "confirmation": {
            "seeds": [73001, 73003, 73007, 73009, 73013, 73019, 73021, 73027],
            "reference_control_seeds": [
                73001,
                73003,
                73007,
                73009,
                73013,
                73019,
                73021,
                73027,
            ],
            "base_epochs": 800,
            "continuation_epochs": 200,
            "train_samples": 10000,
            "val_samples": 1500,
            "test_samples": 50000,
            "audit_samples": 2500,
            "batch_size": 32,
            "evaluation_batch_size": 2048,
            "audit_batch_size": 256,
            "evaluate_stress_environments": True,
        },
        "bootstrap_repeats": 1000,
    },
    "publication": {
        "development": {
            "screen_seeds": [61001, 61003],
            "promotion_seeds": [62001, 62003, 62007, 62011, 62017, 62023],
            "base_epochs": 800,
            "continuation_epochs": 300,
            "train_samples": 10000,
            "val_samples": 2500,
            "batch_size": 32,
            "grid_limit": None,
            "promote": 5,
            "minimum_effect": 5e-5,
            "minimum_win_rate": 2.0 / 3.0,
            "minimum_movement_rate": 2.0 / 3.0,
        },
        "confirmation": {
            "seeds": [
                73001,
                73003,
                73007,
                73009,
                73013,
                73019,
                73021,
                73027,
                73031,
                73037,
            ],
            "reference_control_seeds": [
                73001,
                73003,
                73007,
                73009,
                73013,
                73019,
                73021,
                73027,
                73031,
                73037,
            ],
            "base_epochs": 800,
            "continuation_epochs": 300,
            "train_samples": 10000,
            "val_samples": 2500,
            "test_samples": 100000,
            "audit_samples": 5000,
            "batch_size": 32,
            "evaluation_batch_size": 2048,
            "audit_batch_size": 256,
            "evaluate_stress_environments": True,
        },
        "bootstrap_repeats": 2000,
    },
}


def _jsonable(value):
    return v9._jsonable(value)


def _json_hash(value):
    return v9._json_hash(value)


def _write_json_atomic(value, path):
    return v9._write_json_atomic(value, path)


def _atomic_csv(frame, path):
    return v9._atomic_csv(frame, path)


def _upsert_csv(rows, path, keys):
    return v9._upsert_csv(rows, path, keys)


def _guard_json(value, path, label):
    path = Path(path)
    payload = _jsonable(value)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != payload:
            raise ValueError(f"{label} changed; use a new V11 output root")
    else:
        _write_json_atomic(payload, path)
    return path


def v11_profile(name="large"):
    name = str(name).lower()
    if name not in V11_PROFILES:
        raise KeyError(f"Unknown V11 profile '{name}'; choose {sorted(V11_PROFILES)}")
    result = copy.deepcopy(V11_PROFILES[name])
    result["name"] = name
    _validate_profile(result)
    return result


def _validate_profile(profile):
    development = profile["development"]
    confirmation = profile["confirmation"]
    screen = set(map(int, development["screen_seeds"]))
    promotion = set(map(int, development["promotion_seeds"]))
    confirm = set(map(int, confirmation["seeds"]))
    if screen & promotion or (screen | promotion) & confirm:
        raise ValueError("V11 screen, promotion, and confirmation seeds must be disjoint")
    if not set(map(int, confirmation["reference_control_seeds"])).issubset(confirm):
        raise ValueError("V11 reference-control seeds must be confirmation seeds")
    if not 0.0 <= float(development["minimum_win_rate"]) <= 1.0:
        raise ValueError("minimum_win_rate must lie in [0, 1]")
    if not 0.0 <= float(development["minimum_movement_rate"]) <= 1.0:
        raise ValueError("minimum_movement_rate must lie in [0, 1]")
    return True


def v11_code_fingerprint(repo_root=None):
    repo_root = find_repo_root(repo_root)
    files = (
        "agents_torch.py",
        "base_torch.py",
        "gym_torch.py",
        "moving_prototypes_v9_utils.py",
        "moving_prototypes_v10_utils.py",
        "moving_prototypes_v11_utils.py",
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
            raise FileNotFoundError(f"V11 fingerprint source is missing: {path}")
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _trust_spec(family, schedule, radius, anchor, usage=0.0):
    radius_token = f"{radius:.4f}".replace(".", "p")
    anchor_token = f"{anchor:.0e}".replace("+", "")
    usage_token = f"{usage:.0e}".replace("+", "")
    return {
        "config_id": f"{family}__r{radius_token}_a{anchor_token}_u{usage_token}",
        "family": family,
        "schedule": schedule,
        "geometry": "trust_ball",
        "anchor_weight": float(anchor),
        "prototype_lr_scale": 0.01,
        "trust_radius": float(radius),
        "usage_balance_weight": float(usage),
        "anchor_neighbor_count": 0,
        "anchor_temperature": 0.0,
    }


def _manifold_spec(neighbors, temperature, anchor):
    temp_token = f"{temperature:.2f}".replace(".", "p")
    anchor_token = f"{anchor:.0e}".replace("+", "")
    return {
        "config_id": (
            "convex_hull_alternating"
            f"__n{int(neighbors)}_t{temp_token}_a{anchor_token}"
        ),
        "family": "convex_hull_alternating",
        "schedule": "alternating_1x1",
        "geometry": "local_convex_hull",
        "anchor_weight": float(anchor),
        "prototype_lr_scale": 0.01,
        "trust_radius": 0.0,
        "usage_balance_weight": 0.0,
        "anchor_neighbor_count": int(neighbors),
        "anchor_temperature": float(temperature),
    }


def v11_development_grid(limit=None):
    by_family = {
        "trust_joint": [
            _trust_spec("trust_joint", "joint", radius, anchor)
            for radius in (0.0025, 0.01)
            for anchor in (0.0, 0.01)
        ],
        "trust_alternating": [
            _trust_spec(
                "trust_alternating", "alternating_1x1", radius, anchor
            )
            for radius in (0.0025, 0.01)
            for anchor in (0.0, 0.01)
        ],
        "trust_balanced": [
            _trust_spec(
                "trust_balanced",
                "alternating_1x1",
                0.01,
                0.0,
                usage,
            )
            for usage in (1e-5, 1e-4)
        ],
        "convex_hull_alternating": [
            _manifold_spec(16, 0.25, 0.001),
            _manifold_spec(64, 1.00, 0.01),
        ],
    }
    rows = []
    for index in range(max(len(values) for values in by_family.values())):
        for family in V11_FAMILIES:
            if index < len(by_family[family]):
                rows.append(copy.deepcopy(by_family[family][index]))
    if limit is not None:
        rows = rows[: int(limit)]
    return rows


def v11_protocol(profile="large", *, include_reference_encoder_control=True):
    cfg = v11_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    development = cfg["development"]
    return {
        "schema": V11_SCHEMA,
        "profile": cfg,
        "research_question": (
            "Can controlled prototype movement improve CVaR50 over both the original "
            "and an equally updated static ProtoHedge in Black--Scholes and "
            "stochastic-volatility simulations while preserving case-based interpretability?"
        ),
        "primary_estimand": (
            "equal-seed paired candidate-minus-schedule-matched-static empirical "
            "CVaR50 on untouched matched paths"
        ),
        "method_families": {
            "trust_joint": "hard displacement ball with joint action updates",
            "trust_alternating": (
                "hard displacement ball with one prototype-only epoch alternating "
                "with one action-only epoch"
            ),
            "trust_balanced": (
                "trust-region alternation plus a mild global routing-usage penalty"
            ),
            "convex_hull_alternating": (
                "each prototype remains a learned convex combination of local "
                "training states under matched alternating updates"
            ),
        },
        "causal_controls": {
            "projection_frozen_from_epoch_zero": True,
            "deterministic_equal_minibatch_order": True,
            "alternating_static_control_idles_on_prototype_only_epochs": True,
            "equal_action_update_epochs_within_each_pair": True,
            "unrelated_diversity_and_l2_position_forces_removed": True,
        },
        "development": {
            "grid": v11_development_grid(development.get("grid_limit")),
            "promotion": (
                "best screen configuration from every family plus highest-ranked "
                "remaining settings up to the frozen promotion count"
            ),
            "selection": (
                "maximize worst-world mean paired validation CVaR50 subject to the "
                "frozen practical-effect, seed-win, and movement-rate gates"
            ),
            "minimum_effect": float(development["minimum_effect"]),
            "minimum_win_rate": float(development["minimum_win_rate"]),
            "minimum_movement_rate": float(
                development["minimum_movement_rate"]
            ),
            "confirmation_remains_closed_if_no_candidate_is_viable": True,
        },
        "confirmation": {
            "primary_metric": "gains_cvar50",
            "secondary_metrics": [
                "gains_cvar05",
                "gains_cvar01",
                "gains_mean",
                "gross_hedging_error_rmse",
                "cost_mean",
                "trade_bound_occupancy",
            ],
            "strong_claim": (
                "positive 95% interval and at least 75% seed wins in each world "
                "against both matched static continuation and original static, "
                "with pair-integrity and interpretability gates passing"
            ),
            "fresh_seeds": True,
        },
        "prototype_counts": {"black_scholes": 100, "stochastic_volatility": 500},
        "reference_encoder_control": bool(include_reference_encoder_control),
    }


def freeze_v11_protocol(output_root, profile="large", **kwargs):
    output_root = Path(output_root)
    payload = v11_protocol(profile, **kwargs)
    payload["protocol_sha256"] = _json_hash(payload)
    path = output_root / "frozen_v11_protocol.json"
    _guard_json(payload, path, "V11 protocol")
    return payload, path


def v11_workload(profile="large", *, include_reference_encoder_control=True):
    cfg = v11_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    development = cfg["development"]
    confirmation = cfg["confirmation"]
    grid_count = len(v11_development_grid(development.get("grid_limit")))
    promoted = min(int(development["promote"]), grid_count)
    schedule_count = len(
        {spec["schedule"] for spec in v11_development_grid(development.get("grid_limit"))}
    )
    rows = [
        {
            "stage": "development_screen",
            "scenario_seed_contexts": 2 * len(development["screen_seeds"]),
            "fits_per_context": 2 + schedule_count + grid_count,
        },
        {
            "stage": "development_promotion",
            "scenario_seed_contexts": 2 * len(development["promotion_seeds"]),
            "fits_per_context": 2 + schedule_count + promoted,
        },
        {
            "stage": "conditional_fresh_confirmation",
            "scenario_seed_contexts": 2 * len(confirmation["seeds"]),
            "fits_per_context": 4 + int(bool(include_reference_encoder_control)),
        },
    ]
    frame = pd.DataFrame(rows)
    frame["maximum_neural_fits"] = (
        frame["scenario_seed_contexts"] * frame["fits_per_context"]
    )
    return frame


def _static_model_config(prototype_path):
    return v10._prototype_model_config(prototype_path, moving=False)


def _candidate_model_config(prototype_path, spec):
    if spec["family"] == "convex_hull_alternating":
        model = v9._prototype_model_config(
            prototype_path,
            learn_prototypes=True,
            proto_variant="manifold",
            projection_mode="learned",
        )
        model.update(
            {
                "anchor_neighbor_count": int(spec["anchor_neighbor_count"]),
                "anchor_temperature": float(spec["anchor_temperature"]),
                "anchor_initial_logit_gap": 8.0,
            }
        )
        return model
    model = v10._prototype_model_config(prototype_path, moving=True)
    model["prototype_trust_radius"] = float(spec["trust_radius"])
    return model


def v11_continuation_training_config(
    seed,
    epochs,
    batch_size,
    spec,
    *,
    moving,
):
    training = v9._training_config(
        int(seed),
        int(epochs),
        int(batch_size),
        selection_min_epoch=0,
        learn_prototypes=bool(moving),
        anchor_weight=float(spec["anchor_weight"]) if moving else 0.0,
        prototype_lr_scale=(
            float(spec["prototype_lr_scale"]) if moving else 1.0
        ),
        unfreeze_epoch=0,
        projection_freeze_epoch=0,
    )
    training.update(
        {
            "proto_diversity_weight": 0.0,
            "proto_l2_weight": 0.0,
            "proto_proximity_weight": 0.0,
            "similarity_usage_balance_weight": (
                float(spec["usage_balance_weight"]) if moving else 0.0
            ),
            "permutation_seed": 9_100_000 + int(seed),
        }
    )
    if spec["schedule"] == "alternating_1x1":
        training.update(
            {
                "alternating_prototype_epochs": 1,
                "alternating_base_epochs": 1,
                "alternating_start_epoch": 0,
                "alternating_static_control": not bool(moving),
            }
        )
    return training


def v11_continuation_pair_spec(seed, epochs, batch_size, spec):
    static = v11_continuation_training_config(
        seed, epochs, batch_size, spec, moving=False
    )
    moving = v11_continuation_training_config(
        seed, epochs, batch_size, spec, moving=True
    )
    differing = sorted(
        key
        for key in set(static) | set(moving)
        if static.get(key) != moving.get(key)
    )
    return {
        "static_training": static,
        "moving_training": moving,
        "training_differences": differing,
        "common_permutation_seed": int(static["permutation_seed"]),
        "schedule": str(spec["schedule"]),
    }


def _artifact_request(
    world,
    model,
    training,
    prototype_path,
    initial_state_path,
    purpose,
    repo_root,
):
    return {
        "world": copy.deepcopy(world),
        "model": copy.deepcopy(model),
        "training": copy.deepcopy(training),
        "objective": copy.deepcopy(V11_OBJECTIVE),
        "prototype_path": str(Path(prototype_path).resolve()),
        "prototype_sha256": sha256_file(prototype_path),
        "initial_state_path": (
            None
            if initial_state_path is None
            else str(Path(initial_state_path).resolve())
        ),
        "initial_state_sha256": (
            None if initial_state_path is None else sha256_file(initial_state_path)
        ),
        "purpose": str(purpose),
        "v11_code_sha256": v11_code_fingerprint(repo_root),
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
            metadata.get("schema") == V11_ARTIFACT_SCHEMA
            and metadata.get("request_sha256") == _json_hash(request)
            and metadata.get("state_sha256") == sha256_file(state_path)
            and metadata.get("code_sha256") == v11_code_fingerprint(repo_root)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _save_artifact(path, result, request, repo_root, model_name, initial_state):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    state_path = path / "gym_state.pt"
    temporary = state_path.with_suffix(".pt.tmp")
    selected_state = {
        key: value.detach().cpu().clone()
        for key, value in result["gym"].state_dict().items()
    }
    torch.save(selected_state, temporary)
    temporary.replace(state_path)
    history = result["history"]
    _atomic_csv(v9._history_trace(history), path / "training_trace.csv")
    metadata = {
        "schema": V11_ARTIFACT_SCHEMA,
        "model_name": str(model_name),
        "request": request,
        "request_sha256": _json_hash(request),
        "config": result["config"],
        "state_sha256": sha256_file(state_path),
        "code_sha256": v11_code_fingerprint(repo_root),
        "selected_epoch": int(history.get("best_epoch", -1)),
        "selected_score": float(history.get("best_score", np.nan)),
        "completed_epochs": int(history.get("completed_epochs", 0)),
        "initial_train_loss": float(history.get("init_loss", np.nan)),
        "selected_prototype_drift_l2_mean": float(
            history.get("selected_prototype_drift_l2_mean", np.nan)
        ),
        "selected_projection_parameter_change_l2": float(
            history.get("selected_projection_parameter_change_l2", np.nan)
        ),
        "projection_state_distance_from_start": (
            np.nan
            if initial_state is None
            else v10._state_distance(initial_state, selected_state, "pre_mlp")
        ),
    }
    _write_json_atomic(metadata, path / "metadata.json")
    return metadata


def _fit_or_load(
    *,
    artifact_dir,
    model_name,
    world,
    model,
    training,
    prototype_path,
    initial_state_path=None,
    purpose,
    repo_root,
):
    repo_root = find_repo_root(repo_root)
    artifact_dir = Path(artifact_dir)
    request = _artifact_request(
        world,
        model,
        training,
        prototype_path,
        initial_state_path,
        purpose,
        repo_root,
    )
    if _artifact_ready(artifact_dir, request, repo_root):
        metadata = json.loads((artifact_dir / "metadata.json").read_text())
        components = build_experiment_components(metadata["config"])
        components["gym"].load_state_dict(
            v9._torch_load_state(artifact_dir / "gym_state.pt"), strict=True
        )
        components["gym"].eval()
        return {
            **components,
            "metadata": metadata,
            "trained_now": False,
            "training_result": None,
            "val_result": None,
        }

    initial_state = (
        None
        if initial_state_path is None
        else v9._torch_load_state(initial_state_path)
    )
    print(f"Training V11 {model_name} -> {artifact_dir}")
    result = run_experiment(
        override_world=world,
        override_model=model,
        override_training=training,
        override_objective=V11_OBJECTIVE,
        initial_state_dict=initial_state,
    )
    metadata = _save_artifact(
        artifact_dir,
        result,
        request,
        repo_root,
        model_name,
        initial_state,
    )
    return {
        "config": result["config"],
        "world": result["world"],
        "val_world": result["val_world"],
        "train_data": torchCast(result["world"].torch_data),
        "val_data": torchCast(result["val_world"].torch_data),
        "gym": result["gym"],
        "trainer": None,
        "feature_names": sorted(V11_FEATURES),
        "n_inst": result["world"].nInst,
        "training_result": result["training_result"],
        "val_result": result["val_result"],
        "history": result["history"],
        "metadata": metadata,
        "trained_now": True,
    }


def _candidate_name(spec):
    return f"moving_controlled_{spec['family']}"


def _static_name(schedule):
    return f"proto_static_continuation_{schedule}"


def _adapted_initial_state(
    *, context_root, base_context, spec, training, repo_root
):
    if spec["family"] != "convex_hull_alternating":
        return Path(base_context["base_state_path"]), {
            "functional_start": "exact_state_dict",
            "initial_action_max_gap": 0.0,
            "initial_gains_max_gap": 0.0,
        }

    root = Path(context_root) / "adapted_initial_states" / spec["config_id"]
    root.mkdir(parents=True, exist_ok=True)
    state_path = root / "gym_state.pt"
    contract_path = root / "contract.json"
    contract = {
        "schema": "moving_protohedge.v11.manifold_initial_state.v1",
        "base_state_sha256": sha256_file(base_context["base_state_path"]),
        "model": _candidate_model_config(base_context["prototype_path"], spec),
        "training": training,
        "world": base_context["world"],
        "code_sha256": v11_code_fingerprint(repo_root),
    }
    if state_path.exists() and contract_path.exists():
        previous = json.loads(contract_path.read_text())
        if (
            previous.get("contract") == _jsonable(contract)
            and previous.get("state_sha256") == sha256_file(state_path)
        ):
            return state_path, previous

    config = _merged_config(
        override_world=base_context["world"],
        override_model=_candidate_model_config(
            base_context["prototype_path"], spec
        ),
        override_training=training,
        override_objective=V11_OBJECTIVE,
    )
    target = build_experiment_components(config)
    target_state = target["gym"].state_dict()
    base_state = v9._torch_load_state(base_context["base_state_path"])
    copied = []
    for key, value in base_state.items():
        if key in target_state and tuple(target_state[key].shape) == tuple(value.shape):
            target_state[key] = value.detach().cpu().clone()
            copied.append(key)
    target["gym"].load_state_dict(target_state, strict=True)

    required_tokens = (
        "agent.pre_mlp",
        "agent.prototype_actions_unbounded",
        "agent.initial_prototypes",
        "objective.utility",
    )
    missing = [token for token in required_tokens if not any(token in key for key in copied)]
    if missing:
        raise RuntimeError(f"Could not transfer required base parameters: {missing}")

    sample = v9._slice_nested(
        base_context["base"]["train_data"], torch.arange(32, dtype=torch.long)
    )
    base_gym = base_context["base"]["gym"]
    base_gym.eval()
    target["gym"].eval()
    with torch.no_grad():
        base_out = base_gym(sample, training=False, return_paths=True)
        target_out = target["gym"](sample, training=False, return_paths=True)
    action_gap = float(
        torch.max(torch.abs(base_out["actions"] - target_out["actions"])).item()
    )
    gains_gap = float(
        torch.max(torch.abs(base_out["gains"] - target_out["gains"])).item()
    )
    if action_gap > 1e-6 or gains_gap > 1e-6:
        raise RuntimeError(
            "Convex-hull adaptation did not preserve the base policy: "
            f"action_gap={action_gap}, gains_gap={gains_gap}"
        )

    temporary = state_path.with_suffix(".pt.tmp")
    torch.save(
        {
            key: value.detach().cpu().clone()
            for key, value in target["gym"].state_dict().items()
        },
        temporary,
    )
    temporary.replace(state_path)
    payload = {
        "contract": _jsonable(contract),
        "state_sha256": sha256_file(state_path),
        "functional_start": "exact_policy_output",
        "copied_state_keys": copied,
        "initial_action_max_gap": action_gap,
        "initial_gains_max_gap": gains_gap,
    }
    _write_json_atomic(payload, contract_path)
    return state_path, payload


def _fit_static_continuation(
    *, context_root, base_context, seed, spec, epochs, batch_size, repo_root
):
    pair_spec = v11_continuation_pair_spec(seed, epochs, batch_size, spec)
    name = _static_name(spec["schedule"])
    artifact_dir = Path(context_root) / name
    fitted = _fit_or_load(
        artifact_dir=artifact_dir,
        model_name=name,
        world=base_context["world"],
        model=_static_model_config(base_context["prototype_path"]),
        training=pair_spec["static_training"],
        prototype_path=base_context["prototype_path"],
        initial_state_path=base_context["base_state_path"],
        purpose=(
            "projection-frozen schedule-matched static continuation; "
            f"schedule={spec['schedule']}"
        ),
        repo_root=repo_root,
    )
    return fitted, artifact_dir


def _fit_candidate_pair(
    *, context_root, base_context, seed, spec, epochs, batch_size, repo_root
):
    pair_spec = v11_continuation_pair_spec(seed, epochs, batch_size, spec)
    static, static_dir = _fit_static_continuation(
        context_root=context_root,
        base_context=base_context,
        seed=seed,
        spec=spec,
        epochs=epochs,
        batch_size=batch_size,
        repo_root=repo_root,
    )
    initial_path, adaptation = _adapted_initial_state(
        context_root=context_root,
        base_context=base_context,
        spec=spec,
        training=pair_spec["moving_training"],
        repo_root=repo_root,
    )
    name = _candidate_name(spec)
    moving_dir = Path(context_root) / "candidates" / spec["config_id"]
    moving = _fit_or_load(
        artifact_dir=moving_dir,
        model_name=name,
        world=base_context["world"],
        model=_candidate_model_config(base_context["prototype_path"], spec),
        training=pair_spec["moving_training"],
        prototype_path=base_context["prototype_path"],
        initial_state_path=initial_path,
        purpose=(
            "controlled moving-prototype continuation from the selected base "
            f"policy; config={spec['config_id']}"
        ),
        repo_root=repo_root,
    )
    return {
        "static": static,
        "moving": moving,
        "static_dir": static_dir,
        "moving_dir": moving_dir,
        "static_name": _static_name(spec["schedule"]),
        "moving_name": name,
        "pair_spec": pair_spec,
        "adaptation": adaptation,
    }


def _validation_metrics(fitted, batch_size=2048):
    result = v9._validation_result(fitted, batch_size=batch_size)
    return v9.v9_result_metrics(result, fitted["val_world"].data.market)


def _run_development_stage(
    *,
    output_root,
    stage,
    seeds,
    specs,
    base_epochs,
    continuation_epochs,
    train_samples,
    val_samples,
    batch_size,
    repo_root,
):
    output_root = Path(output_root)
    result_path = output_root / f"{stage}_validation_results.csv"
    for scenario in V11_SCENARIOS:
        for seed_value in seeds:
            seed = int(seed_value)
            context_root = output_root / stage / scenario / f"seed_{seed}"
            base_context = v10._ensure_context_base(
                context_root=context_root,
                scenario=scenario,
                seed=seed,
                base_epochs=base_epochs,
                train_samples=train_samples,
                val_samples=val_samples,
                batch_size=batch_size,
                repo_root=repo_root,
            )
            base_metrics = _validation_metrics(base_context["base"])
            _upsert_csv(
                [{
                    "stage": stage,
                    "scenario": scenario,
                    "seed": seed,
                    "model": "proto_static_base",
                    "baseline": "",
                    "config_id": "static_base",
                    "family": "static",
                    "schedule": "base",
                    "selected_epoch": base_context["base"]["metadata"]["selected_epoch"],
                    **base_metrics,
                }],
                result_path,
                ["stage", "scenario", "seed", "model", "config_id"],
            )

            static_cache = {}
            for schedule in sorted({spec["schedule"] for spec in specs}):
                representative = next(
                    spec for spec in specs if spec["schedule"] == schedule
                )
                fitted, artifact_dir = _fit_static_continuation(
                    context_root=context_root,
                    base_context=base_context,
                    seed=seed,
                    spec=representative,
                    epochs=continuation_epochs,
                    batch_size=batch_size,
                    repo_root=repo_root,
                )
                static_cache[schedule] = (fitted, artifact_dir)
                metrics = _validation_metrics(fitted)
                _upsert_csv(
                    [{
                        "stage": stage,
                        "scenario": scenario,
                        "seed": seed,
                        "model": _static_name(schedule),
                        "baseline": "proto_static_base",
                        "config_id": f"static_{schedule}",
                        "family": "static",
                        "schedule": schedule,
                        "selected_epoch": fitted["metadata"]["selected_epoch"],
                        **metrics,
                    }],
                    result_path,
                    ["stage", "scenario", "seed", "model", "config_id"],
                )

            for spec in specs:
                pair = _fit_candidate_pair(
                    context_root=context_root,
                    base_context=base_context,
                    seed=seed,
                    spec=spec,
                    epochs=continuation_epochs,
                    batch_size=batch_size,
                    repo_root=repo_root,
                )
                static = static_cache[spec["schedule"]][0]
                moving_metrics = _validation_metrics(pair["moving"])
                static_metrics = _validation_metrics(static)
                drift = float(
                    torch.linalg.vector_norm(
                        pair["moving"]["gym"].agent.prototypes.detach()
                        - pair["moving"]["gym"].agent.initial_prototypes.detach(),
                        dim=1,
                    ).mean().item()
                )
                row = {
                    "stage": stage,
                    "scenario": scenario,
                    "seed": seed,
                    "model": pair["moving_name"],
                    "baseline": pair["static_name"],
                    **spec,
                    "selected_epoch": pair["moving"]["metadata"]["selected_epoch"],
                    "prototype_drift_mean": drift,
                    "projection_state_distance_from_start": pair["moving"]["metadata"][
                        "projection_state_distance_from_start"
                    ],
                    "initial_train_loss_absolute_gap": abs(
                        float(pair["moving"]["metadata"]["initial_train_loss"])
                        - float(static["metadata"]["initial_train_loss"])
                    ),
                    "paired_cvar50_gap": (
                        moving_metrics["gains_cvar50"]
                        - static_metrics["gains_cvar50"]
                    ),
                    "paired_cvar05_gap": (
                        moving_metrics["gains_cvar05"]
                        - static_metrics["gains_cvar05"]
                    ),
                    **moving_metrics,
                }
                _upsert_csv(
                    [row],
                    result_path,
                    ["stage", "scenario", "seed", "model", "config_id"],
                )
                del pair
                gc.collect()
            del static_cache, base_context
            gc.collect()
    return pd.read_csv(result_path)


def rank_v11_development(
    results,
    *,
    specs,
    expected_seeds=None,
    minimum_effect=0.0,
    minimum_win_rate=0.0,
    minimum_movement_rate=0.0,
):
    spec_frame = pd.DataFrame(specs).drop_duplicates("config_id")
    moving = results[results["config_id"].isin(spec_frame["config_id"])].copy()
    if moving.empty:
        return {"scenario": pd.DataFrame(), "cross_world": pd.DataFrame()}
    scenario = (
        moving.groupby(["config_id", "scenario"], as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_paired_cvar50_gap=("paired_cvar50_gap", "mean"),
            median_paired_cvar50_gap=("paired_cvar50_gap", "median"),
            minimum_paired_cvar50_gap=("paired_cvar50_gap", "min"),
            cvar50_win_rate=(
                "paired_cvar50_gap", lambda x: float(np.mean(x > 0.0))
            ),
            mean_paired_cvar05_gap=("paired_cvar05_gap", "mean"),
            mean_prototype_drift=("prototype_drift_mean", "mean"),
            movement_rate=(
                "prototype_drift_mean", lambda x: float(np.mean(x > 1e-8))
            ),
            maximum_projection_change=(
                "projection_state_distance_from_start", "max"
            ),
            maximum_initial_loss_gap=("initial_train_loss_absolute_gap", "max"),
        )
    )
    if expected_seeds is not None:
        scenario = scenario[
            scenario["n_seeds"].eq(len(tuple(expected_seeds)))
        ].copy()
    scenario = scenario.merge(spec_frame, on="config_id", validate="many_to_one")
    cross_world = (
        scenario.groupby("config_id", as_index=False)
        .agg(
            n_scenarios=("scenario", "nunique"),
            worst_world_mean_cvar50_gap=("mean_paired_cvar50_gap", "min"),
            worst_world_median_cvar50_gap=("median_paired_cvar50_gap", "min"),
            mean_world_cvar50_gap=("mean_paired_cvar50_gap", "mean"),
            worst_seed_effect=("minimum_paired_cvar50_gap", "min"),
            minimum_world_win_rate=("cvar50_win_rate", "min"),
            minimum_world_movement_rate=("movement_rate", "min"),
            mean_cvar05_gap=("mean_paired_cvar05_gap", "mean"),
            maximum_projection_change=("maximum_projection_change", "max"),
            maximum_initial_loss_gap=("maximum_initial_loss_gap", "max"),
        )
    )
    cross_world = cross_world[
        cross_world["n_scenarios"].eq(len(V11_SCENARIOS))
    ].merge(spec_frame, on="config_id", validate="one_to_one")
    cross_world["development_viable"] = (
        cross_world["worst_world_mean_cvar50_gap"].ge(float(minimum_effect))
        & cross_world["worst_world_median_cvar50_gap"].gt(0.0)
        & cross_world["minimum_world_win_rate"].ge(float(minimum_win_rate))
        & cross_world["minimum_world_movement_rate"].ge(
            float(minimum_movement_rate)
        )
        & cross_world["maximum_projection_change"].le(1e-10)
        & cross_world["maximum_initial_loss_gap"].le(1e-8)
    )
    cross_world = cross_world.sort_values(
        [
            "development_viable",
            "worst_world_mean_cvar50_gap",
            "minimum_world_win_rate",
            "mean_world_cvar50_gap",
            "config_id",
        ],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)
    return {"scenario": scenario, "cross_world": cross_world}


def _promotion_specs(screen_ranking, grid, count):
    ranking = screen_ranking["cross_world"]
    if ranking.empty:
        return []
    chosen = []
    for family in V11_FAMILIES:
        family_rows = ranking[ranking["family"].eq(family)]
        if not family_rows.empty:
            chosen.append(str(family_rows.iloc[0]["config_id"]))
    for config_id in ranking["config_id"].astype(str):
        if config_id not in chosen:
            chosen.append(config_id)
        if len(chosen) >= int(count):
            break
    by_id = {spec["config_id"]: spec for spec in grid}
    return [copy.deepcopy(by_id[key]) for key in chosen[: int(count)]]


def run_v11_development(*, output_root, profile="large", repo_root=None):
    repo_root = find_repo_root(repo_root)
    output_root = Path(output_root).resolve() / "development"
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = v11_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    development = cfg["development"]
    grid = v11_development_grid(development.get("grid_limit"))
    _guard_json(
        {
            "schema": "moving_protohedge.v11.development_contract.v1",
            "profile": cfg["name"],
            "grid": grid,
            "scenarios": list(V11_SCENARIOS),
            "code_sha256": v11_code_fingerprint(repo_root),
            "selection_thresholds": {
                "minimum_effect": development["minimum_effect"],
                "minimum_win_rate": development["minimum_win_rate"],
                "minimum_movement_rate": development["minimum_movement_rate"],
            },
        },
        output_root / "development_contract.json",
        "V11 development contract",
    )
    screen = _run_development_stage(
        output_root=output_root,
        stage="screen",
        seeds=development["screen_seeds"],
        specs=grid,
        base_epochs=development["base_epochs"],
        continuation_epochs=development["continuation_epochs"],
        train_samples=development["train_samples"],
        val_samples=development["val_samples"],
        batch_size=development["batch_size"],
        repo_root=repo_root,
    )
    screen_ranking = rank_v11_development(
        screen,
        specs=grid,
        expected_seeds=development["screen_seeds"],
    )
    promoted = _promotion_specs(
        screen_ranking, grid, min(int(development["promote"]), len(grid))
    )
    if not promoted:
        raise RuntimeError("V11 screen is incomplete; no settings can be promoted")
    _guard_json(promoted, output_root / "promoted_settings.json", "V11 promotion list")
    _atomic_csv(
        screen_ranking["scenario"], output_root / "screen_scenario_ranking.csv"
    )
    _atomic_csv(
        screen_ranking["cross_world"],
        output_root / "screen_cross_world_ranking.csv",
    )

    promotion = _run_development_stage(
        output_root=output_root,
        stage="promotion",
        seeds=development["promotion_seeds"],
        specs=promoted,
        base_epochs=development["base_epochs"],
        continuation_epochs=development["continuation_epochs"],
        train_samples=development["train_samples"],
        val_samples=development["val_samples"],
        batch_size=development["batch_size"],
        repo_root=repo_root,
    )
    promotion_ranking = rank_v11_development(
        promotion,
        specs=promoted,
        expected_seeds=development["promotion_seeds"],
        minimum_effect=development["minimum_effect"],
        minimum_win_rate=development["minimum_win_rate"],
        minimum_movement_rate=development["minimum_movement_rate"],
    )
    cross = promotion_ranking["cross_world"]
    if cross.empty:
        raise RuntimeError("V11 promotion is incomplete")
    _atomic_csv(
        promotion_ranking["scenario"],
        output_root / "promotion_scenario_ranking.csv",
    )
    _atomic_csv(cross, output_root / "promotion_cross_world_ranking.csv")
    winner = cross.iloc[0]
    selected_spec = next(
        spec for spec in promoted if spec["config_id"] == winner["config_id"]
    )
    selection = {
        "schema": "moving_protohedge.v11.selection.v1",
        **copy.deepcopy(selected_spec),
        "continuation_epochs": int(development["continuation_epochs"]),
        "selection_metric": (
            "maximum worst-world mean paired validation CVaR50 subject to frozen "
            "effect, win-rate, movement, start-integrity, and projection gates"
        ),
        "worst_world_mean_cvar50_gap": float(
            winner["worst_world_mean_cvar50_gap"]
        ),
        "worst_world_median_cvar50_gap": float(
            winner["worst_world_median_cvar50_gap"]
        ),
        "mean_world_cvar50_gap": float(winner["mean_world_cvar50_gap"]),
        "minimum_world_win_rate": float(winner["minimum_world_win_rate"]),
        "minimum_world_movement_rate": float(
            winner["minimum_world_movement_rate"]
        ),
        "development_viable": bool(winner["development_viable"]),
        "confirmation_data_opened": False,
    }
    _guard_json(selection, output_root / "locked_selection.json", "V11 selection")
    return {
        "screen_results": screen,
        "screen_ranking": screen_ranking,
        "promoted_specs": promoted,
        "promotion_results": promotion,
        "promotion_ranking": promotion_ranking,
        "selection": selection,
    }


def _phase_counts(artifact_dir):
    path = Path(artifact_dir) / "training_trace.csv"
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    if "optimization_phase" not in frame:
        return {}
    return {
        str(key): int(value)
        for key, value in frame["optimization_phase"].value_counts().items()
    }


def _action_update_epochs(counts):
    return int(
        sum(
            counts.get(key, 0)
            for key in (
                "joint",
                "base_only",
                "base_warmup",
                "projected_finetune",
            )
        )
    )


def _manifold_constraint_diagnostics(agent):
    if getattr(agent, "variant_name", "") != "manifold":
        return {
            "manifold_reconstruction_error_max": np.nan,
            "manifold_gate_min": np.nan,
            "manifold_gate_max": np.nan,
            "manifold_constraint_pass": True,
        }
    with torch.no_grad():
        local_bank = agent.anchor_bank[agent.prototype_anchor_indices]
        weights = torch.softmax(
            agent.prototype_anchor_logits / agent.anchor_temperature, dim=-1
        )
        mixture = torch.sum(weights.unsqueeze(-1) * local_bank, dim=1)
        gate = torch.clamp(agent.prototype_movement_gate, 0.0, 1.0).unsqueeze(-1)
        reconstructed = (
            (1.0 - gate) * agent.initial_prototypes + gate * mixture
        )
        error = float(
            torch.max(torch.abs(reconstructed - agent.prototypes)).cpu().item()
        )
        gate_min = float(gate.min().cpu().item())
        gate_max = float(gate.max().cpu().item())
    return {
        "manifold_reconstruction_error_max": error,
        "manifold_gate_min": gate_min,
        "manifold_gate_max": gate_max,
        "manifold_constraint_pass": bool(
            error <= 1e-6
            and gate_min >= -1e-8
            and gate_max <= 1.0 + 1e-8
        ),
    }


def _branch_audit(base_context, pair, spec, scenario, seed):
    base_state = v9._torch_load_state(base_context["base_state_path"])
    static_state = v9._torch_load_state(pair["static_dir"] / "gym_state.pt")
    moving_state = v9._torch_load_state(pair["moving_dir"] / "gym_state.pt")
    base_hash = sha256_file(base_context["base_state_path"])
    static_meta = pair["static"]["metadata"]
    moving_meta = pair["moving"]["metadata"]
    initial_loss_gap = abs(
        float(static_meta["initial_train_loss"])
        - float(moving_meta["initial_train_loss"])
    )
    static_projection = v10._state_distance(base_state, static_state, "pre_mlp")
    moving_projection = v10._state_distance(base_state, moving_state, "pre_mlp")
    static_agent = pair["static"]["gym"].agent
    moving_agent = pair["moving"]["gym"].agent
    static_drift = torch.linalg.vector_norm(
        static_agent.prototypes.detach() - static_agent.initial_prototypes.detach(),
        dim=1,
    )
    moving_drift = torch.linalg.vector_norm(
        moving_agent.prototypes.detach() - moving_agent.initial_prototypes.detach(),
        dim=1,
    )
    static_phases = _phase_counts(pair["static_dir"])
    moving_phases = _phase_counts(pair["moving_dir"])
    static_action_epochs = _action_update_epochs(static_phases)
    moving_action_epochs = _action_update_epochs(moving_phases)
    exact_start = bool(
        static_meta["request"]["initial_state_sha256"] == base_hash
        and moving_meta["request"]["initial_state_sha256"] == base_hash
    )
    adaptation = pair["adaptation"]
    derived_start = bool(
        exact_start
        or adaptation.get("contract", {}).get("base_state_sha256") == base_hash
    )
    initial_action_gap = float(adaptation.get("initial_action_max_gap", 0.0))
    initial_gains_gap = float(adaptation.get("initial_gains_max_gap", 0.0))
    functional_start = bool(
        derived_start
        and initial_loss_gap <= 1e-8
        and initial_action_gap <= 1e-6
        and initial_gains_gap <= 1e-6
    )
    trust_radius = float(spec["trust_radius"])
    trust_pass = bool(
        trust_radius <= 0.0
        or float(moving_drift.max().cpu().item()) <= trust_radius + 1e-6
    )
    manifold = _manifold_constraint_diagnostics(moving_agent)
    constraint_pass = bool(trust_pass and manifold["manifold_constraint_pass"])
    action_updates_match = bool(static_action_epochs == moving_action_epochs)
    projection_frozen = bool(
        static_projection <= 1e-10 and moving_projection <= 1e-10
    )
    static_fixed = bool(float(static_drift.max().cpu().item()) <= 1e-10)
    return {
        "scenario": str(scenario),
        "seed": int(seed),
        "config_id": str(spec["config_id"]),
        "family": str(spec["family"]),
        "schedule": str(spec["schedule"]),
        "base_state_sha256": base_hash,
        "static_initial_state_sha256": static_meta["request"][
            "initial_state_sha256"
        ],
        "moving_initial_state_sha256": moving_meta["request"][
            "initial_state_sha256"
        ],
        "exact_state_dict_start": exact_start,
        "moving_start_derived_from_base": derived_start,
        "functional_common_start": functional_start,
        "initial_train_loss_absolute_gap": float(initial_loss_gap),
        "initial_action_max_gap": initial_action_gap,
        "initial_gains_max_gap": initial_gains_gap,
        "static_projection_change_l2": float(static_projection),
        "moving_projection_change_l2": float(moving_projection),
        "projection_frozen_exactly": projection_frozen,
        "static_prototype_drift_max": float(static_drift.max().cpu().item()),
        "moving_prototype_drift_mean": float(moving_drift.mean().cpu().item()),
        "moving_prototype_drift_max": float(moving_drift.max().cpu().item()),
        "moving_prototypes_changed": bool(
            float(moving_drift.max().cpu().item()) > 1e-8
        ),
        "trust_radius": trust_radius,
        "trust_radius_pass": trust_pass,
        **manifold,
        "movement_constraint_pass": constraint_pass,
        "static_phase_counts": json.dumps(static_phases, sort_keys=True),
        "moving_phase_counts": json.dumps(moving_phases, sort_keys=True),
        "static_action_update_epochs": static_action_epochs,
        "moving_action_update_epochs": moving_action_epochs,
        "action_update_epochs_match": action_updates_match,
        "common_permutation_seed": pair["pair_spec"]["common_permutation_seed"],
        "training_differences": json.dumps(
            pair["pair_spec"]["training_differences"]
        ),
        "pair_integrity_pass": bool(
            functional_start
            and projection_frozen
            and static_fixed
            and action_updates_match
            and constraint_pass
        ),
    }


def _confirmation_environments(scenario, confirmation):
    return v10._confirmation_environments(scenario, confirmation)


def _confirmation_contract(
    profile_cfg, selection, include_reference_encoder_control, repo_root
):
    return {
        "schema": "moving_protohedge.v11.confirmation_contract.v1",
        "profile": profile_cfg,
        "selection": selection,
        "include_reference_encoder_control": bool(
            include_reference_encoder_control
        ),
        "scenarios": list(V11_SCENARIOS),
        "evaluation_grids": {
            scenario: _confirmation_environments(
                scenario, profile_cfg["confirmation"]
            )
            for scenario in V11_SCENARIOS
        },
        "code_sha256": v11_code_fingerprint(repo_root),
    }


def run_v11_confirmation(
    *,
    output_root,
    selection=None,
    profile="large",
    repo_root=None,
    include_reference_encoder_control=True,
    require_viable=True,
):
    repo_root = find_repo_root(repo_root)
    output_root = Path(output_root).resolve()
    confirmation_root = output_root / "confirmation"
    confirmation_root.mkdir(parents=True, exist_ok=True)
    profile_cfg = (
        v11_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    )
    confirmation = profile_cfg["confirmation"]
    if selection is None:
        selection_path = output_root / "development" / "locked_selection.json"
        if not selection_path.exists():
            raise FileNotFoundError("Run V11 development before confirmation")
        selection = json.loads(selection_path.read_text())
    if bool(selection.get("confirmation_data_opened", False)):
        raise ValueError("The locked V11 selection has an invalid confirmation flag")
    if int(selection["continuation_epochs"]) != int(
        profile_cfg["development"]["continuation_epochs"]
    ):
        raise ValueError("The V11 continuation length changed after development")
    if require_viable and not bool(selection.get("development_viable", False)):
        skipped = {
            "status": "skipped_development_gate",
            "reason": (
                "No candidate cleared the frozen practical-effect, win-rate, "
                "movement, and integrity thresholds. Confirmation seeds remain unopened."
            ),
            "selection": selection,
        }
        _guard_json(skipped, confirmation_root / "skipped.json", "V11 skip decision")
        return skipped

    spec = {
        key: copy.deepcopy(selection[key])
        for key in (
            "config_id",
            "family",
            "schedule",
            "geometry",
            "anchor_weight",
            "prototype_lr_scale",
            "trust_radius",
            "usage_balance_weight",
            "anchor_neighbor_count",
            "anchor_temperature",
        )
    }
    contract = _confirmation_contract(
        profile_cfg, selection, include_reference_encoder_control, repo_root
    )
    _guard_json(
        contract,
        confirmation_root / "confirmation_contract.json",
        "V11 confirmation contract",
    )
    result_path = confirmation_root / "confirmation_results.csv"
    mechanism_path = confirmation_root / "mechanism_results.csv"
    branch_audit_path = confirmation_root / "branch_integrity_audit.csv"
    moving_name = _candidate_name(spec)
    static_name = _static_name(spec["schedule"])

    for scenario in V11_SCENARIOS:
        environments = _confirmation_environments(scenario, confirmation)
        for seed_value in confirmation["seeds"]:
            seed = int(seed_value)
            context_root = confirmation_root / scenario / f"seed_{seed}"
            base_context = v10._ensure_context_base(
                context_root=context_root,
                scenario=scenario,
                seed=seed,
                base_epochs=confirmation["base_epochs"],
                train_samples=confirmation["train_samples"],
                val_samples=confirmation["val_samples"],
                batch_size=confirmation["batch_size"],
                repo_root=repo_root,
            )
            pair = _fit_candidate_pair(
                context_root=context_root,
                base_context=base_context,
                seed=seed,
                spec=spec,
                epochs=confirmation["continuation_epochs"],
                batch_size=confirmation["batch_size"],
                repo_root=repo_root,
            )
            _upsert_csv(
                [_branch_audit(base_context, pair, spec, scenario, seed)],
                branch_audit_path,
                ["scenario", "seed", "config_id"],
            )

            paper_control = None
            paper_control_dir = context_root / "proto_static_paper_encoder_control"
            if (
                include_reference_encoder_control
                and seed
                in set(map(int, confirmation["reference_control_seeds"]))
            ):
                paper_control = _fit_or_load(
                    artifact_dir=paper_control_dir,
                    model_name="proto_static_paper_encoder_control",
                    world=base_context["world"],
                    model=v10._prototype_model_config(
                        base_context["prototype_path"],
                        moving=False,
                        projection_mode="paper_single",
                    ),
                    training=v10._base_training_config(
                        seed,
                        confirmation["base_epochs"],
                        confirmation["batch_size"],
                    ),
                    prototype_path=base_context["prototype_path"],
                    initial_state_path=None,
                    purpose="paper-stated single-ReLU encoder reference control",
                    repo_root=repo_root,
                )

            for environment, shift in environments.items():
                test_world = v9._evaluation_world(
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
                    metrics, path_file = v9._evaluate_cached(
                        root=(
                            context_root
                            / "evaluations"
                            / environment
                            / baseline_name
                        ),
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
                            "config_id": "",
                            "n_prototypes": 0,
                            "selected_epoch": np.nan,
                            "artifact_dir": "",
                            "path_file": str(path_file),
                            **metrics,
                        }],
                        result_path,
                        ["scenario", "environment", "seed", "model"],
                    )

            contexts = [
                {
                    "name": "vanilla_deep_hedging",
                    "baseline": "unhedged",
                    "role": "black_box_benchmark",
                    "fitted": base_context["source"],
                    "artifact_dir": context_root / "vanilla_deep_hedging",
                    "is_proto": False,
                    "audit": False,
                },
                {
                    "name": "proto_static_base",
                    "baseline": "vanilla_deep_hedging",
                    "role": "published_static_protohedge",
                    "fitted": base_context["base"],
                    "artifact_dir": base_context["base_dir"],
                    "is_proto": True,
                    "audit": True,
                },
                {
                    "name": static_name,
                    "baseline": "proto_static_base",
                    "role": "schedule_matched_static_continuation",
                    "fitted": pair["static"],
                    "artifact_dir": pair["static_dir"],
                    "is_proto": True,
                    "audit": True,
                },
                {
                    "name": moving_name,
                    "baseline": static_name,
                    "role": "primary_controlled_moving_candidate",
                    "fitted": pair["moving"],
                    "artifact_dir": pair["moving_dir"],
                    "is_proto": True,
                    "audit": True,
                },
            ]
            if paper_control is not None:
                contexts.append(
                    {
                        "name": "proto_static_paper_encoder_control",
                        "baseline": "vanilla_deep_hedging",
                        "role": "paper_encoder_reference_control",
                        "fitted": paper_control,
                        "artifact_dir": paper_control_dir,
                        "is_proto": True,
                        "audit": False,
                    }
                )

            for context in contexts:
                fitted = context["fitted"]
                state_path = Path(context["artifact_dir"]) / "gym_state.pt"
                state_hash = sha256_file(state_path)
                for environment, shift in environments.items():
                    test_world = v9._evaluation_world(
                        scenario,
                        seed + 30001,
                        confirmation["test_samples"],
                        shift,
                    )
                    metrics, path_file = v9._evaluate_cached(
                        root=(
                            context_root
                            / "evaluations"
                            / environment
                            / context["name"]
                        ),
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
                            "config_id": (
                                spec["config_id"]
                                if context["name"] == moving_name
                                else ""
                            ),
                            "n_prototypes": (
                                base_context["n_prototypes"]
                                if context["is_proto"]
                                else 0
                            ),
                            "selected_epoch": fitted["metadata"]["selected_epoch"],
                            "completed_epochs": fitted["metadata"]["completed_epochs"],
                            "artifact_dir": str(context["artifact_dir"]),
                            "path_file": str(path_file),
                            **metrics,
                        }],
                        result_path,
                        ["scenario", "environment", "seed", "model"],
                    )

                if context["audit"]:
                    mechanism_root = (
                        context_root / "mechanism" / context["name"]
                    )
                    mechanism = v9._mechanism_audit(
                        root=mechanism_root,
                        model_name=context["name"],
                        scenario=scenario,
                        seed=seed,
                        gym=fitted["gym"],
                        prototype_payload=base_context["prototype_payload"],
                        prototype_path=base_context["prototype_path"],
                        state_sha256=state_hash,
                        samples=confirmation["audit_samples"],
                        batch_size=confirmation["audit_batch_size"],
                        repo_root=repo_root,
                    )
                    mechanism["snapshot_path"] = str(
                        mechanism_root / "prototype_snapshot.npz"
                    )
                    mechanism["role"] = context["role"]
                    mechanism["selected_epoch"] = fitted["metadata"][
                        "selected_epoch"
                    ]
                    mechanism["projection_state_distance_from_start"] = fitted[
                        "metadata"
                    ].get("projection_state_distance_from_start", np.nan)
                    _upsert_csv(
                        [mechanism], mechanism_path, ["scenario", "seed", "model"]
                    )

            del contexts, paper_control, pair, base_context
            gc.collect()

    return {
        "status": "complete",
        "results": pd.read_csv(result_path),
        "mechanism": pd.read_csv(mechanism_path),
        "branch_audit": pd.read_csv(branch_audit_path),
        "selection": selection,
        "moving_model": moving_name,
        "static_continuation_model": static_name,
    }


def _benchmark_inference_input(results, moving_model):
    selected = results[
        results["model"].isin([moving_model, "proto_static_base"])
    ].copy()
    selected.loc[selected["model"].eq(moving_model), "baseline"] = (
        "proto_static_base"
    )
    selected.loc[selected["model"].eq("proto_static_base"), "baseline"] = ""
    return selected


def v11_paper_encoder_reference_audit(results, *, output_root=None):
    matched = results[results["environment"].eq("matched")]
    rows = []
    for reference in v10.PAPER_REFERENCE_EFFECTS:
        candidate_name = (
            "proto_static_paper_encoder_control"
            if reference["candidate"] == "proto_static_base"
            else reference["candidate"]
        )
        baseline_name = (
            "proto_static_paper_encoder_control"
            if reference["baseline"] == "proto_static_base"
            else reference["baseline"]
        )
        candidate = matched[
            matched["scenario"].eq(reference["scenario"])
            & matched["model"].eq(candidate_name)
        ][["seed", "gains_cvar50"]]
        baseline = matched[
            matched["scenario"].eq(reference["scenario"])
            & matched["model"].eq(baseline_name)
        ][["seed", "gains_cvar50"]]
        paired = candidate.merge(
            baseline,
            on="seed",
            suffixes=("_candidate", "_baseline"),
            validate="one_to_one",
        )
        if paired.empty:
            continue
        observed = float(
            (
                paired["gains_cvar50_candidate"]
                - paired["gains_cvar50_baseline"]
            ).mean()
        )
        rows.append(
            {
                **reference,
                "candidate": candidate_name,
                "baseline": baseline_name,
                "observed_effect": observed,
                "absolute_reference_error": abs(
                    observed - float(reference["paper_effect"])
                ),
                "n_seeds": int(len(paired)),
                "reference_close": bool(
                    abs(observed - float(reference["paper_effect"]))
                    <= float(reference["tolerance"])
                ),
            }
        )
    frame = pd.DataFrame(rows)
    if output_root is not None:
        _atomic_csv(frame, Path(output_root) / "paper_encoder_reference_audit.csv")
    return frame


def _safe_correlation(x, y, method):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x = x[finite]
    y = y[finite]
    if len(x) < 3 or np.std(x) <= 1e-12 or np.std(y) <= 1e-12:
        return np.nan, np.nan
    result = pearsonr(x, y) if method == "pearson" else spearmanr(x, y)
    return float(result.statistic), float(result.pvalue)


def v11_drift_effect_analysis(
    results, branch_audit, moving_model, static_model, *, output_root=None
):
    matched = results[
        results["environment"].eq("matched")
        & results["model"].isin([moving_model, static_model])
    ].pivot_table(
        index=["scenario", "seed"],
        columns="model",
        values="gains_cvar50",
    ).reset_index()
    matched["paired_cvar50_gap"] = (
        matched[moving_model] - matched[static_model]
    )
    contexts = matched.merge(
        branch_audit[
            [
                "scenario",
                "seed",
                "moving_prototype_drift_mean",
                "moving_prototype_drift_max",
                "moving_prototypes_changed",
            ]
        ],
        on=["scenario", "seed"],
        validate="one_to_one",
    )
    rows = []
    for scenario, group in contexts.groupby("scenario"):
        pearson, pearson_p = _safe_correlation(
            group["moving_prototype_drift_mean"],
            group["paired_cvar50_gap"],
            "pearson",
        )
        spearman, spearman_p = _safe_correlation(
            group["moving_prototype_drift_mean"],
            group["paired_cvar50_gap"],
            "spearman",
        )
        rows.append(
            {
                "scenario": scenario,
                "n_seeds": int(group["seed"].nunique()),
                "mean_drift": float(group["moving_prototype_drift_mean"].mean()),
                "movement_rate": float(group["moving_prototypes_changed"].mean()),
                "mean_paired_cvar50_gap": float(
                    group["paired_cvar50_gap"].mean()
                ),
                "pearson_drift_effect": pearson,
                "pearson_pvalue": pearson_p,
                "spearman_drift_effect": spearman,
                "spearman_pvalue": spearman_p,
            }
        )
    summary = pd.DataFrame(rows)
    if output_root is not None:
        root = Path(output_root)
        _atomic_csv(contexts, root / "drift_effect_contexts.csv")
        _atomic_csv(summary, root / "drift_effect_summary.csv")
    return {"contexts": contexts, "summary": summary}


def v11_decision_audit(
    *,
    primary_inference,
    benchmark_inference,
    mechanism,
    branch_audit,
    reference_audit,
    selection,
    moving_model,
    static_model,
    output_root=None,
):
    def relevant(frame, baseline):
        return frame[
            frame["scenario"].isin(V11_SCENARIOS)
            & frame["environment"].eq("matched")
            & frame["candidate"].eq(moving_model)
            & frame["baseline"].eq(baseline)
            & frame["metric"].eq("gains_cvar50_gap")
        ].copy()

    primary = relevant(primary_inference, static_model)
    benchmark = relevant(benchmark_inference, "proto_static_base")
    interpretation = mechanism[
        mechanism["model"].eq(moving_model)
        & mechanism["scenario"].isin(V11_SCENARIOS)
    ]
    interpretation_by_world = interpretation.groupby("scenario")[
        "interpretability_preserved"
    ].min()
    primary_both = bool(
        primary["scenario"].nunique() == len(V11_SCENARIOS)
        and (primary["ci_low"] > 0.0).all()
        and (primary["seed_win_rate"] >= 0.75).all()
    )
    benchmark_both = bool(
        benchmark["scenario"].nunique() == len(V11_SCENARIOS)
        and (benchmark["ci_low"] > 0.0).all()
        and (benchmark["seed_win_rate"] >= 0.75).all()
    )
    interpretability_both = bool(
        len(interpretation_by_world) == len(V11_SCENARIOS)
        and interpretation_by_world.astype(bool).all()
    )
    integrity = bool(
        not branch_audit.empty
        and branch_audit["pair_integrity_pass"].astype(bool).all()
    )
    movement_both = bool(
        not branch_audit.empty
        and branch_audit.groupby("scenario")["moving_prototypes_changed"].max().all()
    )
    constraints = bool(
        not branch_audit.empty
        and branch_audit["movement_constraint_pass"].astype(bool).all()
    )
    reference_ready = bool(
        not reference_audit.empty and reference_audit["reference_close"].all()
    )
    supported = bool(
        primary_both
        and benchmark_both
        and interpretability_both
        and integrity
        and movement_both
        and constraints
    )
    decision = {
        "schema": "moving_protohedge.v11.decision.v1",
        "selected_config_id": selection["config_id"],
        "moving_model": moving_model,
        "static_continuation_model": static_model,
        "development_gate_passed": bool(selection["development_viable"]),
        "causal_effect_positive_in_both_worlds": primary_both,
        "beats_original_static_in_both_worlds": benchmark_both,
        "interpretability_preserved_in_both_worlds": interpretability_both,
        "pair_integrity_passed": integrity,
        "movement_observed_in_both_worlds": movement_both,
        "movement_constraints_passed": constraints,
        "paper_reference_baseline_ready": reference_ready,
        "controlled_movement_claim_supported": supported,
        "publication_package_ready": bool(supported and reference_ready),
        "claim_language_if_supported": (
            "Controlled prototype movement improves lower-tail CVaR50 over both "
            "an equally updated static continuation and original static ProtoHedge "
            "in Black--Scholes and stochastic-volatility simulations while "
            "preserving case-based interpretability."
        ),
    }
    scenario_rows = []
    for comparison, frame in (
        ("matched_continuation", primary),
        ("original_static", benchmark),
    ):
        for row in frame.itertuples(index=False):
            scenario_rows.append(
                {
                    "comparison": comparison,
                    "scenario": row.scenario,
                    "estimate": float(row.estimate),
                    "ci_low": float(row.ci_low),
                    "ci_high": float(row.ci_high),
                    "seed_win_rate": float(row.seed_win_rate),
                    "n_seeds": int(row.n_seeds),
                    "positive_interval": bool(row.ci_low > 0.0),
                }
            )
    scenario_frame = pd.DataFrame(scenario_rows)
    if output_root is not None:
        root = Path(output_root)
        _write_json_atomic(decision, root / "decision_audit.json")
        _atomic_csv(scenario_frame, root / "decision_scenario_evidence.csv")
    return {"decision": decision, "scenario_evidence": scenario_frame}


def summarize_v11(
    confirmation,
    *,
    output_root,
    bootstrap_repeats=1000,
    random_state=20260915,
):
    if isinstance(confirmation, dict) and confirmation.get("status") != "complete":
        return {
            "status": confirmation.get("status", "not_run"),
            "reason": confirmation.get("reason", "Confirmation is unavailable"),
        }
    if isinstance(confirmation, dict):
        results = confirmation["results"]
        mechanism = confirmation["mechanism"]
        branch_audit = confirmation["branch_audit"]
        selection = confirmation["selection"]
        moving_model = confirmation["moving_model"]
        static_model = confirmation["static_continuation_model"]
    else:
        confirmation_root = Path(output_root) / "confirmation"
        results = pd.read_csv(confirmation_root / "confirmation_results.csv")
        mechanism = pd.read_csv(confirmation_root / "mechanism_results.csv")
        branch_audit = pd.read_csv(
            confirmation_root / "branch_integrity_audit.csv"
        )
        selection = json.loads(
            (Path(output_root) / "development" / "locked_selection.json").read_text()
        )
        moving_model = _candidate_name(selection)
        static_model = _static_name(selection["schedule"])

    analysis_root = Path(output_root) / "analysis"
    analysis_root.mkdir(parents=True, exist_ok=True)
    effects = v9.summarize_v9_effects(results, output_root=analysis_root)
    primary = v9.run_v9_paired_inference(
        results,
        output_root=analysis_root / "primary_inference",
        repeats=int(bootstrap_repeats),
        random_state=int(random_state),
        environments=("matched",),
    )
    benchmark = v9.run_v9_paired_inference(
        _benchmark_inference_input(results, moving_model),
        output_root=analysis_root / "original_static_inference",
        repeats=int(bootstrap_repeats),
        random_state=int(random_state) + 1,
        environments=("matched",),
    )
    interpretability = v9.v9_interpretability_summary(
        mechanism, output_root=analysis_root
    )
    stability = v9.run_v9_seed_stability(mechanism, output_root=analysis_root)
    reference = v10.v10_paper_reference_audit(
        results, output_root=analysis_root
    )
    paper_encoder_reference = v11_paper_encoder_reference_audit(
        results, output_root=analysis_root
    )
    drift_effect = v11_drift_effect_analysis(
        results,
        branch_audit,
        moving_model,
        static_model,
        output_root=analysis_root,
    )
    decision = v11_decision_audit(
        primary_inference=primary["summary"],
        benchmark_inference=benchmark["summary"],
        mechanism=mechanism,
        branch_audit=branch_audit,
        reference_audit=reference,
        selection=selection,
        moving_model=moving_model,
        static_model=static_model,
        output_root=analysis_root,
    )
    return {
        "status": "complete",
        "effects": effects,
        "primary_inference": primary,
        "original_static_inference": benchmark,
        "interpretability": interpretability,
        "stability": stability,
        "reference_audit": reference,
        "paper_encoder_reference_audit": paper_encoder_reference,
        "drift_effect": drift_effect,
        "decision": decision,
    }


def load_v11_confirmation(output_root):
    root = Path(output_root) / "confirmation"
    skipped = root / "skipped.json"
    if skipped.exists() and not (root / "confirmation_results.csv").exists():
        return json.loads(skipped.read_text())
    selection = json.loads(
        (Path(output_root) / "development" / "locked_selection.json").read_text()
    )
    return {
        "status": "complete",
        "results": pd.read_csv(root / "confirmation_results.csv"),
        "mechanism": pd.read_csv(root / "mechanism_results.csv"),
        "branch_audit": pd.read_csv(root / "branch_integrity_audit.csv"),
        "selection": selection,
        "moving_model": _candidate_name(selection),
        "static_continuation_model": _static_name(selection["schedule"]),
    }


def run_v11_study(
    *,
    output_root,
    profile="large",
    repo_root=None,
    include_reference_encoder_control=True,
):
    """Run the immutable, resumable V11 development and confirmation workflow."""
    repo_root = find_repo_root(repo_root)
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    freeze_v11_protocol(
        output_root,
        profile,
        include_reference_encoder_control=include_reference_encoder_control,
    )
    development = run_v11_development(
        output_root=output_root, profile=profile, repo_root=repo_root
    )
    confirmation = run_v11_confirmation(
        output_root=output_root,
        selection=development["selection"],
        profile=profile,
        repo_root=repo_root,
        include_reference_encoder_control=include_reference_encoder_control,
    )
    analysis = summarize_v11(
        confirmation,
        output_root=output_root,
        bootstrap_repeats=v11_profile(profile)["bootstrap_repeats"],
    )
    return {
        "development": development,
        "confirmation": confirmation,
        "analysis": analysis,
    }
