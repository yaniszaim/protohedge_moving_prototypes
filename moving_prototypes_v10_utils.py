"""Projection-stabilized V10 confirmation study for moving ProtoHedge.

The central V10 comparison is deliberately narrow.  A static ProtoHedge model
is first trained to its selected validation checkpoint.  Two continuations are
then initialized from that exact state.  The learned projection is frozen in
both branches, the prototype actions remain trainable in both branches, and
only the moving branch exposes prototype positions to gradient descent.

Development simulations select one anchor/LR/geometry rule jointly across the
Black--Scholes and stochastic-volatility worlds.  Fresh seeds and independent
paths are opened only after that rule is written to disk.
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

from deephedging import moving_prototypes_v9_utils as v9
from deephedging.base_torch import torchCast
from deephedging.conformal_protohedge_utils import find_repo_root
from deephedging.prototype_extraction_torch import (
    build_prototype_payload,
    save_prototype_payload,
    validate_prototype_payload,
)
from deephedging.real_data_analysis_torch import sha256_file
from deephedging.run_train_torch import build_experiment_components, run_experiment


V10_SCHEMA = "moving_protohedge.projection_stabilized.v10"
V10_ARTIFACT_SCHEMA = "moving_protohedge.v10.model.v1"
V10_FEATURES = list(v9.V9_FEATURES)
V10_OBJECTIVE = copy.deepcopy(v9.V9_OBJECTIVE)
V10_SCENARIOS = ("black_scholes", "stochastic_volatility")
V10_ANCHOR_GRID = (1e-4, 1e-3, 1e-2)
V10_PROTOTYPE_LR_GRID = (0.01, 0.05, 0.10)
V10_GEOMETRIES = ("free", "projected")

# This build differs only by guarding PyTorch gradient clipping when an
# optimizer group is intentionally frozen. Completed artifacts never entered
# the failing empty-gradient branch, so their numerical training path is
# unchanged and they remain safe to resume from.
V10_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256 = frozenset(
    {"c737c0044b3e5fe36ebb37f41ddc1c988d03b31cc56fc88bd99abae99fc58bc8"}
)


V10_PROFILES = {
    "smoke": {
        "development": {
            "screen_seeds": [1101],
            "promotion_seeds": [2201],
            "base_epochs": 4,
            "continuation_epochs": 3,
            "train_samples": 128,
            "val_samples": 64,
            "batch_size": 32,
            "grid_limit": 3,
            "promote": 2,
        },
        "confirmation": {
            "seeds": [9901],
            "reference_control_seeds": [9901],
            "base_epochs": 5,
            "continuation_epochs": 3,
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
            "screen_seeds": [11001],
            "promotion_seeds": [22001, 22003, 22007],
            "base_epochs": 800,
            "continuation_epochs": 200,
            "train_samples": 10000,
            "val_samples": 1000,
            "batch_size": 32,
            "grid_limit": None,
            "promote": 3,
        },
        "confirmation": {
            "seeds": [51001, 51007, 51013, 51019, 51031, 51043, 51047, 51059],
            "reference_control_seeds": [51001, 51007, 51013],
            "base_epochs": 800,
            "continuation_epochs": 200,
            "train_samples": 10000,
            "val_samples": 1000,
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
            "screen_seeds": [11001, 11003],
            "promotion_seeds": [22001, 22003, 22007, 22009],
            "base_epochs": 800,
            "continuation_epochs": 300,
            "train_samples": 10000,
            "val_samples": 2000,
            "batch_size": 32,
            "grid_limit": None,
            "promote": 3,
        },
        "confirmation": {
            "seeds": [
                51001,
                51007,
                51013,
                51019,
                51031,
                51043,
                51047,
                51059,
                51061,
                51071,
            ],
            "reference_control_seeds": [51001, 51007, 51013, 51019],
            "base_epochs": 800,
            "continuation_epochs": 300,
            "train_samples": 10000,
            "val_samples": 2000,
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
            raise ValueError(f"{label} changed; use a new V10 output root")
    else:
        _write_json_atomic(payload, path)
    return path


def v10_profile(name="large"):
    name = str(name).lower()
    if name not in V10_PROFILES:
        raise KeyError(f"Unknown V10 profile '{name}'; choose {sorted(V10_PROFILES)}")
    result = copy.deepcopy(V10_PROFILES[name])
    result["name"] = name
    _validate_profile(result)
    return result


def _validate_profile(profile):
    development = profile["development"]
    confirmation = profile["confirmation"]
    development_seeds = set(map(int, development["screen_seeds"])) | set(
        map(int, development["promotion_seeds"])
    )
    confirmation_seeds = set(map(int, confirmation["seeds"]))
    if development_seeds & confirmation_seeds:
        raise ValueError("V10 development and confirmation seeds must be disjoint")
    if set(map(int, development["screen_seeds"])) & set(
        map(int, development["promotion_seeds"])
    ):
        raise ValueError("V10 screen and promotion seeds must be disjoint")
    if not set(map(int, confirmation["reference_control_seeds"])).issubset(
        confirmation_seeds
    ):
        raise ValueError("Reference-control seeds must be confirmation seeds")
    for section in (development, confirmation):
        if int(section["base_epochs"]) < 1 or int(section["continuation_epochs"]) < 2:
            raise ValueError("V10 needs positive base epochs and at least two continuation epochs")
    return True


def v10_code_fingerprint(repo_root=None):
    repo_root = find_repo_root(repo_root)
    files = (
        "agents_torch.py",
        "base_torch.py",
        "gym_torch.py",
        "moving_prototypes_v9_utils.py",
        "moving_prototypes_v10_utils.py",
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
            raise FileNotFoundError(f"V10 fingerprint source is missing: {path}")
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def v10_protocol(profile="large", *, include_reference_encoder_control=True):
    cfg = v10_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    return {
        "schema": V10_SCHEMA,
        "profile": cfg,
        "research_question": (
            "Does moving prototype position alone improve ProtoHedge CVaR50 in both "
            "published simulation worlds after the projection has been learned?"
        ),
        "primary_estimand": (
            "equal-seed paired moving-minus-static-continuation empirical CVaR50 "
            "on independent matched paths"
        ),
        "benchmark_estimand": (
            "equal-seed paired moving-continuation-minus-original-static-checkpoint "
            "empirical CVaR50"
        ),
        "causal_pair": {
            "common_start": "exact selected static ProtoHedge state_dict",
            "common_data_and_rng": True,
            "projection_frozen_from_continuation_epoch_zero": True,
            "prototype_actions_continue_in_both_branches": True,
            "only_moving_branch_has_prototype_position_gradients": True,
        },
        "development": {
            "firewall": "validation simulations only; no confirmation path is generated",
            "grid": {
                "anchor_weight": list(V10_ANCHOR_GRID),
                "prototype_lr_scale": list(V10_PROTOTYPE_LR_GRID),
                "geometry_after_promotion": list(V10_GEOMETRIES),
            },
            "selection_rule": (
                "screen anchored-free settings, promote the top settings, compare free "
                "and projected geometry, then maximize the worse mean CVaR50 effect "
                "across Black--Scholes and stochastic volatility"
            ),
            "one_rule_for_both_worlds": True,
        },
        "confirmation": {
            "fresh_seeds": True,
            "primary_metric": "gains_cvar50",
            "secondary_metrics": [
                "gains_cvar05",
                "gains_cvar01",
                "gains_mean",
                "gross_hedging_error_rmse",
                "cost_mean",
                "trade_bound_occupancy",
            ],
            "inference": "nested paired path bootstrap and seed bootstrap",
            "strong_claim": (
                "95% CI lower bound is positive in each simulation world, seed win "
                "rate is at least 75%, cloned-state audits pass, and case-based "
                "interpretability is preserved"
            ),
        },
        "prototype_counts": {"black_scholes": 100, "stochastic_volatility": 500},
        "reference_encoder_control": bool(include_reference_encoder_control),
        "tensorflow_role": (
            "No TensorFlow training is required. Published values are a reference "
            "audit for the PyTorch baseline, not the final implementation platform."
        ),
    }


def freeze_v10_protocol(output_root, profile="large", **kwargs):
    output_root = Path(output_root)
    payload = v10_protocol(profile, **kwargs)
    payload["protocol_sha256"] = _json_hash(payload)
    path = output_root / "frozen_v10_protocol.json"
    _guard_json(payload, path, "V10 protocol")
    return payload, path


def v10_workload(profile="large", *, include_reference_encoder_control=True):
    cfg = v10_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    development = cfg["development"]
    confirmation = cfg["confirmation"]
    grid_count = len(V10_ANCHOR_GRID) * len(V10_PROTOTYPE_LR_GRID)
    if development.get("grid_limit") is not None:
        grid_count = min(grid_count, int(development["grid_limit"]))
    promoted = min(int(development["promote"]), grid_count)
    rows = [
        {
            "stage": "development_screen",
            "scenario_seed_contexts": 2 * len(development["screen_seeds"]),
            "full_base_fits_per_context": 2,
            "continuation_fits_per_context": 1 + grid_count,
            "base_epochs": development["base_epochs"],
            "continuation_epochs": development["continuation_epochs"],
        },
        {
            "stage": "development_promotion",
            "scenario_seed_contexts": 2 * len(development["promotion_seeds"]),
            "full_base_fits_per_context": 2,
            "continuation_fits_per_context": 2 + 2 * promoted,
            "base_epochs": development["base_epochs"],
            "continuation_epochs": development["continuation_epochs"],
        },
        {
            "stage": "fresh_confirmation",
            "scenario_seed_contexts": 2 * len(confirmation["seeds"]),
            "full_base_fits_per_context": 2,
            "continuation_fits_per_context": 2,
            "base_epochs": confirmation["base_epochs"],
            "continuation_epochs": confirmation["continuation_epochs"],
        },
    ]
    frame = pd.DataFrame(rows)
    frame["maximum_neural_fits"] = frame["scenario_seed_contexts"] * (
        frame["full_base_fits_per_context"] + frame["continuation_fits_per_context"]
    )
    if include_reference_encoder_control:
        frame.loc[frame["stage"].eq("fresh_confirmation"), "maximum_neural_fits"] += (
            2 * len(confirmation["reference_control_seeds"])
        )
    return frame


def v10_development_grid(limit=None):
    rows = []
    for anchor, lr_scale in itertools.product(
        V10_ANCHOR_GRID, V10_PROTOTYPE_LR_GRID
    ):
        base_id = (
            f"a{anchor:.0e}_lr{lr_scale:.2f}".replace("+", "").replace(".", "p")
        )
        rows.append(
            {
                "base_config_id": base_id,
                "config_id": f"{base_id}__free",
                "anchor_weight": float(anchor),
                "prototype_lr_scale": float(lr_scale),
                "geometry": "free",
            }
        )
    if limit is not None:
        rows = rows[: int(limit)]
    return rows


def _with_geometry(spec, geometry):
    geometry = str(geometry)
    if geometry not in V10_GEOMETRIES:
        raise KeyError(f"Unknown V10 geometry '{geometry}'")
    result = copy.deepcopy(spec)
    result["geometry"] = geometry
    result["config_id"] = f"{result['base_config_id']}__{geometry}"
    return result


def _project_epoch(epochs):
    epochs = int(epochs)
    return max(1, min(epochs - 1, int(math.floor(0.75 * epochs))))


def v10_continuation_training_config(
    seed,
    epochs,
    batch_size,
    spec,
    *,
    moving,
):
    """Return the matched continuation schedule for one branch.

    Static branches receive the same regularization constants.  Those terms
    cannot update a fixed prototype buffer, so action-layer optimization remains
    matched while the moving branch additionally receives position gradients.
    """
    geometry = str(spec["geometry"])
    projection_epoch = _project_epoch(epochs) if geometry == "projected" else None
    selection_min_epoch = projection_epoch if geometry == "projected" else 0
    training = v9._training_config(
        int(seed),
        int(epochs),
        int(batch_size),
        selection_min_epoch=int(selection_min_epoch),
        learn_prototypes=True,
        anchor_weight=float(spec["anchor_weight"]),
        prototype_lr_scale=float(spec["prototype_lr_scale"]),
        unfreeze_epoch=0,
        projection_epoch=(projection_epoch if bool(moving) else None),
        projection_freeze_epoch=0,
    )
    return training


def v10_continuation_pair_spec(seed, epochs, batch_size, spec):
    # Anchor and prototype-LR values are mathematically inactive when prototypes
    # are fixed. Normalize them so one deterministic static continuation can be
    # reused by every candidate with the same geometry.
    static_spec = {
        **copy.deepcopy(spec),
        "anchor_weight": 0.0,
        "prototype_lr_scale": 1.0,
    }
    static = v10_continuation_training_config(
        seed, epochs, batch_size, static_spec, moving=False
    )
    moving = v10_continuation_training_config(
        seed, epochs, batch_size, spec, moving=True
    )
    differing = {
        key
        for key in set(static) | set(moving)
        if static.get(key) != moving.get(key)
    }
    expected = {"proto_anchor_weight", "prototype_lr_scale"}
    if spec["geometry"] == "projected":
        expected.add("prototype_projection_epoch")
    if differing != expected:
        raise AssertionError(f"Unexpected continuation differences: {sorted(differing)}")
    return {
        "static_training": static,
        "moving_training": moving,
        "training_differences": sorted(differing),
        "inactive_static_fields": ["proto_anchor_weight", "prototype_lr_scale"],
        "model_difference": "learn_prototypes=False versus True",
    }


def _vanilla_model_config():
    return v9._vanilla_model_config()


def _prototype_model_config(
    prototype_path,
    *,
    moving,
    projection_mode="learned",
):
    # The projected agent has inert audit buffers even when no snap is requested.
    # Using it for every V10 branch makes the checkpoint key set exactly identical.
    return v9._prototype_model_config(
        prototype_path,
        learn_prototypes=bool(moving),
        proto_variant="projected",
        projection_mode=projection_mode,
    )


def _base_training_config(seed, epochs, batch_size):
    return v9._training_config(
        int(seed), int(epochs), int(batch_size), selection_min_epoch=1
    )


def _artifact_request(
    world,
    model,
    training,
    prototype_path,
    initial_state_path,
    purpose,
):
    return {
        "world": copy.deepcopy(world),
        "model": copy.deepcopy(model),
        "training": copy.deepcopy(training),
        "objective": copy.deepcopy(V10_OBJECTIVE),
        "prototype_path": (
            None if prototype_path is None else str(Path(prototype_path).resolve())
        ),
        "prototype_sha256": (
            None if prototype_path is None else sha256_file(prototype_path)
        ),
        "initial_state_path": (
            None if initial_state_path is None else str(Path(initial_state_path).resolve())
        ),
        "initial_state_sha256": (
            None if initial_state_path is None else sha256_file(initial_state_path)
        ),
        "purpose": str(purpose),
    }


def _artifact_ready(path, request, repo_root):
    path = Path(path)
    metadata_path = path / "metadata.json"
    state_path = path / "gym_state.pt"
    if not metadata_path.exists() or not state_path.exists():
        return False
    try:
        metadata = json.loads(metadata_path.read_text())
        artifact_code = metadata.get("code_sha256")
        code_compatible = bool(
            artifact_code == v10_code_fingerprint(repo_root)
            or artifact_code in V10_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256
        )
        return bool(
            metadata.get("schema") == V10_ARTIFACT_SCHEMA
            and metadata.get("request_sha256") == _json_hash(request)
            and metadata.get("state_sha256") == sha256_file(state_path)
            and code_compatible
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False


def _state_distance(left, right, token):
    keys = sorted(key for key in left if token in key and key in right)
    if not keys:
        return 0.0
    squared = 0.0
    for key in keys:
        difference = left[key].detach().cpu().float() - right[key].detach().cpu().float()
        squared += float(difference.pow(2).sum().item())
    return float(math.sqrt(squared))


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
        "schema": V10_ARTIFACT_SCHEMA,
        "model_name": str(model_name),
        "request": request,
        "request_sha256": _json_hash(request),
        "config": result["config"],
        "state_sha256": sha256_file(state_path),
        "code_sha256": v10_code_fingerprint(repo_root),
        "selected_epoch": int(history.get("best_epoch", -1)),
        "selected_score": float(history.get("best_score", np.nan)),
        "completed_epochs": int(history.get("completed_epochs", 0)),
        "initial_train_loss": float(history.get("init_loss", np.nan)),
        "prototype_projection_event": history.get("prototype_projection_event"),
        "selected_prototype_drift_l2_mean": float(
            history.get("selected_prototype_drift_l2_mean", np.nan)
        ),
        "selected_projection_parameter_change_l2": float(
            history.get("selected_projection_parameter_change_l2", np.nan)
        ),
        "projection_state_distance_from_start": (
            np.nan
            if initial_state is None
            else _state_distance(initial_state, selected_state, "pre_mlp")
        ),
        "prototype_state_distance_from_start": (
            np.nan
            if initial_state is None
            else _state_distance(initial_state, selected_state, "agent.prototypes")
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
    prototype_path=None,
    initial_state_path=None,
    purpose,
    repo_root=None,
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
    print(f"Training V10 {model_name} -> {artifact_dir}")
    result = run_experiment(
        override_world=world,
        override_model=model,
        override_training=training,
        override_objective=V10_OBJECTIVE,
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
        "feature_names": sorted(V10_FEATURES),
        "n_inst": result["world"].nInst,
        "training_result": result["training_result"],
        "val_result": result["val_result"],
        "history": result["history"],
        "metadata": metadata,
        "trained_now": True,
    }


def _prototype_extraction_contract_compatible(payload, expected_contract):
    stored_contract = payload.get("v10_extraction_contract")
    stored_hash = payload.get("v10_extraction_contract_sha256")
    if not isinstance(stored_contract, dict):
        return False
    if stored_hash != _json_hash(stored_contract):
        return False
    if stored_contract == expected_contract:
        return True
    stored_contract = copy.deepcopy(stored_contract)
    expected_contract = copy.deepcopy(expected_contract)
    stored_code = stored_contract.pop("code_sha256", None)
    expected_contract.pop("code_sha256", None)
    return bool(
        stored_code in V10_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256
        and _json_hash(stored_contract) == _json_hash(expected_contract)
    )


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
        initial_state_path=None,
        purpose="training-only prototype source",
        repo_root=repo_root,
    )
    source_state_path = root / "vanilla_deep_hedging" / "gym_state.pt"
    extraction_contract = {
        "schema": "moving_protohedge.v10.prototype_source.v1",
        "source_state_sha256": sha256_file(source_state_path),
        "scenario": str(scenario),
        "seed": int(seed),
        "n_prototypes": int(n_prototypes),
        "feature_names": sorted(V10_FEATURES),
        "partition": "training_only",
        "code_sha256": v10_code_fingerprint(repo_root),
    }
    extraction_hash = _json_hash(extraction_contract)
    prototype_path = root / f"training_only_prototypes_k{int(n_prototypes)}.pkl"
    payload = None
    if prototype_path.exists():
        try:
            with open(prototype_path, "rb") as handle:
                candidate = pickle.load(handle)
            validate_prototype_payload(candidate)
            if _prototype_extraction_contract_compatible(
                candidate, extraction_contract
            ):
                payload = candidate
        except (OSError, EOFError, ValueError, TypeError, pickle.UnpicklingError):
            payload = None

    if payload is None:
        source_result = source.get("training_result")
        if source_result is None:
            source_result = v9.evaluate_gym_in_batches(
                source["gym"], source["train_data"], batch_size=2048,
                return_paths=True,
            )
        payload = build_prototype_payload(
            world=source["world"],
            result=source_result,
            n_prototypes=int(n_prototypes),
            feature_names=V10_FEATURES,
            random_state=int(seed),
            max_points=None,
        )
        payload["v10_source_partition"] = "training_only"
        payload["v10_scenario"] = str(scenario)
        payload["v10_seed"] = int(seed)
        payload["v10_extraction_contract"] = extraction_contract
        payload["v10_extraction_contract_sha256"] = extraction_hash
        save_prototype_payload(payload, prototype_path)
    validate_prototype_payload(payload)
    return source, prototype_path, payload


def _ensure_context_base(
    *,
    context_root,
    scenario,
    seed,
    base_epochs,
    train_samples,
    val_samples,
    batch_size,
    repo_root,
):
    world = v9._training_world(scenario, seed, train_samples, val_samples)
    training = _base_training_config(seed, base_epochs, batch_size)
    n_prototypes = v9._prototype_count(scenario)
    source, prototype_path, payload = _ensure_vanilla_source(
        root=context_root,
        scenario=scenario,
        seed=seed,
        world=world,
        training=training,
        n_prototypes=n_prototypes,
        repo_root=repo_root,
    )
    base_dir = Path(context_root) / "proto_static_base"
    base = _fit_or_load(
        artifact_dir=base_dir,
        model_name="proto_static_base",
        world=world,
        model=_prototype_model_config(prototype_path, moving=False),
        training=training,
        prototype_path=prototype_path,
        initial_state_path=None,
        purpose="published static ProtoHedge base checkpoint",
        repo_root=repo_root,
    )
    return {
        "world": world,
        "source": source,
        "prototype_path": prototype_path,
        "prototype_payload": payload,
        "base": base,
        "base_dir": base_dir,
        "base_state_path": base_dir / "gym_state.pt",
        "n_prototypes": n_prototypes,
    }


def _validation_metrics(fitted, batch_size=2048):
    result = v9._validation_result(fitted, batch_size=batch_size)
    return v9.v9_result_metrics(result, fitted["val_world"].data.market)


def _branch_names(geometry):
    geometry = str(geometry)
    return {
        "static": f"proto_static_continuation_{geometry}",
        "moving": f"moving_projection_stabilized_{geometry}",
    }


def _fit_continuation_pair(
    *,
    context_root,
    base_context,
    seed,
    spec,
    continuation_epochs,
    batch_size,
    repo_root,
):
    names = _branch_names(spec["geometry"])
    pair = v10_continuation_pair_spec(
        seed, continuation_epochs, batch_size, spec
    )
    static_dir = Path(context_root) / names["static"]
    moving_dir = Path(context_root) / f"{names['moving']}__{spec['base_config_id']}"
    common = {
        "world": base_context["world"],
        "prototype_path": base_context["prototype_path"],
        "initial_state_path": base_context["base_state_path"],
        "repo_root": repo_root,
    }
    static = _fit_or_load(
        artifact_dir=static_dir,
        model_name=names["static"],
        model=_prototype_model_config(
            base_context["prototype_path"], moving=False
        ),
        training=pair["static_training"],
        purpose=(
            "projection-frozen static continuation from exact base checkpoint; "
            f"geometry schedule={spec['geometry']}"
        ),
        **common,
    )
    moving = _fit_or_load(
        artifact_dir=moving_dir,
        model_name=names["moving"],
        model=_prototype_model_config(
            base_context["prototype_path"], moving=True
        ),
        training=pair["moving_training"],
        purpose=(
            "projection-frozen moving continuation from exact base checkpoint; "
            f"geometry={spec['geometry']}"
        ),
        **common,
    )
    return {
        "names": names,
        "pair_spec": pair,
        "static": static,
        "moving": moving,
        "static_dir": static_dir,
        "moving_dir": moving_dir,
    }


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
    geometries = sorted({str(spec["geometry"]) for spec in specs})
    for scenario in V10_SCENARIOS:
        for seed_value in seeds:
            seed = int(seed_value)
            context_root = output_root / stage / scenario / f"seed_{seed}"
            base_context = _ensure_context_base(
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
                    "geometry": "base",
                    "anchor_weight": 0.0,
                    "prototype_lr_scale": 0.0,
                    "selected_epoch": base_context["base"]["metadata"]["selected_epoch"],
                    **base_metrics,
                }],
                result_path,
                ["stage", "scenario", "seed", "model", "config_id"],
            )

            static_cache = {}
            for geometry in geometries:
                representative = next(
                    spec for spec in specs if spec["geometry"] == geometry
                )
                fitted = _fit_continuation_pair(
                    context_root=context_root,
                    base_context=base_context,
                    seed=seed,
                    spec=representative,
                    continuation_epochs=continuation_epochs,
                    batch_size=batch_size,
                    repo_root=repo_root,
                )
                static_cache[geometry] = fitted["static"]
                static_metrics = _validation_metrics(fitted["static"])
                _upsert_csv(
                    [{
                        "stage": stage,
                        "scenario": scenario,
                        "seed": seed,
                        "model": fitted["names"]["static"],
                        "baseline": "proto_static_base",
                        "config_id": f"static_{geometry}",
                        "geometry": geometry,
                        "anchor_weight": np.nan,
                        "prototype_lr_scale": np.nan,
                        "initial_state_sha256": fitted["static"]["metadata"]["request"]["initial_state_sha256"],
                        "initial_train_loss": fitted["static"]["metadata"]["initial_train_loss"],
                        "selected_epoch": fitted["static"]["metadata"]["selected_epoch"],
                        **static_metrics,
                    }],
                    result_path,
                    ["stage", "scenario", "seed", "model", "config_id"],
                )
                # The representative moving fit is reused below through its artifact.
                del fitted["moving"]
                gc.collect()

            for spec in specs:
                fitted = _fit_continuation_pair(
                    context_root=context_root,
                    base_context=base_context,
                    seed=seed,
                    spec=spec,
                    continuation_epochs=continuation_epochs,
                    batch_size=batch_size,
                    repo_root=repo_root,
                )
                moving_metrics = _validation_metrics(fitted["moving"])
                static_metrics = _validation_metrics(static_cache[spec["geometry"]])
                row = {
                    "stage": stage,
                    "scenario": scenario,
                    "seed": seed,
                    "model": fitted["names"]["moving"],
                    "baseline": fitted["names"]["static"],
                    **spec,
                    "initial_state_sha256": fitted["moving"]["metadata"]["request"]["initial_state_sha256"],
                    "initial_train_loss": fitted["moving"]["metadata"]["initial_train_loss"],
                    "selected_epoch": fitted["moving"]["metadata"]["selected_epoch"],
                    "prototype_drift_mean": fitted["moving"]["metadata"]["selected_prototype_drift_l2_mean"],
                    "projection_state_distance_from_start": fitted["moving"]["metadata"]["projection_state_distance_from_start"],
                    "paired_cvar50_gap": moving_metrics["gains_cvar50"] - static_metrics["gains_cvar50"],
                    "paired_cvar05_gap": moving_metrics["gains_cvar05"] - static_metrics["gains_cvar05"],
                    **moving_metrics,
                }
                _upsert_csv(
                    [row],
                    result_path,
                    ["stage", "scenario", "seed", "model", "config_id"],
                )
                del fitted["moving"]
                gc.collect()
            del base_context
            gc.collect()
    return pd.read_csv(result_path)


def rank_v10_development(results, *, expected_seeds=None):
    moving = results[
        results["model"].astype(str).str.startswith("moving_projection_stabilized")
    ].copy()
    if moving.empty:
        return {"scenario": pd.DataFrame(), "cross_world": pd.DataFrame()}
    group_keys = [
        "config_id",
        "base_config_id",
        "anchor_weight",
        "prototype_lr_scale",
        "geometry",
        "scenario",
    ]
    scenario = (
        moving.groupby(group_keys, as_index=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_paired_cvar50_gap=("paired_cvar50_gap", "mean"),
            median_paired_cvar50_gap=("paired_cvar50_gap", "median"),
            minimum_paired_cvar50_gap=("paired_cvar50_gap", "min"),
            cvar50_win_rate=("paired_cvar50_gap", lambda x: float(np.mean(x > 0.0))),
            mean_paired_cvar05_gap=("paired_cvar05_gap", "mean"),
            mean_prototype_drift=("prototype_drift_mean", "mean"),
            maximum_projection_change=("projection_state_distance_from_start", "max"),
        )
    )
    if expected_seeds is not None:
        scenario = scenario[
            scenario["n_seeds"].eq(len(tuple(expected_seeds)))
        ].copy()
    cross_keys = [
        "config_id",
        "base_config_id",
        "anchor_weight",
        "prototype_lr_scale",
        "geometry",
    ]
    cross_world = (
        scenario.groupby(cross_keys, as_index=False)
        .agg(
            n_scenarios=("scenario", "nunique"),
            worst_world_mean_cvar50_gap=("mean_paired_cvar50_gap", "min"),
            mean_world_cvar50_gap=("mean_paired_cvar50_gap", "mean"),
            worst_seed_effect=("minimum_paired_cvar50_gap", "min"),
            minimum_world_win_rate=("cvar50_win_rate", "min"),
            mean_cvar05_gap=("mean_paired_cvar05_gap", "mean"),
            maximum_projection_change=("maximum_projection_change", "max"),
        )
    )
    cross_world = cross_world[cross_world["n_scenarios"].eq(len(V10_SCENARIOS))]
    cross_world["both_worlds_positive"] = (
        cross_world["worst_world_mean_cvar50_gap"] > 0.0
    )
    cross_world = cross_world.sort_values(
        [
            "both_worlds_positive",
            "worst_world_mean_cvar50_gap",
            "mean_world_cvar50_gap",
            "minimum_world_win_rate",
            "config_id",
        ],
        ascending=[False, False, False, False, True],
    ).reset_index(drop=True)
    return {"scenario": scenario, "cross_world": cross_world}


def run_v10_development(*, output_root, profile="large", repo_root=None):
    repo_root = find_repo_root(repo_root)
    output_root = Path(output_root).resolve() / "development"
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = v10_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    development = cfg["development"]
    grid = v10_development_grid(development.get("grid_limit"))
    _guard_json(
        {
            "profile": cfg["name"],
            "grid": grid,
            "scenarios": list(V10_SCENARIOS),
            "code_sha256": v10_code_fingerprint(repo_root),
        },
        output_root / "development_contract.json",
        "V10 development contract",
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
    screen_ranking = rank_v10_development(
        screen, expected_seeds=development["screen_seeds"]
    )
    cross_screen = screen_ranking["cross_world"]
    promote_count = min(int(development["promote"]), len(cross_screen))
    if promote_count < 1:
        raise RuntimeError("V10 screen is incomplete; no setting can be promoted")
    promoted_base = cross_screen.head(promote_count)[
        ["base_config_id", "anchor_weight", "prototype_lr_scale"]
    ].to_dict("records")
    promoted = []
    for base_spec in promoted_base:
        base = {
            **base_spec,
            "config_id": f"{base_spec['base_config_id']}__free",
            "geometry": "free",
        }
        promoted.extend(_with_geometry(base, geometry) for geometry in V10_GEOMETRIES)
    _guard_json(promoted, output_root / "promoted_settings.json", "V10 promotion list")
    _atomic_csv(screen_ranking["scenario"], output_root / "screen_scenario_ranking.csv")
    _atomic_csv(cross_screen, output_root / "screen_cross_world_ranking.csv")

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
    promotion_ranking = rank_v10_development(
        promotion, expected_seeds=development["promotion_seeds"]
    )
    cross_promotion = promotion_ranking["cross_world"]
    if cross_promotion.empty:
        raise RuntimeError("V10 promotion is incomplete")
    _atomic_csv(
        promotion_ranking["scenario"], output_root / "promotion_scenario_ranking.csv"
    )
    _atomic_csv(cross_promotion, output_root / "promotion_cross_world_ranking.csv")
    winner = cross_promotion.iloc[0]
    selection = {
        "schema": "moving_protohedge.v10.selection.v1",
        "selected_config_id": str(winner["config_id"]),
        "base_config_id": str(winner["base_config_id"]),
        "anchor_weight": float(winner["anchor_weight"]),
        "prototype_lr_scale": float(winner["prototype_lr_scale"]),
        "geometry": str(winner["geometry"]),
        "continuation_epochs": int(development["continuation_epochs"]),
        "selection_metric": (
            "maximum worst-world equal-seed mean paired validation CVaR50 gap"
        ),
        "worst_world_mean_cvar50_gap": float(
            winner["worst_world_mean_cvar50_gap"]
        ),
        "mean_world_cvar50_gap": float(winner["mean_world_cvar50_gap"]),
        "minimum_world_win_rate": float(winner["minimum_world_win_rate"]),
        "validation_both_worlds_positive": bool(winner["both_worlds_positive"]),
        "confirmation_data_opened": False,
    }
    _guard_json(selection, output_root / "locked_selection.json", "V10 selection")
    return {
        "screen_results": screen,
        "screen_ranking": screen_ranking,
        "promotion_results": promotion,
        "promotion_ranking": promotion_ranking,
        "selection": selection,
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
    projection_static = _state_distance(base_state, static_state, "pre_mlp")
    projection_moving = _state_distance(base_state, moving_state, "pre_mlp")
    static_prototype_change = _state_distance(
        base_state, static_state, "agent.prototypes"
    )
    moving_prototype_change = _state_distance(
        base_state, moving_state, "agent.prototypes"
    )
    exact_start = bool(
        static_meta["request"]["initial_state_sha256"] == base_hash
        and moving_meta["request"]["initial_state_sha256"] == base_hash
    )
    return {
        "scenario": str(scenario),
        "seed": int(seed),
        "config_id": str(spec["config_id"]),
        "geometry": str(spec["geometry"]),
        "base_state_sha256": base_hash,
        "static_initial_state_sha256": static_meta["request"]["initial_state_sha256"],
        "moving_initial_state_sha256": moving_meta["request"]["initial_state_sha256"],
        "exact_common_start": exact_start,
        "initial_train_loss_absolute_gap": float(initial_loss_gap),
        "initial_outputs_match": bool(initial_loss_gap <= 1e-8),
        "static_projection_change_l2": float(projection_static),
        "moving_projection_change_l2": float(projection_moving),
        "projection_frozen_exactly": bool(
            projection_static <= 1e-10 and projection_moving <= 1e-10
        ),
        "static_prototype_change_l2": float(static_prototype_change),
        "moving_prototype_change_l2": float(moving_prototype_change),
        "static_prototypes_fixed_exactly": bool(static_prototype_change <= 1e-10),
        "moving_prototypes_changed": bool(moving_prototype_change > 1e-8),
        "training_differences": json.dumps(pair["pair_spec"]["training_differences"]),
        "pair_integrity_pass": bool(
            exact_start
            and initial_loss_gap <= 1e-8
            and projection_static <= 1e-10
            and projection_moving <= 1e-10
            and static_prototype_change <= 1e-10
        ),
    }


def _confirmation_environments(scenario, confirmation):
    if bool(confirmation.get("evaluate_stress_environments", True)):
        return v9.v9_evaluation_grid(scenario)
    return {"matched": {}}


def _confirmation_contract(
    profile_cfg, selection, include_reference_encoder_control, repo_root
):
    return {
        "schema": "moving_protohedge.v10.confirmation_contract.v1",
        "profile": profile_cfg,
        "selection": selection,
        "include_reference_encoder_control": bool(include_reference_encoder_control),
        "scenarios": list(V10_SCENARIOS),
        "evaluation_grids": {
            scenario: _confirmation_environments(
                scenario, profile_cfg["confirmation"]
            )
            for scenario in V10_SCENARIOS
        },
        "code_sha256": v10_code_fingerprint(repo_root),
    }


def run_v10_confirmation(
    *,
    output_root,
    selection=None,
    profile="large",
    repo_root=None,
    include_reference_encoder_control=True,
):
    repo_root = find_repo_root(repo_root)
    output_root = Path(output_root).resolve()
    confirmation_root = output_root / "confirmation"
    confirmation_root.mkdir(parents=True, exist_ok=True)
    profile_cfg = v10_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    confirmation = profile_cfg["confirmation"]
    if selection is None:
        selection_path = output_root / "development" / "locked_selection.json"
        if not selection_path.exists():
            raise FileNotFoundError("Run V10 development before confirmation")
        selection = json.loads(selection_path.read_text())
    if bool(selection.get("confirmation_data_opened", False)):
        raise ValueError("The locked selection has an invalid confirmation-data flag")
    if int(selection["continuation_epochs"]) != int(
        profile_cfg["development"]["continuation_epochs"]
    ):
        raise ValueError("The continuation length changed after development")
    contract = _confirmation_contract(
        profile_cfg, selection, include_reference_encoder_control, repo_root
    )
    _guard_json(
        contract,
        confirmation_root / "confirmation_contract.json",
        "V10 confirmation contract",
    )
    result_path = confirmation_root / "confirmation_results.csv"
    mechanism_path = confirmation_root / "mechanism_results.csv"
    branch_audit_path = confirmation_root / "branch_integrity_audit.csv"
    selected_spec = {
        "base_config_id": str(selection["base_config_id"]),
        "config_id": str(selection["selected_config_id"]),
        "anchor_weight": float(selection["anchor_weight"]),
        "prototype_lr_scale": float(selection["prototype_lr_scale"]),
        "geometry": str(selection["geometry"]),
    }
    names = _branch_names(selected_spec["geometry"])

    for scenario in V10_SCENARIOS:
        environments = _confirmation_environments(scenario, confirmation)
        for seed_value in confirmation["seeds"]:
            seed = int(seed_value)
            context_root = confirmation_root / scenario / f"seed_{seed}"
            base_context = _ensure_context_base(
                context_root=context_root,
                scenario=scenario,
                seed=seed,
                base_epochs=confirmation["base_epochs"],
                train_samples=confirmation["train_samples"],
                val_samples=confirmation["val_samples"],
                batch_size=confirmation["batch_size"],
                repo_root=repo_root,
            )
            pair = _fit_continuation_pair(
                context_root=context_root,
                base_context=base_context,
                seed=seed,
                spec=selected_spec,
                continuation_epochs=confirmation["continuation_epochs"],
                batch_size=confirmation["batch_size"],
                repo_root=repo_root,
            )
            _upsert_csv(
                [_branch_audit(base_context, pair, selected_spec, scenario, seed)],
                branch_audit_path,
                ["scenario", "seed", "config_id"],
            )

            paper_control = None
            paper_control_dir = context_root / "proto_static_paper_encoder_control"
            if (
                include_reference_encoder_control
                and seed in set(map(int, confirmation["reference_control_seeds"]))
            ):
                paper_control = _fit_or_load(
                    artifact_dir=paper_control_dir,
                    model_name="proto_static_paper_encoder_control",
                    world=base_context["world"],
                    model=_prototype_model_config(
                        base_context["prototype_path"],
                        moving=False,
                        projection_mode="paper_single",
                    ),
                    training=_base_training_config(
                        seed, confirmation["base_epochs"], confirmation["batch_size"]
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
                    "fitted": base_context["source"],
                    "artifact_dir": context_root / "vanilla_deep_hedging",
                    "is_proto": False,
                },
                {
                    "name": "proto_static_base",
                    "baseline": "vanilla_deep_hedging",
                    "role": "published_static_protohedge",
                    "fitted": base_context["base"],
                    "artifact_dir": base_context["base_dir"],
                    "is_proto": True,
                },
                {
                    "name": names["static"],
                    "baseline": "proto_static_base",
                    "role": "matched_static_continuation",
                    "fitted": pair["static"],
                    "artifact_dir": pair["static_dir"],
                    "is_proto": True,
                },
                {
                    "name": names["moving"],
                    "baseline": names["static"],
                    "role": "primary_moving_candidate",
                    "fitted": pair["moving"],
                    "artifact_dir": pair["moving_dir"],
                    "is_proto": True,
                },
            ]
            if paper_control is not None:
                neural_contexts.append(
                    {
                        "name": "proto_static_paper_encoder_control",
                        "baseline": "vanilla_deep_hedging",
                        "role": "paper_encoder_reference_control",
                        "fitted": paper_control,
                        "artifact_dir": paper_control_dir,
                        "is_proto": True,
                    }
                )

            for context in neural_contexts:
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
                            "n_prototypes": (
                                base_context["n_prototypes"] if context["is_proto"] else 0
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

                if context["is_proto"]:
                    mechanism_root = context_root / "mechanism" / context["name"]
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
                    mechanism["selected_epoch"] = fitted["metadata"]["selected_epoch"]
                    mechanism["projection_state_distance_from_start"] = fitted[
                        "metadata"
                    ].get("projection_state_distance_from_start", np.nan)
                    _upsert_csv(
                        [mechanism], mechanism_path, ["scenario", "seed", "model"]
                    )

            del paper_control, pair, base_context
            gc.collect()

    return {
        "results": pd.read_csv(result_path),
        "mechanism": pd.read_csv(mechanism_path),
        "branch_audit": pd.read_csv(branch_audit_path),
        "selection": selection,
        "moving_model": names["moving"],
        "static_continuation_model": names["static"],
    }


PAPER_REFERENCE_EFFECTS = (
    {
        "scenario": "black_scholes",
        "candidate": "vanilla_deep_hedging",
        "baseline": "unhedged",
        "paper_effect": 0.04570,
        "tolerance": 0.004,
    },
    {
        "scenario": "black_scholes",
        "candidate": "proto_static_base",
        "baseline": "unhedged",
        "paper_effect": 0.04547,
        "tolerance": 0.004,
    },
    {
        "scenario": "black_scholes",
        "candidate": "proto_static_base",
        "baseline": "analytical_black_scholes",
        "paper_effect": -0.00677,
        "tolerance": 0.004,
    },
    {
        "scenario": "black_scholes",
        "candidate": "proto_static_base",
        "baseline": "vanilla_deep_hedging",
        "paper_effect": -0.00023,
        "tolerance": 0.003,
    },
    {
        "scenario": "stochastic_volatility",
        "candidate": "vanilla_deep_hedging",
        "baseline": "unhedged",
        "paper_effect": 0.03440,
        "tolerance": 0.004,
    },
    {
        "scenario": "stochastic_volatility",
        "candidate": "proto_static_base",
        "baseline": "unhedged",
        "paper_effect": 0.03410,
        "tolerance": 0.004,
    },
    {
        "scenario": "stochastic_volatility",
        "candidate": "proto_static_base",
        "baseline": "vanilla_deep_hedging",
        "paper_effect": -0.00030,
        "tolerance": 0.003,
    },
)


def v10_paper_reference_audit(results, *, output_root=None):
    matched = results[results["environment"].eq("matched")]
    rows = []
    for reference in PAPER_REFERENCE_EFFECTS:
        candidate = matched[
            matched["scenario"].eq(reference["scenario"])
            & matched["model"].eq(reference["candidate"])
        ][["seed", "gains_cvar50"]]
        baseline = matched[
            matched["scenario"].eq(reference["scenario"])
            & matched["model"].eq(reference["baseline"])
        ][["seed", "gains_cvar50"]]
        paired = candidate.merge(
            baseline,
            on="seed",
            suffixes=("_candidate", "_baseline"),
            validate="one_to_one",
        )
        if paired.empty:
            continue
        effects = (
            paired["gains_cvar50_candidate"] - paired["gains_cvar50_baseline"]
        )
        observed = float(effects.mean())
        rows.append(
            {
                **reference,
                "observed_effect": observed,
                "absolute_reference_error": abs(observed - reference["paper_effect"]),
                "n_seeds": int(len(effects)),
                "reference_close": bool(
                    abs(observed - reference["paper_effect"])
                    <= float(reference["tolerance"])
                ),
            }
        )
    frame = pd.DataFrame(rows)
    if output_root is not None:
        _atomic_csv(frame, Path(output_root) / "paper_reference_audit.csv")
    return frame


def _benchmark_inference_input(results, moving_model):
    selected = results[
        results["model"].isin([moving_model, "proto_static_base"])
    ].copy()
    selected.loc[selected["model"].eq(moving_model), "baseline"] = "proto_static_base"
    selected.loc[selected["model"].eq("proto_static_base"), "baseline"] = ""
    return selected


def v10_decision_audit(
    *,
    primary_inference,
    benchmark_inference,
    mechanism,
    branch_audit,
    reference_audit,
    moving_model,
    output_root=None,
):
    def relevant(frame, baseline):
        return frame[
            frame["scenario"].isin(V10_SCENARIOS)
            & frame["environment"].eq("matched")
            & frame["candidate"].eq(moving_model)
            & frame["baseline"].eq(baseline)
            & frame["metric"].eq("gains_cvar50_gap")
        ].copy()

    static_name = next(
        (
            str(value)
            for value in primary_inference.loc[
                primary_inference["candidate"].eq(moving_model), "baseline"
            ].unique()
            if str(value).startswith("proto_static_continuation")
        ),
        "",
    )
    primary = relevant(primary_inference, static_name)
    benchmark = relevant(benchmark_inference, "proto_static_base")
    interpretation = mechanism[
        mechanism["model"].eq(moving_model)
        & mechanism["scenario"].isin(V10_SCENARIOS)
    ]
    interpretation_by_world = interpretation.groupby("scenario")[
        "interpretability_preserved"
    ].min()

    primary_both = bool(
        primary["scenario"].nunique() == len(V10_SCENARIOS)
        and (primary["ci_low"] > 0.0).all()
        and (primary["seed_win_rate"] >= 0.75).all()
    )
    benchmark_both = bool(
        benchmark["scenario"].nunique() == len(V10_SCENARIOS)
        and (benchmark["ci_low"] > 0.0).all()
        and (benchmark["seed_win_rate"] >= 0.75).all()
    )
    interpretability_both = bool(
        len(interpretation_by_world) == len(V10_SCENARIOS)
        and interpretation_by_world.astype(bool).all()
    )
    integrity = bool(
        not branch_audit.empty
        and branch_audit["pair_integrity_pass"].astype(bool).all()
    )
    movement_observed = bool(
        not branch_audit.empty
        and branch_audit.groupby("scenario")["moving_prototypes_changed"].max().all()
    )
    reference_ready = bool(
        not reference_audit.empty and reference_audit["reference_close"].all()
    )
    decision = {
        "schema": "moving_protohedge.v10.decision.v1",
        "moving_model": moving_model,
        "causal_effect_positive_in_both_worlds": primary_both,
        "beats_original_static_in_both_worlds": benchmark_both,
        "interpretability_preserved_in_both_worlds": interpretability_both,
        "cloned_checkpoint_pair_integrity": integrity,
        "nonzero_prototype_movement_observed": movement_observed,
        "paper_reference_baseline_ready": reference_ready,
        "moving_prototype_claim_supported": bool(
            primary_both
            and benchmark_both
            and interpretability_both
            and integrity
            and movement_observed
        ),
        "publication_package_ready": bool(
            primary_both
            and benchmark_both
            and interpretability_both
            and integrity
            and movement_observed
            and reference_ready
        ),
        "claim_language_if_supported": (
            "Projection-stabilized prototype movement improves lower-tail CVaR50 "
            "over both an equally continued static control and the original static "
            "ProtoHedge checkpoint in Black--Scholes and stochastic-volatility "
            "simulations while preserving case-based interpretability."
        ),
    }
    scenario_rows = []
    for comparison, frame in (("matched_continuation", primary), ("original_static", benchmark)):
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


def summarize_v10(
    confirmation,
    *,
    output_root,
    bootstrap_repeats=1000,
    random_state=20260828,
):
    if isinstance(confirmation, dict):
        results = confirmation["results"]
        mechanism = confirmation["mechanism"]
        branch_audit = confirmation["branch_audit"]
        moving_model = confirmation["moving_model"]
    else:
        confirmation_root = Path(output_root) / "confirmation"
        results = pd.read_csv(confirmation_root / "confirmation_results.csv")
        mechanism = pd.read_csv(confirmation_root / "mechanism_results.csv")
        branch_audit = pd.read_csv(confirmation_root / "branch_integrity_audit.csv")
        moving_models = results.loc[
            results["role"].eq("primary_moving_candidate"), "model"
        ].unique()
        if len(moving_models) != 1:
            raise RuntimeError("Could not identify one locked V10 moving model")
        moving_model = str(moving_models[0])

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
    benchmark_input = _benchmark_inference_input(results, moving_model)
    benchmark = v9.run_v9_paired_inference(
        benchmark_input,
        output_root=analysis_root / "original_static_inference",
        repeats=int(bootstrap_repeats),
        random_state=int(random_state) + 1,
        environments=("matched",),
    )
    interpretability = v9.v9_interpretability_summary(
        mechanism, output_root=analysis_root
    )
    stability = v9.run_v9_seed_stability(mechanism, output_root=analysis_root)
    reference = v10_paper_reference_audit(results, output_root=analysis_root)
    decision = v10_decision_audit(
        primary_inference=primary["summary"],
        benchmark_inference=benchmark["summary"],
        mechanism=mechanism,
        branch_audit=branch_audit,
        reference_audit=reference,
        moving_model=moving_model,
        output_root=analysis_root,
    )
    return {
        "effects": effects,
        "primary_inference": primary,
        "original_static_inference": benchmark,
        "interpretability": interpretability,
        "stability": stability,
        "reference_audit": reference,
        "decision": decision,
    }


def load_v10_confirmation(output_root):
    root = Path(output_root) / "confirmation"
    selection = json.loads(
        (Path(output_root) / "development" / "locked_selection.json").read_text()
    )
    names = _branch_names(selection["geometry"])
    return {
        "results": pd.read_csv(root / "confirmation_results.csv"),
        "mechanism": pd.read_csv(root / "mechanism_results.csv"),
        "branch_audit": pd.read_csv(root / "branch_integrity_audit.csv"),
        "selection": selection,
        "moving_model": names["moving"],
        "static_continuation_model": names["static"],
    }


def run_v10_study(
    *,
    output_root,
    profile="large",
    repo_root=None,
    include_reference_encoder_control=True,
):
    """Run the immutable V10 workflow; every expensive step is resumable."""
    repo_root = find_repo_root(repo_root)
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    freeze_v10_protocol(
        output_root,
        profile,
        include_reference_encoder_control=include_reference_encoder_control,
    )
    development = run_v10_development(
        output_root=output_root, profile=profile, repo_root=repo_root
    )
    confirmation = run_v10_confirmation(
        output_root=output_root,
        selection=development["selection"],
        profile=profile,
        repo_root=repo_root,
        include_reference_encoder_control=include_reference_encoder_control,
    )
    analysis = summarize_v10(
        confirmation,
        output_root=output_root,
        bootstrap_repeats=v10_profile(profile)["bootstrap_repeats"],
    )
    return {
        "development": development,
        "confirmation": confirmation,
        "analysis": analysis,
    }
