"""Mechanism-guided V12 study for moving ProtoHedge prototypes.

V12 has two deliberately separated roles.  The active branch develops a
moving-prototype policy that can outperform a schedule- and objective-matched
static continuation.  The passive branch exports context-level outcomes and
diagnostics for a future uncertainty-controlled fallback, but does not fit or
evaluate a conformal selector before that framing is approved.

Historical V10/V11 outcomes are hypotheses only.  V12 uses disjoint screen,
promotion, and confirmation seeds, common random numbers within every pair,
and a hierarchical claim rule fixed before confirmation is opened.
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

from deephedging import moving_prototypes_v9_utils as v9
from deephedging import moving_prototypes_v10_utils as v10
from deephedging import moving_prototypes_v11_utils as v11
from deephedging.base_torch import torchCast
from deephedging.conformal_protohedge_utils import find_repo_root
from deephedging.real_data_analysis_torch import sha256_file
from deephedging.run_train_torch import build_experiment_components, run_experiment


V12_SCHEMA = "moving_protohedge.mechanism_guided.v12"
V12_ARTIFACT_SCHEMA = "moving_protohedge.v12.model.v1"
V12_SCENARIOS = ("black_scholes", "stochastic_volatility")
V12_FEATURES = list(v9.V9_FEATURES)
V12_BASE_OBJECTIVE = {"risk_measure": "cvar", "risk_aversion": 1.0}
V12_FAMILIES = (
    "v11_reference",
    "decoupled",
    "hybrid_tail",
    "sparse_tail",
    "local_tail",
)

# Artifacts with this fingerprint completed before the trainer reached the
# empty-gradient clipping failure. The fix cannot change those completed
# numerical paths, so they are compatible after comparing every other request
# field and verifying the saved state hash.
V12_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256 = frozenset(
    {"011a4d496317c347cb2ff2bfe7888095d99cb1ac6fb2e05ce5b8199652204a8f"}
)


V12_PROFILES = {
    "smoke": {
        "development": {
            "screen_seeds": [9101],
            "promotion_seeds": [9201, 9203],
            "base_epochs": 4,
            "continuation_epochs": 4,
            "train_samples": 192,
            "val_samples": 96,
            "base_batch_size": 32,
            "continuation_batch_size": 64,
            "screen_prototype_counts": {
                "black_scholes": 12,
                "stochastic_volatility": 12,
            },
            "promotion_prototype_counts": {
                "black_scholes": 12,
                "stochastic_volatility": 16,
            },
            "grid_limit": 5,
            "promote": 3,
            "minimum_cvar50_effect": -1.0,
            "minimum_cvar05_effect": -1.0,
            "cvar50_noninferiority_tolerance": 1.0,
            "minimum_win_rate": 0.0,
            "minimum_movement_rate": 0.0,
        },
        "confirmation": {
            "seeds": [9301, 9303],
            "base_epochs": 5,
            "continuation_epochs": 4,
            "train_samples": 224,
            "val_samples": 112,
            "test_samples": 512,
            "audit_samples": 128,
            "base_batch_size": 32,
            "continuation_batch_size": 64,
            "evaluation_batch_size": 128,
            "audit_batch_size": 64,
            "prototype_counts": {
                "black_scholes": 12,
                "stochastic_volatility": 16,
            },
            "minimum_seed_win_rate": 0.0,
            "evaluate_stress_environments": False,
        },
        "bootstrap_repeats": 30,
    },
    "large": {
        "development": {
            "screen_seeds": [81001, 81003, 81007],
            "promotion_seeds": [82001, 82003, 82007, 82011, 82017, 82023],
            "base_epochs": 800,
            "continuation_epochs": 350,
            "train_samples": 12000,
            "val_samples": 3000,
            "base_batch_size": 32,
            "continuation_batch_size": 256,
            "screen_prototype_counts": {
                "black_scholes": 100,
                "stochastic_volatility": 100,
            },
            "promotion_prototype_counts": {
                "black_scholes": 100,
                "stochastic_volatility": 500,
            },
            "grid_limit": None,
            "promote": 6,
            "minimum_cvar50_effect": 5e-5,
            "minimum_cvar05_effect": 2e-4,
            "cvar50_noninferiority_tolerance": 1e-4,
            "minimum_win_rate": 2.0 / 3.0,
            "minimum_movement_rate": 2.0 / 3.0,
        },
        "confirmation": {
            "seeds": [
                83003,
                83009,
                83011,
                83017,
                83021,
                83023,
                83029,
                83033,
                83039,
                83047,
                83059,
                83063,
                83071,
                83077,
                83089,
                83093,
            ],
            "base_epochs": 800,
            "continuation_epochs": 350,
            "train_samples": 12000,
            "val_samples": 3000,
            "test_samples": 100000,
            "audit_samples": 5000,
            "base_batch_size": 32,
            "continuation_batch_size": 256,
            "evaluation_batch_size": 2048,
            "audit_batch_size": 256,
            "prototype_counts": {
                "black_scholes": 100,
                "stochastic_volatility": 500,
            },
            "minimum_seed_win_rate": 0.75,
            "evaluate_stress_environments": True,
        },
        "bootstrap_repeats": 1000,
    },
    "publication": {
        "development": {
            "screen_seeds": [81101, 81103, 81107, 81113],
            "promotion_seeds": [82101, 82109, 82117, 82119, 82121, 82123, 82129, 82139],
            "base_epochs": 900,
            "continuation_epochs": 400,
            "train_samples": 15000,
            "val_samples": 5000,
            "base_batch_size": 32,
            "continuation_batch_size": 256,
            "screen_prototype_counts": {
                "black_scholes": 100,
                "stochastic_volatility": 100,
            },
            "promotion_prototype_counts": {
                "black_scholes": 100,
                "stochastic_volatility": 500,
            },
            "grid_limit": None,
            "promote": 6,
            "minimum_cvar50_effect": 5e-5,
            "minimum_cvar05_effect": 2e-4,
            "cvar50_noninferiority_tolerance": 1e-4,
            "minimum_win_rate": 0.75,
            "minimum_movement_rate": 0.75,
        },
        "confirmation": {
            "seeds": [
                83101,
                83107,
                83113,
                83117,
                83119,
                83123,
                83129,
                83137,
                83177,
                83183,
                83189,
                83197,
                83207,
                83219,
                83221,
                83227,
                83231,
                83233,
                83243,
                83257,
            ],
            "base_epochs": 900,
            "continuation_epochs": 400,
            "train_samples": 15000,
            "val_samples": 5000,
            "test_samples": 200000,
            "audit_samples": 7500,
            "base_batch_size": 32,
            "continuation_batch_size": 256,
            "evaluation_batch_size": 2048,
            "audit_batch_size": 256,
            "prototype_counts": {
                "black_scholes": 100,
                "stochastic_volatility": 500,
            },
            "minimum_seed_win_rate": 0.75,
            "evaluate_stress_environments": True,
        },
        "bootstrap_repeats": 2000,
    },
}


def _jsonable(value):
    return v11._jsonable(value)


def _json_hash(value):
    return v11._json_hash(value)


def _write_json_atomic(value, path):
    return v11._write_json_atomic(value, path)


def _atomic_csv(frame, path):
    return v11._atomic_csv(frame, path)


def _upsert_csv(rows, path, keys):
    return v11._upsert_csv(rows, path, keys)


def _guard_json(value, path, label):
    path = Path(path)
    payload = _jsonable(value)
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != payload:
            previous_without_code = copy.deepcopy(previous)
            payload_without_code = copy.deepcopy(payload)
            previous_code = (
                previous_without_code.pop("code_sha256", None)
                if isinstance(previous_without_code, dict)
                else None
            )
            payload_code = (
                payload_without_code.pop("code_sha256", None)
                if isinstance(payload_without_code, dict)
                else None
            )
            compatible_code_migration = bool(
                previous_code in V12_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256
                and payload_code == v12_code_fingerprint()
                and previous_without_code == payload_without_code
            )
            if not compatible_code_migration:
                raise ValueError(f"{label} changed; use a new V12 output root")
            _write_json_atomic(payload, path)
    else:
        _write_json_atomic(payload, path)
    return path


def v12_profile(name="large"):
    name = str(name).lower()
    if name not in V12_PROFILES:
        raise KeyError(f"Unknown V12 profile '{name}'; choose {sorted(V12_PROFILES)}")
    profile = copy.deepcopy(V12_PROFILES[name])
    profile["name"] = name
    _validate_profile(profile)
    return profile


def _validate_profile(profile):
    development = profile["development"]
    confirmation = profile["confirmation"]
    screen = set(map(int, development["screen_seeds"]))
    promotion = set(map(int, development["promotion_seeds"]))
    confirm = set(map(int, confirmation["seeds"]))
    if screen & promotion or screen & confirm or promotion & confirm:
        raise ValueError("V12 screen, promotion, and confirmation seeds must be disjoint")
    for key in ("minimum_win_rate", "minimum_movement_rate"):
        if not 0.0 <= float(development[key]) <= 1.0:
            raise ValueError(f"{key} must lie in [0, 1]")
    if not 0.0 <= float(confirmation["minimum_seed_win_rate"]) <= 1.0:
        raise ValueError("minimum_seed_win_rate must lie in [0, 1]")
    return True


def v12_code_fingerprint(repo_root=None):
    repo_root = find_repo_root(repo_root)
    files = (
        "agents_torch.py",
        "base_torch.py",
        "gym_torch.py",
        "moving_prototypes_v9_utils.py",
        "moving_prototypes_v10_utils.py",
        "moving_prototypes_v11_utils.py",
        "moving_prototypes_v12_utils.py",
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
            raise FileNotFoundError(f"V12 fingerprint source is missing: {path}")
        digest.update(name.encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _spec(
    config_id,
    family,
    *,
    schedule="joint",
    tail_weight=0.0,
    anchor_weight=0.01,
    prototype_lr_scale=0.01,
    trust_radius=0.0025,
    local_radius_scale=0.0,
    active_prototypes=0,
    usage_normalize=False,
    separate_optimizer=False,
    accumulation_steps=1,
    consensus_threshold=None,
    remove_outward_momentum=False,
):
    return {
        "config_id": str(config_id),
        "family": str(family),
        "schedule": str(schedule),
        "tail_mixture_weight": float(tail_weight),
        "tail_alpha": 0.05,
        "anchor_weight": float(anchor_weight),
        "prototype_lr_scale": float(prototype_lr_scale),
        "trust_radius": float(trust_radius),
        "local_radius_scale": float(local_radius_scale),
        "local_radius_min": 0.001,
        "local_radius_max": 0.02,
        "active_prototypes": int(active_prototypes),
        "usage_normalize": bool(usage_normalize),
        "separate_optimizer": bool(separate_optimizer),
        "accumulation_steps": int(accumulation_steps),
        "consensus_threshold": (
            None if consensus_threshold is None else float(consensus_threshold)
        ),
        "remove_outward_momentum": bool(remove_outward_momentum),
        "prototype_clipvalue": 0.25,
        "prototype_clipnorm": 0.50,
    }


def v12_development_grid(limit=None):
    rows = [
        _spec("v11_joint_r0025_a001", "v11_reference"),
        _spec(
            "v11_alternating_r0025_a000",
            "v11_reference",
            schedule="alternating_1x1",
            anchor_weight=0.0,
        ),
        _spec(
            "decoupled_joint_r0025",
            "decoupled",
            separate_optimizer=True,
            remove_outward_momentum=True,
        ),
        _spec(
            "hybrid10_decoupled",
            "hybrid_tail",
            tail_weight=0.10,
            separate_optimizer=True,
            accumulation_steps=8,
            remove_outward_momentum=True,
        ),
        _spec(
            "hybrid25_decoupled",
            "hybrid_tail",
            tail_weight=0.25,
            separate_optimizer=True,
            accumulation_steps=8,
            remove_outward_momentum=True,
        ),
        _spec(
            "hybrid10_sparse16",
            "sparse_tail",
            tail_weight=0.10,
            active_prototypes=16,
            usage_normalize=True,
            separate_optimizer=True,
            accumulation_steps=8,
            remove_outward_momentum=True,
        ),
        _spec(
            "hybrid10_sparse32",
            "sparse_tail",
            tail_weight=0.10,
            active_prototypes=32,
            usage_normalize=True,
            separate_optimizer=True,
            accumulation_steps=8,
            remove_outward_momentum=True,
        ),
        _spec(
            "hybrid10_sparse32_consensus",
            "sparse_tail",
            tail_weight=0.10,
            active_prototypes=32,
            usage_normalize=True,
            separate_optimizer=True,
            accumulation_steps=8,
            consensus_threshold=0.05,
            remove_outward_momentum=True,
        ),
        _spec(
            "hybrid25_sparse32_consensus",
            "sparse_tail",
            tail_weight=0.25,
            active_prototypes=32,
            usage_normalize=True,
            separate_optimizer=True,
            accumulation_steps=8,
            consensus_threshold=0.05,
            remove_outward_momentum=True,
        ),
        _spec(
            "hybrid10_local32_consensus",
            "local_tail",
            tail_weight=0.10,
            local_radius_scale=0.25,
            active_prototypes=32,
            usage_normalize=True,
            separate_optimizer=True,
            accumulation_steps=8,
            consensus_threshold=0.05,
            remove_outward_momentum=True,
        ),
        _spec(
            "hybrid10_sparse32_alt1x5",
            "sparse_tail",
            schedule="alternating_1x5",
            tail_weight=0.10,
            active_prototypes=32,
            usage_normalize=True,
            separate_optimizer=True,
            accumulation_steps=8,
            consensus_threshold=0.05,
            remove_outward_momentum=True,
        ),
    ]
    return rows if limit is None else rows[: int(limit)]


def v12_protocol(profile="large"):
    cfg = v12_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    development = cfg["development"]
    return {
        "schema": V12_SCHEMA,
        "profile": cfg,
        "research_question": (
            "Can mechanism-guided prototype movement improve lower-tail hedging "
            "performance over an objective- and schedule-matched static ProtoHedge "
            "in both original simulation worlds while preserving the exact "
            "prototype-action decomposition?"
        ),
        "historical_results_role": "hypothesis generation only",
        "hierarchical_claim_rule": [
            (
                "First test paired CVaR50 superiority over both matched continuation "
                "and original static ProtoHedge in both worlds. Confirmation "
                "opens only after frozen practical-effect, median, win-rate, "
                "movement, and integrity gates pass."
            ),
            (
                "If no CVaR50 candidate passes, test paired CVaR5 superiority over "
                "both static controls in both worlds subject to paired CVaR50 "
                "noninferiority against both controls."
            ),
        ],
        "candidate_grid": v12_development_grid(development.get("grid_limit")),
        "controls": {
            "common_random_paths_within_pair": True,
            "common_minibatch_permutation_within_pair": True,
            "projection_frozen_during_every_continuation": True,
            "matched_training_objective": True,
            "matched_action_update_schedule": True,
            "screen_promotion_confirmation_seeds_disjoint": True,
        },
        "active_performance_branch": True,
        "uncertainty_branch": {
            "fit_selector": False,
            "export_context_level_outcomes": True,
            "reason": "await methodological-framing discussion with Professor Banerjee",
        },
        "confirmation_remains_closed_without_a_viable_candidate": True,
    }


def freeze_v12_protocol(output_root, profile="large"):
    output_root = Path(output_root)
    payload = v12_protocol(profile)
    payload["protocol_sha256"] = _json_hash(payload)
    path = output_root / "frozen_v12_protocol.json"
    _guard_json(payload, path, "V12 protocol")
    return payload, path


def v12_workload(profile="large"):
    cfg = v12_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    grid = v12_development_grid(cfg["development"].get("grid_limit"))
    control_count = len({_control_key(spec) for spec in grid})
    promoted = min(int(cfg["development"]["promote"]), len(grid))
    rows = [
        {
            "stage": "screen",
            "scenario_seed_contexts": 2 * len(cfg["development"]["screen_seeds"]),
            "fits_per_context": 2 + control_count + len(grid),
        },
        {
            "stage": "promotion",
            "scenario_seed_contexts": 2 * len(cfg["development"]["promotion_seeds"]),
            "fits_per_context": 2 + promoted + promoted,
        },
        {
            "stage": "conditional_confirmation",
            "scenario_seed_contexts": 2 * len(cfg["confirmation"]["seeds"]),
            "fits_per_context": 4,
        },
    ]
    frame = pd.DataFrame(rows)
    frame["maximum_neural_fits"] = (
        frame["scenario_seed_contexts"] * frame["fits_per_context"]
    )
    return frame


def v12_progress(output_root, profile="large"):
    """Report resumable fit completion without loading any model states."""
    root = Path(output_root)
    workload = v12_workload(profile).copy()
    stage_directories = {
        "screen": root / "development" / "screen",
        "promotion": root / "development" / "promotion",
        "conditional_confirmation": root / "confirmation",
    }
    completed = []
    for stage in workload["stage"]:
        directory = stage_directories[str(stage)]
        count = 0
        if directory.exists():
            count = sum(
                1
                for metadata in directory.rglob("metadata.json")
                if (metadata.parent / "gym_state.pt").exists()
            )
        completed.append(int(count))
    workload["completed_neural_fits"] = completed
    workload["maximum_remaining_fits"] = np.maximum(
        workload["maximum_neural_fits"] - workload["completed_neural_fits"],
        0,
    )
    workload["completion_fraction_of_maximum"] = np.minimum(
        workload["completed_neural_fits"]
        / np.maximum(workload["maximum_neural_fits"], 1),
        1.0,
    )
    return workload


def _objective_for_spec(spec):
    return {
        **V12_BASE_OBJECTIVE,
        "tail_mixture_weight": float(spec["tail_mixture_weight"]),
        "tail_alpha": float(spec["tail_alpha"]),
    }


def _control_key(spec):
    tail_token = f"{float(spec['tail_mixture_weight']):.2f}".replace(".", "p")
    return f"{spec['schedule']}__tail{tail_token}"


def _static_name(spec):
    return f"proto_static_v12_{_control_key(spec)}"


def _candidate_name(spec, locked=False):
    return "moving_v12_locked" if locked else f"moving_v12__{spec['config_id']}"


def _artifact_request(
    world,
    model,
    training,
    objective,
    prototype_path,
    initial_state_path,
    purpose,
    repo_root,
):
    return {
        "world": copy.deepcopy(world),
        "model": copy.deepcopy(model),
        "training": copy.deepcopy(training),
        "objective": copy.deepcopy(objective),
        "prototype_path": str(Path(prototype_path).resolve()),
        "prototype_sha256": sha256_file(prototype_path),
        "initial_state_path": str(Path(initial_state_path).resolve()),
        "initial_state_sha256": sha256_file(initial_state_path),
        "purpose": str(purpose),
        "v12_code_sha256": v12_code_fingerprint(repo_root),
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
            artifact_code == v12_code_fingerprint(repo_root)
            or artifact_code in V12_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256
        )
        request_compatible = bool(
            metadata.get("request_sha256") == _json_hash(request)
        )
        if not request_compatible and artifact_code in V12_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256:
            stored_request = metadata.get("request")
            if isinstance(stored_request, dict):
                stored_request = copy.deepcopy(stored_request)
                expected_request = copy.deepcopy(request)
                stored_code = stored_request.pop("v12_code_sha256", None)
                expected_request.pop("v12_code_sha256", None)
                request_compatible = bool(
                    stored_code == artifact_code
                    and metadata.get("request_sha256")
                    == _json_hash(metadata.get("request"))
                    and _json_hash(stored_request) == _json_hash(expected_request)
                )
        return bool(
            metadata.get("schema") == V12_ARTIFACT_SCHEMA
            and request_compatible
            and metadata.get("state_sha256") == sha256_file(state_path)
            and code_compatible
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
    trace = v9._history_trace(history)
    _atomic_csv(trace, path / "training_trace.csv")
    selected_epoch = int(history.get("best_epoch", -1))
    agreement = np.nan
    outward_removed = 0
    if selected_epoch >= 0 and not trace.empty:
        selected_row = trace[trace["epoch"].eq(selected_epoch)]
        if not selected_row.empty:
            agreement = float(
                selected_row.iloc[0].get(
                    "optimization_prototype_gradient_agreement_rate", np.nan
                )
            )
        outward_removed = int(
            trace.get(
                "optimization_prototype_outward_momentum_removed",
                pd.Series(dtype=float),
            ).fillna(0.0).sum()
        )
    metadata = {
        "schema": V12_ARTIFACT_SCHEMA,
        "model_name": str(model_name),
        "request": request,
        "request_sha256": _json_hash(request),
        "config": result["config"],
        "state_sha256": sha256_file(state_path),
        "code_sha256": v12_code_fingerprint(repo_root),
        "selected_epoch": selected_epoch,
        "selected_score": float(history.get("best_score", np.nan)),
        "completed_epochs": int(history.get("completed_epochs", 0)),
        "initial_train_loss": float(history.get("init_loss", np.nan)),
        "selected_prototype_drift_l2_mean": float(
            history.get("selected_prototype_drift_l2_mean", np.nan)
        ),
        "selected_projection_parameter_change_l2": float(
            history.get("selected_projection_parameter_change_l2", np.nan)
        ),
        "selected_gradient_agreement_rate": agreement,
        "outward_momentum_removals": outward_removed,
        "projection_state_distance_from_start": v10._state_distance(
            initial_state, selected_state, "pre_mlp"
        ),
        "prototype_state_distance_from_start": v10._state_distance(
            initial_state, selected_state, "agent.prototypes"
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
    objective,
    prototype_path,
    initial_state_path,
    purpose,
    repo_root,
):
    repo_root = find_repo_root(repo_root)
    artifact_dir = Path(artifact_dir)
    request = _artifact_request(
        world,
        model,
        training,
        objective,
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

    initial_state = v9._torch_load_state(initial_state_path)
    print(f"Training V12 {model_name} -> {artifact_dir}")
    result = run_experiment(
        override_world=world,
        override_model=model,
        override_training=training,
        override_objective=objective,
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
        "feature_names": sorted(V12_FEATURES),
        "n_inst": result["world"].nInst,
        "training_result": result["training_result"],
        "val_result": result["val_result"],
        "history": result["history"],
        "metadata": metadata,
        "trained_now": True,
    }


def _ensure_context_base(
    *,
    context_root,
    scenario,
    seed,
    n_prototypes,
    base_epochs,
    train_samples,
    val_samples,
    base_batch_size,
    repo_root,
):
    context_root = Path(context_root)
    world = v9._training_world(scenario, seed, train_samples, val_samples)
    training = v10._base_training_config(seed, base_epochs, base_batch_size)
    source, prototype_path, payload = v10._ensure_vanilla_source(
        root=context_root,
        scenario=scenario,
        seed=seed,
        world=world,
        training=training,
        n_prototypes=int(n_prototypes),
        repo_root=repo_root,
    )
    base_dir = context_root / "proto_static_base"
    base = v10._fit_or_load(
        artifact_dir=base_dir,
        model_name="proto_static_base",
        world=world,
        model=v10._prototype_model_config(prototype_path, moving=False),
        training=training,
        prototype_path=prototype_path,
        initial_state_path=None,
        purpose="V12 static ProtoHedge base checkpoint",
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
        "n_prototypes": int(n_prototypes),
    }


def _training_only_routing_statistics(
    base_context,
    *,
    cache_root,
    tail_alpha=0.05,
    batch_size=512,
):
    cache_root = Path(cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    data_path = cache_root / "routing_statistics.npz"
    contract_path = cache_root / "routing_statistics_contract.json"
    contract = {
        "schema": "moving_protohedge.v12.routing_statistics.v1",
        "base_state_sha256": sha256_file(base_context["base_state_path"]),
        "prototype_sha256": sha256_file(base_context["prototype_path"]),
        "partition": "training_only",
        "tail_alpha": float(tail_alpha),
        "batch_size": int(batch_size),
    }
    if data_path.exists() and contract_path.exists():
        if json.loads(contract_path.read_text()) == _jsonable(contract):
            with np.load(data_path) as payload:
                return {key: np.asarray(payload[key]) for key in payload.files}

    result = v9.evaluate_gym_in_batches(
        base_context["base"]["gym"],
        base_context["base"]["train_data"],
        batch_size=int(batch_size),
        return_paths=True,
    )
    if "prototype_weights" not in result:
        raise RuntimeError("ProtoHedge routing statistics require prototype weights")
    gains = result["gains"].detach().cpu().numpy().reshape(-1)
    path_usage = (
        result["prototype_weights"].detach().cpu().numpy().mean(axis=1)
    )
    n_tail = max(1, int(math.ceil(float(tail_alpha) * len(gains))))
    tail_indices = np.argpartition(gains, n_tail - 1)[:n_tail]
    global_usage = path_usage.mean(axis=0)
    tail_usage = path_usage[tail_indices].mean(axis=0)
    log_enrichment = np.log(
        (tail_usage + 1e-12) / (global_usage + 1e-12)
    )
    tail_score = tail_usage * (1.0 + np.maximum(log_enrichment, 0.0))
    arrays = {
        "global_usage": global_usage.astype(np.float32),
        "tail_usage": tail_usage.astype(np.float32),
        "tail_score": tail_score.astype(np.float32),
        "tail_gain_threshold": np.asarray(
            [float(np.max(gains[tail_indices]))], dtype=np.float32
        ),
    }
    temporary = data_path.with_suffix(".npz.tmp")
    with open(temporary, "wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(data_path)
    _write_json_atomic(contract, contract_path)
    del result, path_usage
    gc.collect()
    return arrays


def _movement_controls(base_context, spec, *, cache_root):
    prototypes = np.asarray(
        base_context["prototype_payload"]["prototypes"], dtype=np.float32
    )
    n_prototypes = int(prototypes.shape[0])
    active_requested = int(spec["active_prototypes"])
    if active_requested > 0 or bool(spec["usage_normalize"]):
        routing = _training_only_routing_statistics(
            base_context,
            cache_root=cache_root,
            tail_alpha=float(spec["tail_alpha"]),
        )
    else:
        routing = {
            "global_usage": np.full(n_prototypes, 1.0 / n_prototypes),
            "tail_usage": np.full(n_prototypes, 1.0 / n_prototypes),
            "tail_score": np.full(n_prototypes, 1.0 / n_prototypes),
        }

    movement_mask = np.ones(n_prototypes, dtype=np.float32)
    if active_requested > 0 and active_requested < n_prototypes:
        movement_mask.fill(0.0)
        active_indices = np.argsort(routing["tail_score"])[-active_requested:]
        movement_mask[active_indices] = 1.0
    else:
        active_indices = np.arange(n_prototypes)

    gradient_scales = np.ones(n_prototypes, dtype=np.float32)
    if bool(spec["usage_normalize"]) and active_indices.size:
        active_usage = np.asarray(routing["tail_usage"])[active_indices]
        positive = active_usage[active_usage > 1e-12]
        reference = float(np.median(positive)) if positive.size else 1.0
        denominator = np.maximum(active_usage, 0.25 * reference)
        scales = np.sqrt(reference / np.maximum(denominator, 1e-12))
        gradient_scales[active_indices] = np.clip(scales, 0.5, 2.0)

    trust_radii = None
    if float(spec["local_radius_scale"]) > 0.0:
        distances = np.linalg.norm(
            prototypes[:, None, :] - prototypes[None, :, :], axis=-1
        )
        np.fill_diagonal(distances, np.inf)
        nearest = distances.min(axis=1)
        trust_radii = np.clip(
            float(spec["local_radius_scale"]) * nearest,
            float(spec["local_radius_min"]),
            float(spec["local_radius_max"]),
        ).astype(np.float32)

    return {
        "movement_mask": movement_mask,
        "gradient_scales": gradient_scales,
        "trust_radii": trust_radii,
        "active_indices": np.asarray(active_indices, dtype=np.int64),
        "global_usage": np.asarray(routing["global_usage"], dtype=np.float32),
        "tail_usage": np.asarray(routing["tail_usage"], dtype=np.float32),
        "tail_score": np.asarray(routing["tail_score"], dtype=np.float32),
    }


def _static_model_config(prototype_path):
    return v10._prototype_model_config(prototype_path, moving=False)


def _candidate_model_config(prototype_path, spec, controls):
    model = v10._prototype_model_config(prototype_path, moving=True)
    model.update(
        {
            "prototype_movement_mask": controls["movement_mask"].tolist(),
            "prototype_gradient_scales": controls["gradient_scales"].tolist(),
        }
    )
    if controls["trust_radii"] is None:
        model["prototype_trust_radius"] = float(spec["trust_radius"])
        model["prototype_trust_radii"] = None
    else:
        model["prototype_trust_radius"] = None
        model["prototype_trust_radii"] = controls["trust_radii"].tolist()
    return model


def v12_continuation_training_config(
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
            "similarity_usage_balance_weight": 0.0,
            "permutation_seed": 12_100_000 + int(seed),
            "separate_prototype_optimizer": bool(
                moving and spec["separate_optimizer"]
            ),
            "prototype_clipvalue": (
                float(spec["prototype_clipvalue"]) if moving else None
            ),
            "prototype_clipnorm": (
                float(spec["prototype_clipnorm"]) if moving else None
            ),
            "prototype_gradient_accumulation_steps": (
                int(spec["accumulation_steps"]) if moving else 1
            ),
            "prototype_gradient_consensus_threshold": (
                spec["consensus_threshold"] if moving else None
            ),
            "prototype_remove_outward_momentum": bool(
                moving and spec["remove_outward_momentum"]
            ),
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
    elif spec["schedule"] == "alternating_1x5":
        training.update(
            {
                "alternating_prototype_epochs": 1,
                "alternating_base_epochs": 5,
                "alternating_start_epoch": 0,
                "alternating_static_control": not bool(moving),
            }
        )
    elif spec["schedule"] != "joint":
        raise KeyError(f"Unknown V12 schedule '{spec['schedule']}'")
    return training


def v12_continuation_pair_spec(seed, epochs, batch_size, spec):
    static = v12_continuation_training_config(
        seed, epochs, batch_size, spec, moving=False
    )
    moving = v12_continuation_training_config(
        seed, epochs, batch_size, spec, moving=True
    )
    return {
        "static_training": static,
        "moving_training": moving,
        "training_differences": sorted(
            key
            for key in set(static) | set(moving)
            if static.get(key) != moving.get(key)
        ),
        "common_permutation_seed": int(static["permutation_seed"]),
        "schedule": str(spec["schedule"]),
        "objective": _objective_for_spec(spec),
    }


def _fit_static_continuation(
    *, context_root, base_context, seed, spec, epochs, batch_size, repo_root
):
    pair_spec = v12_continuation_pair_spec(seed, epochs, batch_size, spec)
    name = _static_name(spec)
    artifact_dir = Path(context_root) / "controls" / _control_key(spec)
    fitted = _fit_or_load(
        artifact_dir=artifact_dir,
        model_name=name,
        world=base_context["world"],
        model=_static_model_config(base_context["prototype_path"]),
        training=pair_spec["static_training"],
        objective=pair_spec["objective"],
        prototype_path=base_context["prototype_path"],
        initial_state_path=base_context["base_state_path"],
        purpose=(
            "V12 objective- and schedule-matched static continuation; "
            f"control={_control_key(spec)}"
        ),
        repo_root=repo_root,
    )
    return fitted, artifact_dir


def _fit_candidate_pair(
    *,
    context_root,
    base_context,
    seed,
    spec,
    epochs,
    batch_size,
    repo_root,
    locked=False,
):
    controls = _movement_controls(
        base_context,
        spec,
        cache_root=Path(context_root) / "training_only_routing",
    )
    pair_spec = v12_continuation_pair_spec(seed, epochs, batch_size, spec)
    static, static_dir = _fit_static_continuation(
        context_root=context_root,
        base_context=base_context,
        seed=seed,
        spec=spec,
        epochs=epochs,
        batch_size=batch_size,
        repo_root=repo_root,
    )
    name = _candidate_name(spec, locked=locked)
    moving_dir = Path(context_root) / "candidates" / spec["config_id"]
    moving = _fit_or_load(
        artifact_dir=moving_dir,
        model_name=name,
        world=base_context["world"],
        model=_candidate_model_config(
            base_context["prototype_path"], spec, controls
        ),
        training=pair_spec["moving_training"],
        objective=pair_spec["objective"],
        prototype_path=base_context["prototype_path"],
        initial_state_path=base_context["base_state_path"],
        purpose=(
            "V12 mechanism-guided moving continuation; "
            f"config={spec['config_id']}"
        ),
        repo_root=repo_root,
    )
    control_table = pd.DataFrame(
        {
            "prototype": np.arange(base_context["n_prototypes"]),
            "active": controls["movement_mask"].astype(int),
            "gradient_scale": controls["gradient_scales"],
            "global_usage": controls["global_usage"],
            "tail_usage": controls["tail_usage"],
            "tail_score": controls["tail_score"],
            "trust_radius": (
                np.full(base_context["n_prototypes"], spec["trust_radius"])
                if controls["trust_radii"] is None
                else controls["trust_radii"]
            ),
        }
    )
    _atomic_csv(control_table, moving_dir / "prototype_controls.csv")
    return {
        "static": static,
        "moving": moving,
        "static_dir": static_dir,
        "moving_dir": moving_dir,
        "static_name": _static_name(spec),
        "moving_name": name,
        "pair_spec": pair_spec,
        "controls": controls,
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
    prototype_counts,
    base_epochs,
    continuation_epochs,
    train_samples,
    val_samples,
    base_batch_size,
    continuation_batch_size,
    repo_root,
):
    output_root = Path(output_root)
    result_path = output_root / f"{stage}_validation_results.csv"
    for scenario in V12_SCENARIOS:
        for seed_value in seeds:
            seed = int(seed_value)
            context_root = output_root / stage / scenario / f"seed_{seed}"
            base_context = _ensure_context_base(
                context_root=context_root,
                scenario=scenario,
                seed=seed,
                n_prototypes=int(prototype_counts[scenario]),
                base_epochs=base_epochs,
                train_samples=train_samples,
                val_samples=val_samples,
                base_batch_size=base_batch_size,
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
                    "n_prototypes": base_context["n_prototypes"],
                    "selected_epoch": base_context["base"]["metadata"]["selected_epoch"],
                    **base_metrics,
                }],
                result_path,
                ["stage", "scenario", "seed", "model", "config_id"],
            )

            static_cache = {}
            for spec in specs:
                key = _control_key(spec)
                if key in static_cache:
                    continue
                fitted, artifact_dir = _fit_static_continuation(
                    context_root=context_root,
                    base_context=base_context,
                    seed=seed,
                    spec=spec,
                    epochs=continuation_epochs,
                    batch_size=continuation_batch_size,
                    repo_root=repo_root,
                )
                static_cache[key] = (fitted, artifact_dir)
                metrics = _validation_metrics(fitted)
                _upsert_csv(
                    [{
                        "stage": stage,
                        "scenario": scenario,
                        "seed": seed,
                        "model": _static_name(spec),
                        "baseline": "proto_static_base",
                        "config_id": f"static_{key}",
                        "family": "static",
                        "schedule": spec["schedule"],
                        "n_prototypes": base_context["n_prototypes"],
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
                    batch_size=continuation_batch_size,
                    repo_root=repo_root,
                )
                static = static_cache[_control_key(spec)][0]
                moving_metrics = _validation_metrics(pair["moving"])
                static_metrics = _validation_metrics(static)
                agent = pair["moving"]["gym"].agent
                drift_vector = torch.linalg.vector_norm(
                    agent.prototypes.detach() - agent.initial_prototypes.detach(),
                    dim=1,
                ).cpu().numpy()
                metadata = pair["moving"]["metadata"]
                row = {
                    "stage": stage,
                    "scenario": scenario,
                    "seed": seed,
                    "model": pair["moving_name"],
                    "baseline": pair["static_name"],
                    **spec,
                    "n_prototypes": base_context["n_prototypes"],
                    "n_active_prototypes": int(
                        pair["controls"]["movement_mask"].sum()
                    ),
                    "selected_epoch": metadata["selected_epoch"],
                    "prototype_drift_mean": float(drift_vector.mean()),
                    "prototype_drift_max": float(drift_vector.max()),
                    "movement_rate": float(np.mean(drift_vector > 1e-8)),
                    "projection_state_distance_from_start": metadata[
                        "projection_state_distance_from_start"
                    ],
                    "initial_train_loss_absolute_gap": abs(
                        float(metadata["initial_train_loss"])
                        - float(static["metadata"]["initial_train_loss"])
                    ),
                    "gradient_agreement_rate": metadata.get(
                        "selected_gradient_agreement_rate", np.nan
                    ),
                    "outward_momentum_removals": metadata.get(
                        "outward_momentum_removals", 0
                    ),
                    "paired_cvar50_gap": (
                        moving_metrics["gains_cvar50"]
                        - static_metrics["gains_cvar50"]
                    ),
                    "paired_cvar05_gap": (
                        moving_metrics["gains_cvar05"]
                        - static_metrics["gains_cvar05"]
                    ),
                    "original_cvar50_gap": (
                        moving_metrics["gains_cvar50"]
                        - base_metrics["gains_cvar50"]
                    ),
                    "original_cvar05_gap": (
                        moving_metrics["gains_cvar05"]
                        - base_metrics["gains_cvar05"]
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


def rank_v12_development(
    results,
    *,
    specs,
    expected_seeds=None,
    minimum_cvar50_effect=0.0,
    minimum_cvar05_effect=0.0,
    cvar50_noninferiority_tolerance=0.0,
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
            median_paired_cvar05_gap=("paired_cvar05_gap", "median"),
            minimum_paired_cvar05_gap=("paired_cvar05_gap", "min"),
            cvar05_win_rate=(
                "paired_cvar05_gap", lambda x: float(np.mean(x > 0.0))
            ),
            mean_original_cvar50_gap=("original_cvar50_gap", "mean"),
            median_original_cvar50_gap=("original_cvar50_gap", "median"),
            original_cvar50_win_rate=(
                "original_cvar50_gap", lambda x: float(np.mean(x > 0.0))
            ),
            mean_original_cvar05_gap=("original_cvar05_gap", "mean"),
            median_original_cvar05_gap=("original_cvar05_gap", "median"),
            original_cvar05_win_rate=(
                "original_cvar05_gap", lambda x: float(np.mean(x > 0.0))
            ),
            mean_prototype_drift=("prototype_drift_mean", "mean"),
            seed_movement_rate=(
                "prototype_drift_mean", lambda x: float(np.mean(x > 1e-8))
            ),
            mean_gradient_agreement=("gradient_agreement_rate", "mean"),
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
    cross = (
        scenario.groupby("config_id", as_index=False)
        .agg(
            n_scenarios=("scenario", "nunique"),
            worst_world_mean_cvar50_gap=("mean_paired_cvar50_gap", "min"),
            worst_world_median_cvar50_gap=("median_paired_cvar50_gap", "min"),
            mean_world_cvar50_gap=("mean_paired_cvar50_gap", "mean"),
            minimum_world_cvar50_win_rate=("cvar50_win_rate", "min"),
            worst_world_mean_cvar05_gap=("mean_paired_cvar05_gap", "min"),
            worst_world_median_cvar05_gap=("median_paired_cvar05_gap", "min"),
            mean_world_cvar05_gap=("mean_paired_cvar05_gap", "mean"),
            minimum_world_cvar05_win_rate=("cvar05_win_rate", "min"),
            worst_world_mean_original_cvar50_gap=(
                "mean_original_cvar50_gap", "min"
            ),
            worst_world_median_original_cvar50_gap=(
                "median_original_cvar50_gap", "min"
            ),
            minimum_world_original_cvar50_win_rate=(
                "original_cvar50_win_rate", "min"
            ),
            worst_world_mean_original_cvar05_gap=(
                "mean_original_cvar05_gap", "min"
            ),
            worst_world_median_original_cvar05_gap=(
                "median_original_cvar05_gap", "min"
            ),
            minimum_world_original_cvar05_win_rate=(
                "original_cvar05_win_rate", "min"
            ),
            minimum_world_movement_rate=("seed_movement_rate", "min"),
            maximum_projection_change=("maximum_projection_change", "max"),
            maximum_initial_loss_gap=("maximum_initial_loss_gap", "max"),
        )
    )
    cross = cross[
        cross["n_scenarios"].eq(len(V12_SCENARIOS))
    ].merge(spec_frame, on="config_id", validate="one_to_one")
    integrity = (
        cross["minimum_world_movement_rate"].ge(float(minimum_movement_rate))
        & cross["maximum_projection_change"].le(1e-10)
        & cross["maximum_initial_loss_gap"].le(1e-8)
    )
    cross["utility_viable"] = (
        integrity
        & cross["worst_world_mean_cvar50_gap"].ge(
            float(minimum_cvar50_effect)
        )
        & cross["worst_world_median_cvar50_gap"].gt(0.0)
        & cross["minimum_world_cvar50_win_rate"].ge(float(minimum_win_rate))
        & cross["worst_world_mean_original_cvar50_gap"].ge(
            float(minimum_cvar50_effect)
        )
        & cross["worst_world_median_original_cvar50_gap"].gt(0.0)
        & cross["minimum_world_original_cvar50_win_rate"].ge(
            float(minimum_win_rate)
        )
    )
    cross["tail_viable"] = (
        integrity
        & cross["worst_world_mean_cvar05_gap"].ge(
            float(minimum_cvar05_effect)
        )
        & cross["worst_world_median_cvar05_gap"].gt(0.0)
        & cross["minimum_world_cvar05_win_rate"].ge(float(minimum_win_rate))
        & cross["worst_world_mean_original_cvar05_gap"].ge(
            float(minimum_cvar05_effect)
        )
        & cross["worst_world_median_original_cvar05_gap"].gt(0.0)
        & cross["minimum_world_original_cvar05_win_rate"].ge(
            float(minimum_win_rate)
        )
        & cross["worst_world_mean_cvar50_gap"].ge(
            -float(cvar50_noninferiority_tolerance)
        )
        & cross["worst_world_mean_original_cvar50_gap"].ge(
            -float(cvar50_noninferiority_tolerance)
        )
    )
    cross["development_viable"] = cross["utility_viable"] | cross["tail_viable"]
    cross["claim_lane"] = np.where(
        cross["utility_viable"],
        "cvar50_superiority",
        np.where(
            cross["tail_viable"],
            "cvar05_superiority_cvar50_noninferiority",
            "none",
        ),
    )
    effect50_scale = max(abs(float(minimum_cvar50_effect)), 5e-5)
    effect05_scale = max(abs(float(minimum_cvar05_effect)), 2e-4)
    cross["discovery_score"] = np.maximum(
        np.minimum(
            cross["worst_world_mean_cvar50_gap"],
            cross["worst_world_mean_original_cvar50_gap"],
        )
        / effect50_scale,
        np.minimum(
            cross["worst_world_mean_cvar05_gap"],
            cross["worst_world_mean_original_cvar05_gap"],
        )
        / effect05_scale,
    )
    cross = cross.sort_values(
        [
            "utility_viable",
            "tail_viable",
            "discovery_score",
            "worst_world_mean_cvar50_gap",
            "worst_world_mean_cvar05_gap",
            "config_id",
        ],
        ascending=[False, False, False, False, False, True],
    ).reset_index(drop=True)
    return {"scenario": scenario, "cross_world": cross}


def _promotion_specs(screen_ranking, grid, count):
    ranking = screen_ranking["cross_world"]
    if ranking.empty:
        return []
    chosen = []
    for family in V12_FAMILIES:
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


def _export_uncertainty_contexts(frame, *, path, split, tolerance):
    if frame.empty:
        output = frame.copy()
    else:
        output = frame[frame["family"].ne("static")].copy()
        output.insert(0, "uncertainty_split", str(split))
        output["unsafe_cvar50_label"] = (
            output["paired_cvar50_gap"] < -float(tolerance)
        ).astype(int)
        output["unsafe_cvar05_label"] = (
            output["paired_cvar05_gap"] < -float(tolerance)
        ).astype(int)
        output["selector_training_allowed"] = bool(split != "confirmation")
    _atomic_csv(output, path)
    return output


def run_v12_development(*, output_root, profile="large", repo_root=None):
    repo_root = find_repo_root(repo_root)
    study_root = Path(output_root).resolve()
    output_root = study_root / "development"
    output_root.mkdir(parents=True, exist_ok=True)
    cfg = v12_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    development = cfg["development"]
    grid = v12_development_grid(development.get("grid_limit"))
    _guard_json(
        {
            "schema": "moving_protohedge.v12.development_contract.v1",
            "profile": cfg["name"],
            "grid": grid,
            "scenarios": list(V12_SCENARIOS),
            "code_sha256": v12_code_fingerprint(repo_root),
            "hierarchical_thresholds": {
                key: development[key]
                for key in (
                    "minimum_cvar50_effect",
                    "minimum_cvar05_effect",
                    "cvar50_noninferiority_tolerance",
                    "minimum_win_rate",
                    "minimum_movement_rate",
                )
            },
        },
        output_root / "development_contract.json",
        "V12 development contract",
    )
    screen = _run_development_stage(
        output_root=output_root,
        stage="screen",
        seeds=development["screen_seeds"],
        specs=grid,
        prototype_counts=development["screen_prototype_counts"],
        base_epochs=development["base_epochs"],
        continuation_epochs=development["continuation_epochs"],
        train_samples=development["train_samples"],
        val_samples=development["val_samples"],
        base_batch_size=development["base_batch_size"],
        continuation_batch_size=development["continuation_batch_size"],
        repo_root=repo_root,
    )
    screen_ranking = rank_v12_development(
        screen,
        specs=grid,
        expected_seeds=development["screen_seeds"],
    )
    promoted = _promotion_specs(
        screen_ranking,
        grid,
        min(int(development["promote"]), len(grid)),
    )
    if not promoted:
        raise RuntimeError("V12 screen is incomplete; no settings can be promoted")
    _guard_json(promoted, output_root / "promoted_settings.json", "V12 promotion list")
    _atomic_csv(screen_ranking["scenario"], output_root / "screen_scenario_ranking.csv")
    _atomic_csv(screen_ranking["cross_world"], output_root / "screen_cross_world_ranking.csv")

    promotion = _run_development_stage(
        output_root=output_root,
        stage="promotion",
        seeds=development["promotion_seeds"],
        specs=promoted,
        prototype_counts=development["promotion_prototype_counts"],
        base_epochs=development["base_epochs"],
        continuation_epochs=development["continuation_epochs"],
        train_samples=development["train_samples"],
        val_samples=development["val_samples"],
        base_batch_size=development["base_batch_size"],
        continuation_batch_size=development["continuation_batch_size"],
        repo_root=repo_root,
    )
    promotion_ranking = rank_v12_development(
        promotion,
        specs=promoted,
        expected_seeds=development["promotion_seeds"],
        minimum_cvar50_effect=development["minimum_cvar50_effect"],
        minimum_cvar05_effect=development["minimum_cvar05_effect"],
        cvar50_noninferiority_tolerance=development[
            "cvar50_noninferiority_tolerance"
        ],
        minimum_win_rate=development["minimum_win_rate"],
        minimum_movement_rate=development["minimum_movement_rate"],
    )
    cross = promotion_ranking["cross_world"]
    if cross.empty:
        raise RuntimeError("V12 promotion is incomplete")
    _atomic_csv(
        promotion_ranking["scenario"], output_root / "promotion_scenario_ranking.csv"
    )
    _atomic_csv(cross, output_root / "promotion_cross_world_ranking.csv")
    winner = cross.iloc[0]
    selected_spec = next(
        spec for spec in promoted if spec["config_id"] == winner["config_id"]
    )
    selection = {
        "schema": "moving_protohedge.v12.selection.v1",
        **copy.deepcopy(selected_spec),
        "continuation_epochs": int(development["continuation_epochs"]),
        "selection_rule": (
            "hierarchical CVaR50 superiority, then CVaR5 superiority subject "
            "to CVaR50 noninferiority"
        ),
        "claim_lane": str(winner["claim_lane"]),
        "worst_world_mean_cvar50_gap": float(
            winner["worst_world_mean_cvar50_gap"]
        ),
        "worst_world_mean_cvar05_gap": float(
            winner["worst_world_mean_cvar05_gap"]
        ),
        "worst_world_mean_original_cvar50_gap": float(
            winner["worst_world_mean_original_cvar50_gap"]
        ),
        "worst_world_mean_original_cvar05_gap": float(
            winner["worst_world_mean_original_cvar05_gap"]
        ),
        "minimum_world_cvar50_win_rate": float(
            winner["minimum_world_cvar50_win_rate"]
        ),
        "minimum_world_cvar05_win_rate": float(
            winner["minimum_world_cvar05_win_rate"]
        ),
        "development_viable": bool(winner["development_viable"]),
        "confirmation_data_opened": False,
    }
    _guard_json(selection, output_root / "locked_selection.json", "V12 selection")
    contexts = pd.concat([screen, promotion], ignore_index=True, sort=False)
    uncertainty = _export_uncertainty_contexts(
        contexts,
        path=study_root / "uncertainty_ready_development_contexts.csv",
        split="development",
        tolerance=development["cvar50_noninferiority_tolerance"],
    )
    _write_json_atomic(
        {
            "schema": "moving_protohedge.v12.uncertainty_export.v1",
            "selector_fitted": False,
            "permitted_use": "future method development after framing approval",
            "confirmation_rows_reserved": True,
            "n_rows": int(len(uncertainty)),
        },
        study_root / "uncertainty_ready_manifest.json",
    )
    return {
        "screen_results": screen,
        "screen_ranking": screen_ranking,
        "promoted_specs": promoted,
        "promotion_results": promotion,
        "promotion_ranking": promotion_ranking,
        "selection": selection,
        "uncertainty_contexts": uncertainty,
    }


def _branch_integrity_row(base_context, pair, spec, scenario, seed):
    static_meta = pair["static"]["metadata"]
    moving_meta = pair["moving"]["metadata"]
    moving_agent = pair["moving"]["gym"].agent
    static_agent = pair["static"]["gym"].agent
    moving_drift = torch.linalg.vector_norm(
        moving_agent.prototypes.detach() - moving_agent.initial_prototypes.detach(),
        dim=1,
    ).cpu().numpy()
    static_drift = torch.linalg.vector_norm(
        static_agent.prototypes.detach() - static_agent.initial_prototypes.detach(),
        dim=1,
    ).cpu().numpy()
    inactive = pair["controls"]["movement_mask"] < 0.5
    inactive_drift = float(moving_drift[inactive].max()) if inactive.any() else 0.0
    initial_gap = abs(
        float(moving_meta["initial_train_loss"])
        - float(static_meta["initial_train_loss"])
    )
    exact_start = (
        moving_meta["request"]["initial_state_sha256"]
        == static_meta["request"]["initial_state_sha256"]
    )
    projection_static = float(static_meta["projection_state_distance_from_start"])
    projection_moving = float(moving_meta["projection_state_distance_from_start"])
    return {
        "scenario": scenario,
        "seed": int(seed),
        "config_id": spec["config_id"],
        "claim_lane": "",
        "exact_common_start": bool(exact_start),
        "initial_train_loss_absolute_gap": float(initial_gap),
        "static_projection_change_l2": projection_static,
        "moving_projection_change_l2": projection_moving,
        "static_prototype_drift_max": float(static_drift.max()),
        "moving_prototype_drift_mean": float(moving_drift.mean()),
        "moving_prototype_drift_max": float(moving_drift.max()),
        "inactive_prototype_drift_max": inactive_drift,
        "n_active_prototypes": int(pair["controls"]["movement_mask"].sum()),
        "training_differences": json.dumps(
            pair["pair_spec"]["training_differences"]
        ),
        "pair_integrity_pass": bool(
            exact_start
            and initial_gap <= 1e-8
            and projection_static <= 1e-10
            and projection_moving <= 1e-10
            and float(static_drift.max()) <= 1e-10
            and inactive_drift <= 1e-10
        ),
    }


def _confirmation_environments(scenario, confirmation):
    return v10._confirmation_environments(scenario, confirmation)


def run_v12_confirmation(
    *,
    output_root,
    selection=None,
    profile="large",
    repo_root=None,
):
    repo_root = find_repo_root(repo_root)
    study_root = Path(output_root).resolve()
    confirmation_root = study_root / "confirmation"
    confirmation_root.mkdir(parents=True, exist_ok=True)
    cfg = v12_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    confirmation = cfg["confirmation"]
    development = cfg["development"]
    if selection is None:
        selection_path = study_root / "development" / "locked_selection.json"
        if not selection_path.exists():
            raise FileNotFoundError("Run V12 development before confirmation")
        selection = json.loads(selection_path.read_text())
    if bool(selection.get("confirmation_data_opened", False)):
        raise ValueError("The locked V12 selection has an invalid confirmation flag")
    if not bool(selection.get("development_viable", False)):
        skipped = {
            "status": "skipped",
            "reason": "No candidate passed the frozen V12 development gate",
            "selection": selection,
        }
        _guard_json(skipped, confirmation_root / "skipped.json", "V12 skip decision")
        return skipped

    selected_spec = {
        key: copy.deepcopy(selection[key])
        for key in _spec("x", "x").keys()
    }
    contract = {
        "schema": "moving_protohedge.v12.confirmation_contract.v1",
        "profile": cfg,
        "selection": selection,
        "selected_spec": selected_spec,
        "scenarios": list(V12_SCENARIOS),
        "evaluation_grids": {
            scenario: _confirmation_environments(scenario, confirmation)
            for scenario in V12_SCENARIOS
        },
        "code_sha256": v12_code_fingerprint(repo_root),
    }
    _guard_json(
        contract,
        confirmation_root / "confirmation_contract.json",
        "V12 confirmation contract",
    )
    result_path = confirmation_root / "confirmation_results.csv"
    mechanism_path = confirmation_root / "mechanism_results.csv"
    branch_path = confirmation_root / "branch_integrity_audit.csv"

    for scenario in V12_SCENARIOS:
        environments = _confirmation_environments(scenario, confirmation)
        for seed_value in confirmation["seeds"]:
            seed = int(seed_value)
            context_root = confirmation_root / scenario / f"seed_{seed}"
            base_context = _ensure_context_base(
                context_root=context_root,
                scenario=scenario,
                seed=seed,
                n_prototypes=int(confirmation["prototype_counts"][scenario]),
                base_epochs=confirmation["base_epochs"],
                train_samples=confirmation["train_samples"],
                val_samples=confirmation["val_samples"],
                base_batch_size=confirmation["base_batch_size"],
                repo_root=repo_root,
            )
            pair = _fit_candidate_pair(
                context_root=context_root,
                base_context=base_context,
                seed=seed,
                spec=selected_spec,
                epochs=confirmation["continuation_epochs"],
                batch_size=confirmation["continuation_batch_size"],
                repo_root=repo_root,
                locked=True,
            )
            branch_row = _branch_integrity_row(
                base_context, pair, selected_spec, scenario, seed
            )
            branch_row["claim_lane"] = selection["claim_lane"]
            _upsert_csv(
                [branch_row], branch_path, ["scenario", "seed", "config_id"]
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
                    metrics, path_file = v9._evaluate_cached(
                        root=context_root / "evaluations" / environment / baseline_name,
                        model_name=baseline_name,
                        scenario=scenario,
                        environment=environment,
                        world_config=test_world,
                        state_sha256="deterministic_baseline",
                        strategy=(
                            "unhedged"
                            if baseline_name == "unhedged"
                            else "analytical_black_scholes"
                        ),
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
                    "role": "original_static_protohedge",
                    "fitted": base_context["base"],
                    "artifact_dir": base_context["base_dir"],
                    "is_proto": True,
                },
                {
                    "name": pair["static_name"],
                    "baseline": "proto_static_base",
                    "role": "matched_static_continuation",
                    "fitted": pair["static"],
                    "artifact_dir": pair["static_dir"],
                    "is_proto": True,
                },
                {
                    "name": pair["moving_name"],
                    "baseline": pair["static_name"],
                    "role": "locked_moving_candidate",
                    "fitted": pair["moving"],
                    "artifact_dir": pair["moving_dir"],
                    "is_proto": True,
                },
            ]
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
                    _upsert_csv(
                        [mechanism], mechanism_path, ["scenario", "seed", "model"]
                    )
            del pair, base_context
            gc.collect()

    results = pd.read_csv(result_path)
    mechanism = pd.read_csv(mechanism_path)
    branch = pd.read_csv(branch_path)
    return {
        "status": "complete",
        "results": results,
        "mechanism": mechanism,
        "branch_audit": branch,
        "selection": selection,
        "moving_model": "moving_v12_locked",
        "static_continuation_model": _static_name(selected_spec),
    }


def summarize_v12(
    confirmation,
    *,
    output_root,
    profile="large",
    repo_root=None,
):
    output_root = Path(output_root).resolve()
    analysis_root = output_root / "analysis"
    analysis_root.mkdir(parents=True, exist_ok=True)
    cfg = v12_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    if confirmation.get("status") != "complete":
        summary = {
            "status": confirmation.get("status", "not_run"),
            "reason": confirmation.get("reason", "Confirmation is unavailable"),
            "paper_claim_supported": False,
        }
        _write_json_atomic(summary, analysis_root / "v12_decision.json")
        return summary

    results = confirmation["results"]
    primary = v9.run_v9_paired_inference(
        results,
        output_root=analysis_root / "paired_inference",
        repeats=int(cfg["bootstrap_repeats"]),
        random_state=20260921,
        environments=("matched",),
    )
    benchmark_input = results[
        results["model"].isin(["moving_v12_locked", "proto_static_base"])
    ].copy()
    benchmark_input.loc[
        benchmark_input["model"].eq("moving_v12_locked"), "baseline"
    ] = "proto_static_base"
    benchmark_input.loc[
        benchmark_input["model"].eq("proto_static_base"), "baseline"
    ] = ""
    original = v9.run_v9_paired_inference(
        benchmark_input,
        output_root=analysis_root / "original_static_inference",
        repeats=int(cfg["bootstrap_repeats"]),
        random_state=20260922,
        environments=("matched",),
    )
    inference = primary["summary"]
    original_inference = original["summary"]
    selection = confirmation["selection"]
    metric = (
        "gains_cvar50_gap"
        if selection["claim_lane"] == "cvar50_superiority"
        else "gains_cvar05_gap"
    )
    target = inference[
        inference["candidate"].eq(confirmation["moving_model"])
        & inference["baseline"].eq(confirmation["static_continuation_model"])
        & inference["metric"].eq(metric)
        & inference["environment"].eq("matched")
    ].copy()
    original_target = original_inference[
        original_inference["candidate"].eq(confirmation["moving_model"])
        & original_inference["baseline"].eq("proto_static_base")
        & original_inference["metric"].eq(metric)
        & original_inference["environment"].eq("matched")
    ].copy()

    def _superiority_pass(frame):
        return bool(
            frame["scenario"].nunique() == len(V12_SCENARIOS)
            and (frame["ci_low"] > 0.0).all()
            and (
                frame["seed_win_rate"]
                >= float(cfg["confirmation"]["minimum_seed_win_rate"])
            ).all()
        )

    matched_target_pass = _superiority_pass(target)
    original_target_pass = _superiority_pass(original_target)
    target_pass = bool(matched_target_pass and original_target_pass)
    safeguard_pass = True
    if selection["claim_lane"] != "cvar50_superiority":
        safeguard = inference[
            inference["candidate"].eq(confirmation["moving_model"])
            & inference["baseline"].eq(confirmation["static_continuation_model"])
            & inference["metric"].eq("gains_cvar50_gap")
            & inference["environment"].eq("matched")
        ]
        original_safeguard = original_inference[
            original_inference["candidate"].eq(confirmation["moving_model"])
            & original_inference["baseline"].eq("proto_static_base")
            & original_inference["metric"].eq("gains_cvar50_gap")
            & original_inference["environment"].eq("matched")
        ]
        tolerance = float(
            cfg["development"]["cvar50_noninferiority_tolerance"]
        )
        safeguard_pass = bool(
            safeguard["scenario"].nunique() == len(V12_SCENARIOS)
            and (safeguard["ci_low"] >= -tolerance).all()
            and original_safeguard["scenario"].nunique() == len(V12_SCENARIOS)
            and (original_safeguard["ci_low"] >= -tolerance).all()
        )
    def _boolean_series_all(series):
        if pd.api.types.is_bool_dtype(series):
            return bool(series.all())
        return bool(
            series.astype(str).str.strip().str.lower().isin({"true", "1"}).all()
        )

    branch_pass = _boolean_series_all(
        confirmation["branch_audit"]["pair_integrity_pass"]
    )
    moving_mechanism = confirmation["mechanism"][
        confirmation["mechanism"]["model"].eq(confirmation["moving_model"])
    ]
    interpretation_pass = bool(
        moving_mechanism["scenario"].nunique() == len(V12_SCENARIOS)
        and _boolean_series_all(moving_mechanism["interpretability_preserved"])
    )
    decision = {
        "status": "complete",
        "claim_lane": selection["claim_lane"],
        "primary_metric": metric,
        "matched_static_superiority_in_both_worlds": matched_target_pass,
        "original_static_superiority_in_both_worlds": original_target_pass,
        "positive_interval_and_win_rate_in_both_worlds_and_controls": target_pass,
        "cvar50_noninferiority_pass": safeguard_pass,
        "pair_integrity_pass": branch_pass,
        "interpretability_preserved": interpretation_pass,
        "paper_claim_supported": bool(
            target_pass and safeguard_pass and branch_pass and interpretation_pass
        ),
        "important_scope": (
            "The claim applies to the frozen V12 method and evaluated simulation "
            "distributions; it is not a universal claim about all moving prototypes."
        ),
    }
    _write_json_atomic(decision, analysis_root / "v12_decision.json")
    target["comparison"] = "matched_static_continuation"
    original_target["comparison"] = "original_static_protohedge"
    primary_claim = pd.concat([target, original_target], ignore_index=True)
    _atomic_csv(primary_claim, analysis_root / "primary_claim_inference.csv")
    _export_confirmation_uncertainty_rows(
        pd.concat(
            [
                primary["contexts"].assign(
                    comparison="matched_static_continuation"
                ),
                original["contexts"].assign(
                    comparison="original_static_protohedge"
                ),
            ],
            ignore_index=True,
        ),
        output_root=output_root,
        tolerance=cfg["development"]["cvar50_noninferiority_tolerance"],
    )
    return {
        "decision": decision,
        "paired_inference": primary,
        "original_static_inference": original,
        "primary_claim": primary_claim,
    }


def _export_confirmation_uncertainty_rows(contexts, *, output_root, tolerance):
    selected = contexts[
        contexts["candidate"].eq("moving_v12_locked")
    ].copy()
    if not selected.empty:
        selected.insert(0, "uncertainty_split", "confirmation_reserved")
        selected["unsafe_label"] = (
            selected["estimate"] < -float(tolerance)
        ).astype(int)
        selected["selector_training_allowed"] = False
    path = Path(output_root) / "uncertainty_ready_confirmation_contexts_RESERVED.csv"
    _atomic_csv(selected, path)
    return selected


def load_v12_confirmation(output_root):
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
        "moving_model": "moving_v12_locked",
        "static_continuation_model": _static_name(selection),
    }


def run_v12_study(*, output_root, profile="large", repo_root=None):
    """Run the immutable and resumable V12 development/confirmation workflow."""
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    freeze_v12_protocol(output_root, profile=profile)
    development = run_v12_development(
        output_root=output_root, profile=profile, repo_root=repo_root
    )
    confirmation = run_v12_confirmation(
        output_root=output_root,
        selection=development["selection"],
        profile=profile,
        repo_root=repo_root,
    )
    summary = summarize_v12(
        confirmation,
        output_root=output_root,
        profile=profile,
        repo_root=repo_root,
    )
    return {
        "development": development,
        "confirmation": confirmation,
        "summary": summary,
    }


def v12_preflight(profile="smoke"):
    cfg = v12_profile(profile)
    grid = v12_development_grid(cfg["development"].get("grid_limit"))
    ids = [spec["config_id"] for spec in grid]
    if len(ids) != len(set(ids)):
        raise AssertionError("V12 configuration identifiers must be unique")
    for spec in grid:
        pair = v12_continuation_pair_spec(7, 3, 32, spec)
        if pair["static_training"]["permutation_seed"] != pair["moving_training"]["permutation_seed"]:
            raise AssertionError("V12 pairs must share minibatch order")
        if pair["objective"] != _objective_for_spec(spec):
            raise AssertionError("V12 pair objective mismatch")
    return {
        "profile": cfg["name"],
        "n_grid_settings": len(grid),
        "families": sorted({spec["family"] for spec in grid}),
        "seed_partitions_disjoint": True,
        "status": "passed",
    }
