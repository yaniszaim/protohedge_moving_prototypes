"""Large analysis-only V8 study for moving ProtoHedge.

V8 resolves the questions left by V7 without reopening empirical calibration or
test outcomes.  Expensive stages are independently checkpointed and can be
resumed after a kernel restart.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from deephedging.conformal_protohedge_utils import find_repo_root
from deephedging.moving_prototypes_phase2_utils import (
    run_phase2_real_study,
    run_phase2_synthetic_study,
)
from deephedging.paper_study_torch import (
    ALL_TICKERS,
    empirical_panel_readiness,
    seed_aware_paired_block_bootstrap,
    summarize_synthetic_effects,
)


V8_SCHEMA = "moving_protohedge.development.v8"
V8_SEEDS = (1234, 2025, 27182, 31415, 4242, 9001)
V8_SYNTHETIC_SEEDS = (1234, 2025, 31415, 4242)
V8_PROTOTYPE_COUNTS = (50, 100)
V8_MAX_EPOCHS = 320
V8_CONTINUATION_EPOCHS = 140
V8_SYNTHETIC_EPOCHS = 220


V8_DEVELOPMENT_PROTOCOL = {
    "schema": V8_SCHEMA,
    "status": "post_confirmation_analysis_only_large_development",
    "purpose": (
        "Test whether projection geometry or responsibility collapse explains "
        "the unstable V7 moving-prototype effect, and determine whether K=50 "
        "or K=100 should enter a later frozen confirmation."
    ),
    "outcome_firewall": {
        "empirical_training": "pre-2016 train partition",
        "checkpoint_selection": "2016-2018 validation partition",
        "method_development": "2019-2021 analysis partition",
        "empirical_calibration": "not scored",
        "empirical_test": "not scored",
    },
    "real_data": {
        "target_tickers": list(ALL_TICKERS),
        "eligibility": "corrected v3 episodes with CRSP total returns",
        "seeds": list(V8_SEEDS),
        "prototype_counts": list(V8_PROTOTYPE_COUNTS),
        "maximum_epochs": V8_MAX_EPOCHS,
        "checkpointing": "every fitted model and diagnostic stage is resumable",
    },
    "questions": [
        "Does removing the learned MLP projection repair prototype usage?",
        "Does a trainable near-identity linear projection preserve that repair?",
        "Does a flatter similarity temperature improve routing without losing CVaR5?",
        "Do 1e-2 or 1e-1 usage penalties repair collapse where 1e-3 failed?",
        "Does local-convex-hull movement remain useful with an identity projection?",
        "Does K=50 reproduce its V7 advantage across all assets and six seeds?",
        "Does movement help when continued from the exact same converged static checkpoint?",
        "Under which controlled synthetic conditions does movement help or fail?",
    ],
    "primary_development_metric": (
        "paired analysis CVaR5 difference relative to the architecture-matched "
        "static baseline; positive favors the candidate"
    ),
    "model_grid": {
        "k100": [
            "proto_static",
            "proto_static_identity",
            "proto_static_identity_temp2",
            "proto_static_linear_identity",
            "moving_strong_anchor",
            "moving_anchor_identity",
            "moving_anchor_identity_temp2",
            "moving_anchor_identity_usage_1e2",
            "moving_anchor_identity_usage_1e1",
            "moving_anchor_linear_identity",
            "moving_manifold",
            "moving_manifold_identity",
            "vanilla",
        ],
        "k50": [
            "proto_static",
            "proto_static_identity",
            "proto_static_linear_identity",
            "moving_strong_anchor",
            "moving_anchor_identity",
            "moving_anchor_identity_usage_1e2",
            "moving_anchor_linear_identity",
            "moving_manifold_identity",
        ],
        "matched_k100": [
            "matched_static_learned_adaptive",
            "matched_moving_learned_adaptive",
            "matched_static_learned_frozen",
            "matched_moving_learned_frozen",
            "matched_static_identity",
            "matched_moving_identity",
        ],
        "settings": {
            "similarity_temperatures": [1.0, 2.0],
            "usage_balance_weights": [0.0, 0.01, 0.1],
            "linear_identity_weight": 0.01,
            "anchor_weight": 0.001,
            "prototype_learning_rate_scale": 0.25,
            "prototype_unfreeze_epoch": 10,
        },
    },
    "decision_rules": {
        "performance_robust": (
            "positive mean and median CVaR5 gap, context win rate >= 2/3, and "
            "nonnegative leave-one-ticker and leave-one-seed mean gaps"
        ),
        "usage_repaired": (
            "global soft effective prototypes >= max(3, 5% of K), global hard "
            "active prototypes >= the same threshold, and maximum soft share <= 0.50"
        ),
        "interpretability_tolerance": (
            "usage repair may cost at most 0.001 analysis CVaR5 relative to its "
            "matched static control"
        ),
        "convergence": (
            "no more than 20% of fits may select within the final 10% of the budget"
        ),
        "matched_movement": (
            "movement is independently useful only if the matched median gap is "
            "positive, win rate is at least 2/3, and leave-one-ticker means stay nonnegative"
        ),
    },
    "synthetic": {
        "scenarios": ["black_scholes", "stochastic_vol"],
        "seeds": list(V8_SYNTHETIC_SEEDS),
        "maximum_epochs": V8_SYNTHETIC_EPOCHS,
        "role": "mechanism and distribution-shift evidence, not empirical confirmation",
    },
    "interpretation_boundary": (
        "V8 selects a method on analysis data. It cannot create a new confirmatory "
        "empirical claim because earlier work has already inspected the 2025 test period."
    ),
}


V8_COMMON_TRAINING = {
    "lr": 1e-3,
    "clipvalue": 1.0,
    "global_clipnorm": 1.0,
    "lr_decay_factor": 0.5,
    "lr_decay_patience": 10,
    "lr_min": 1e-5,
    "scheduler_monitor": "val",
    "early_stopping_patience": 45,
    "early_stopping_min_delta": 1e-5,
    "early_stopping_min_epoch": 70,
}


V8_CONTINUATION_TRAINING = {
    "lr": 2.5e-4,
    "clipvalue": 1.0,
    "global_clipnorm": 1.0,
    "lr_decay_factor": 0.5,
    "lr_decay_patience": 8,
    "lr_min": 1e-5,
    "scheduler_monitor": "val",
    "early_stopping_patience": 30,
    "early_stopping_min_delta": 1e-5,
    "early_stopping_min_epoch": 25,
    "selection_min_epoch": 0,
    "prototype_unfreeze_epoch": 0,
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
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def v8_protocol_sha256(protocol=None):
    payload = copy.deepcopy(protocol or V8_DEVELOPMENT_PROTOCOL)
    payload.pop("protocol_sha256", None)
    serialized = json.dumps(
        _jsonable(payload), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def freeze_v8_protocol(output_root, protocol=None):
    """Write an immutable V8 development contract before fitting any model."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(protocol or V8_DEVELOPMENT_PROTOCOL)
    payload.pop("protocol_sha256", None)
    if payload.get("schema") != V8_SCHEMA:
        raise ValueError("Unknown V8 development protocol schema")
    payload["protocol_sha256"] = v8_protocol_sha256(payload)
    path = output_root / "frozen_v8_development_protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != payload:
            raise ValueError(
                "The V8 development protocol changed. Use a new output root."
            )
    else:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(path)
    return payload, path


def eligible_v8_tickers(repo_root=None):
    readiness = empirical_panel_readiness(repo_root, tickers=ALL_TICKERS)
    return tuple(readiness.loc[readiness["eligible"], "ticker"].tolist())


def _static_training(**overrides):
    return {
        **copy.deepcopy(V8_COMMON_TRAINING),
        "selection_min_epoch": 1,
        "prototype_unfreeze_epoch": 0,
        "proto_anchor_weight": 0.0,
        "proto_diversity_weight": 0.0,
        "proto_l2_weight": 0.0,
        "prototype_lr_scale": 1.0,
        **overrides,
    }


def _moving_training(**overrides):
    return {
        **copy.deepcopy(V8_COMMON_TRAINING),
        "selection_min_epoch": 11,
        "prototype_unfreeze_epoch": 10,
        "proto_anchor_weight": 1e-3,
        "proto_diversity_weight": 1e-3,
        "proto_l2_weight": 1e-4,
        "prototype_lr_scale": 0.25,
        **overrides,
    }


def _standard_spec(
    name,
    description,
    *,
    learn_prototypes,
    projection_mode="learned",
    similarity_temperature=1.0,
    baseline=None,
    training=None,
):
    result = {
        "name": name,
        "description": description,
        "model": {
            "proto_variant": "standard",
            "learn_prototypes": bool(learn_prototypes),
            "projection_mode": projection_mode,
            "similarity_temperature": float(similarity_temperature),
        },
        "training": (
            _moving_training() if learn_prototypes else _static_training()
        ),
    }
    if baseline is not None:
        result["baseline"] = baseline
    result["training"].update(copy.deepcopy(training or {}))
    return result


def _manifold_spec(name, description, *, projection_mode, baseline):
    return {
        "name": name,
        "description": description,
        "baseline": baseline,
        "model": {
            "proto_variant": "manifold",
            "learn_prototypes": True,
            "projection_mode": projection_mode,
            "similarity_temperature": 1.0,
            "anchor_neighbor_count": 64,
            "anchor_temperature": 1.0,
            "anchor_initial_logit_gap": 8.0,
        },
        "training": _moving_training(proto_anchor_weight=0.0),
    }


def v8_k100_specs():
    """Full architecture, routing, and geometry grid at K=100."""
    return [
        _standard_spec(
            "proto_static",
            "Original fixed ProtoHedge with learned MLP projection",
            learn_prototypes=False,
        ),
        _standard_spec(
            "proto_static_identity",
            "Fixed prototypes with distances in standardized input space",
            learn_prototypes=False,
            projection_mode="identity",
            baseline="proto_static",
        ),
        _standard_spec(
            "proto_static_identity_temp2",
            "Identity static control with a flatter temperature of 2",
            learn_prototypes=False,
            projection_mode="identity",
            similarity_temperature=2.0,
            baseline="proto_static_identity",
        ),
        _standard_spec(
            "proto_static_linear_identity",
            "Trainable linear projection anchored near the identity",
            learn_prototypes=False,
            projection_mode="linear_identity",
            baseline="proto_static_identity",
            training={"projection_identity_weight": 1e-2},
        ),
        _standard_spec(
            "moving_strong_anchor",
            "V7 continuity candidate with learned MLP projection",
            learn_prototypes=True,
            baseline="proto_static",
        ),
        _standard_spec(
            "moving_anchor_identity",
            "Anchored movement with no learned projection",
            learn_prototypes=True,
            projection_mode="identity",
            baseline="proto_static_identity",
        ),
        _standard_spec(
            "moving_anchor_identity_temp2",
            "Identity movement with a flatter temperature of 2",
            learn_prototypes=True,
            projection_mode="identity",
            similarity_temperature=2.0,
            baseline="proto_static_identity_temp2",
        ),
        _standard_spec(
            "moving_anchor_identity_usage_1e2",
            "Identity movement with 1e-2 aggregate usage balancing",
            learn_prototypes=True,
            projection_mode="identity",
            baseline="proto_static_identity",
            training={"similarity_usage_balance_weight": 1e-2},
        ),
        _standard_spec(
            "moving_anchor_identity_usage_1e1",
            "Identity movement with 1e-1 aggregate usage balancing",
            learn_prototypes=True,
            projection_mode="identity",
            baseline="proto_static_identity",
            training={"similarity_usage_balance_weight": 1e-1},
        ),
        _standard_spec(
            "moving_anchor_linear_identity",
            "Anchored movement with a trainable near-identity linear projection",
            learn_prototypes=True,
            projection_mode="linear_identity",
            baseline="proto_static_linear_identity",
            training={"projection_identity_weight": 1e-2},
        ),
        _manifold_spec(
            "moving_manifold",
            "Local-convex-hull movement with the learned MLP projection",
            projection_mode="learned",
            baseline="proto_static",
        ),
        _manifold_spec(
            "moving_manifold_identity",
            "Local-convex-hull movement in standardized input space",
            projection_mode="identity",
            baseline="proto_static_identity",
        ),
    ]


def v8_k50_specs():
    """Focused K=50 replication of the most informative V8 contrasts."""
    keep = {
        "proto_static",
        "proto_static_identity",
        "proto_static_linear_identity",
        "moving_strong_anchor",
        "moving_anchor_identity",
        "moving_anchor_identity_usage_1e2",
        "moving_anchor_linear_identity",
        "moving_manifold_identity",
    }
    return [spec for spec in v8_k100_specs() if spec["name"] in keep]


def v8_matched_specs():
    """Continuations sharing exact converged static checkpoints."""
    static_training = copy.deepcopy(V8_CONTINUATION_TRAINING)
    moving_training = {
        **copy.deepcopy(V8_CONTINUATION_TRAINING),
        "proto_anchor_weight": 1e-3,
        "proto_diversity_weight": 1e-3,
        "proto_l2_weight": 1e-4,
        "prototype_lr_scale": 0.25,
    }
    return [
        {
            **_standard_spec(
                "matched_static_learned_adaptive",
                "Static continuation with learned projection adaptive",
                learn_prototypes=False,
            ),
            "training": copy.deepcopy(static_training),
            "initialize_from": "proto_static",
        },
        {
            **_standard_spec(
                "matched_moving_learned_adaptive",
                "Moving continuation with learned projection adaptive",
                learn_prototypes=True,
                baseline="matched_static_learned_adaptive",
            ),
            "training": copy.deepcopy(moving_training),
            "initialize_from": "proto_static",
        },
        {
            **_standard_spec(
                "matched_static_learned_frozen",
                "Static continuation with converged projection frozen",
                learn_prototypes=False,
            ),
            "training": {
                **copy.deepcopy(static_training),
                "projection_freeze_epoch": 0,
            },
            "initialize_from": "proto_static",
        },
        {
            **_standard_spec(
                "matched_moving_learned_frozen",
                "Moving continuation with converged projection frozen",
                learn_prototypes=True,
                baseline="matched_static_learned_frozen",
            ),
            "training": {
                **copy.deepcopy(moving_training),
                "projection_freeze_epoch": 0,
            },
            "initialize_from": "proto_static",
        },
        {
            **_standard_spec(
                "matched_static_identity",
                "Static continuation under exact identity geometry",
                learn_prototypes=False,
                projection_mode="identity",
            ),
            "training": copy.deepcopy(static_training),
            "initialize_from": "proto_static_identity",
        },
        {
            **_standard_spec(
                "matched_moving_identity",
                "Moving continuation under exact identity geometry",
                learn_prototypes=True,
                projection_mode="identity",
                baseline="matched_static_identity",
            ),
            "training": copy.deepcopy(moving_training),
            "initialize_from": "proto_static_identity",
        },
    ]


def v8_synthetic_specs():
    keep = {
        "proto_static",
        "proto_static_identity",
        "moving_strong_anchor",
        "moving_anchor_identity_usage_1e2",
        "moving_manifold_identity",
    }
    return [spec for spec in v8_k100_specs() if spec["name"] in keep]


def v8_workload(tickers):
    n_tickers = len(tuple(tickers))
    rows = [
        {
            "stage": "real_k100",
            "contexts": n_tickers * len(V8_SEEDS),
            "models_per_context": len(v8_k100_specs()) + 1,
            "maximum_epochs": V8_MAX_EPOCHS,
            "notes": "includes vanilla; hidden source training is reused",
        },
        {
            "stage": "real_k50",
            "contexts": n_tickers * len(V8_SEEDS),
            "models_per_context": len(v8_k50_specs()) + 1,
            "maximum_epochs": V8_MAX_EPOCHS,
            "notes": "focused count replication plus hidden vanilla prototype source",
        },
        {
            "stage": "matched_k100",
            "contexts": n_tickers * len(V8_SEEDS),
            "models_per_context": len(v8_matched_specs()),
            "maximum_epochs": V8_CONTINUATION_EPOCHS,
            "notes": "reuses exact K=100 static checkpoints",
        },
        {
            "stage": "synthetic",
            "contexts": 2 * len(V8_SYNTHETIC_SEEDS),
            "models_per_context": len(v8_synthetic_specs()) + 1,
            "maximum_epochs": V8_SYNTHETIC_EPOCHS,
            "notes": "five variants plus hidden vanilla source in two training worlds",
        },
    ]
    frame = pd.DataFrame(rows)
    frame["maximum_model_fits"] = (
        frame["contexts"] * frame["models_per_context"]
    )
    return frame


def run_v8_real_grid(
    *,
    n_prototypes,
    repo_root=None,
    output_root=None,
    tickers=None,
):
    repo_root = find_repo_root(repo_root)
    tickers = tuple(tickers or eligible_v8_tickers(repo_root))
    if not tickers:
        raise ValueError("No ticker passes the corrected total-return data gate")
    count = int(n_prototypes)
    if count not in V8_PROTOTYPE_COUNTS:
        raise ValueError(f"V8 only permits prototype counts {V8_PROTOTYPE_COUNTS}")
    specs = v8_k100_specs() if count == 100 else v8_k50_specs()
    output_root = output_root or (
        f".deephedging_real_runs/moving_prototypes_v8/real_k{count}"
    )
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root,
        tickers=tickers,
        seeds=V8_SEEDS,
        variants=specs,
        epochs=V8_MAX_EPOCHS,
        batch_size=64,
        n_prototypes=count,
        n_steps=20,
        include_vanilla=count == 100,
        score_splits=("val", "analysis_train"),
        diagnostic_splits=("analysis_train",),
    )


def run_v8_matched_controls(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_v8/matched_k100",
    source_root=".deephedging_real_runs/moving_prototypes_v8/real_k100",
    tickers=None,
):
    repo_root = find_repo_root(repo_root)
    tickers = tuple(tickers or eligible_v8_tickers(repo_root))
    if not tickers:
        raise ValueError("No ticker passes the corrected total-return data gate")
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root,
        tickers=tickers,
        seeds=V8_SEEDS,
        variants=v8_matched_specs(),
        epochs=V8_CONTINUATION_EPOCHS,
        batch_size=64,
        n_prototypes=100,
        n_steps=20,
        include_vanilla=False,
        prototype_source_root=source_root,
        initialization_source_root=source_root,
        require_static_control=False,
        score_splits=("val", "analysis_train"),
        diagnostic_splits=("analysis_train",),
    )


def run_v8_synthetic(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_v8/synthetic",
):
    return run_phase2_synthetic_study(
        repo_root=repo_root,
        output_root=output_root,
        scenarios=("black_scholes", "stochastic_vol"),
        seeds=V8_SYNTHETIC_SEEDS,
        variants=v8_synthetic_specs(),
        epochs=V8_SYNTHETIC_EPOCHS,
        train_samples=3500,
        val_samples=1200,
        analysis_samples=1500,
        calibration_samples=1500,
        test_samples=5000,
        steps=20,
        batch_size=128,
        n_prototypes=100,
    )


def load_v8_stage(output_root):
    root = Path(output_root)
    results_path = root / "model_results.csv"
    diagnostics_path = root / "episode_diagnostics.csv"
    if not results_path.exists() or not diagnostics_path.exists():
        raise FileNotFoundError(f"Incomplete V8 stage under {root}")
    return pd.read_csv(results_path), pd.read_csv(diagnostics_path)


def _baseline_map(specs):
    return {
        spec["name"]: spec["baseline"]
        for spec in specs
        if spec.get("baseline") is not None
    }


def _context_effects(results, specs, *, stage, n_prototypes):
    selected = results[results["split"].eq("analysis_train")].copy()
    keys = ["ticker", "seed"]
    metric_columns = {
        "cvar05": "gains_cvar05",
        "mean_gain": "gains_mean",
        "error_rmse": "premium_adjusted_hedging_error_rmse",
        "transaction_cost": "cost_mean",
        "shortfall_probability": "shortfall_prob",
    }
    rows = []
    for candidate, baseline in _baseline_map(specs).items():
        candidate_rows = selected[selected["model"].eq(candidate)]
        baseline_rows = selected[selected["model"].eq(baseline)]
        if candidate_rows.empty or baseline_rows.empty:
            continue
        available = [
            column
            for column in metric_columns.values()
            if column in candidate_rows and column in baseline_rows
        ]
        left = candidate_rows[keys + available].copy()
        right = baseline_rows[keys + available].copy()
        paired = left.merge(
            right,
            on=keys,
            suffixes=("_candidate", "_baseline"),
            validate="one_to_one",
        )
        if len(paired) != len(left) or len(paired) != len(right):
            raise ValueError(
                f"Unbalanced V8 contexts for {candidate} versus {baseline}"
            )
        for row in paired.itertuples(index=False):
            record = {
                "stage": stage,
                "n_prototypes": int(n_prototypes),
                "candidate": candidate,
                "baseline": baseline,
                "ticker": row.ticker,
                "seed": int(row.seed),
            }
            row_values = row._asdict()
            for short, column in metric_columns.items():
                candidate_key = f"{column}_candidate"
                baseline_key = f"{column}_baseline"
                if candidate_key in row_values:
                    record[f"{short}_gap"] = float(
                        row_values[candidate_key] - row_values[baseline_key]
                    )
            rows.append(record)
    return pd.DataFrame(rows)


def _effect_summary(contexts):
    rows = []
    group_keys = ["stage", "n_prototypes", "candidate", "baseline"]
    for keys, frame in contexts.groupby(group_keys, sort=True):
        values = frame["cvar05_gap"].to_numpy(float)
        seed_means = frame.groupby("seed")["cvar05_gap"].mean()
        ticker_means = frame.groupby("ticker")["cvar05_gap"].mean()
        leave_seed = [
            frame.loc[frame["seed"].ne(seed), "cvar05_gap"].mean()
            for seed in sorted(frame["seed"].unique())
        ]
        leave_ticker = [
            frame.loc[frame["ticker"].ne(ticker), "cvar05_gap"].mean()
            for ticker in sorted(frame["ticker"].unique())
        ]
        absolute_total = float(np.abs(values).sum())
        record = {
            **dict(zip(group_keys, keys)),
            "n_contexts": int(len(frame)),
            "n_seeds": int(frame["seed"].nunique()),
            "n_tickers": int(frame["ticker"].nunique()),
            "mean_cvar05_gap": float(np.mean(values)),
            "median_cvar05_gap": float(np.median(values)),
            "cvar05_gap_std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "minimum_context_gap": float(np.min(values)),
            "maximum_context_gap": float(np.max(values)),
            "context_win_rate": float(np.mean(values > 0.0)),
            "seed_win_rate": float(np.mean(seed_means.to_numpy() > 0.0)),
            "ticker_win_rate": float(np.mean(ticker_means.to_numpy() > 0.0)),
            "minimum_leave_one_seed_mean": float(np.min(leave_seed)),
            "minimum_leave_one_ticker_mean": float(np.min(leave_ticker)),
            "largest_context_absolute_share": (
                float(np.max(np.abs(values)) / absolute_total)
                if absolute_total > 0.0
                else 0.0
            ),
        }
        for metric in (
            "mean_gain_gap",
            "error_rmse_gap",
            "transaction_cost_gap",
            "shortfall_probability_gap",
        ):
            if metric in frame:
                record[f"mean_{metric}"] = float(frame[metric].mean())
        rows.append(record)
    return pd.DataFrame(rows)


def _mechanism_summary(diagnostics, *, stage, n_prototypes):
    selected = diagnostics[diagnostics["split"].eq("analysis_train")].copy()
    columns = [
        "full_active_prototypes",
        "full_effective_prototypes",
        "full_max_prototype_share",
        "global_soft_effective_prototypes",
        "global_soft_max_prototype_share",
        "global_hard_effective_prototypes",
        "global_hard_active_prototypes",
        "global_hard_max_prototype_share",
        "global_episode_dominant_active_prototypes",
        "prototype_action_std",
        "prototype_action_pair_distance_mean",
        "prototype_drift_mean",
        "prototype_bank_distance_mean",
        "similarity_temperature",
    ]
    available = [column for column in columns if column in selected]
    contexts = (
        selected.groupby(["ticker", "seed", "model"], as_index=False)[available]
        .mean()
    )
    summary = contexts.groupby("model", as_index=False)[available].mean()
    contexts.insert(0, "n_prototypes", int(n_prototypes))
    contexts.insert(0, "stage", stage)
    summary.insert(0, "n_prototypes", int(n_prototypes))
    summary.insert(0, "stage", stage)
    return contexts, summary


def _convergence_summary(results, *, stage, n_prototypes):
    selected = results[results["split"].eq("analysis_train")].drop_duplicates(
        ["ticker", "seed", "model", "artifact_dir"]
    ).copy()
    selected["selected_fraction"] = (
        selected["selected_epoch"] + 1
    ) / selected["requested_epochs"].replace(0, np.nan)
    selected["selected_in_final_10pct"] = selected["selected_fraction"] >= 0.90
    selected["stage"] = stage
    selected["n_prototypes"] = int(n_prototypes)
    summary = (
        selected.groupby(["stage", "n_prototypes", "model"], as_index=False)
        .agg(
            n_fits=("model", "size"),
            completed_epochs_mean=("completed_epochs", "mean"),
            completed_epochs_max=("completed_epochs", "max"),
            early_stop_rate=("stopped_early", "mean"),
            selected_epoch_median=("selected_epoch", "median"),
            selected_final_10pct_rate=("selected_in_final_10pct", "mean"),
        )
    )
    return selected, summary


def _training_trace_summary(results, *, stage, n_prototypes):
    selected = results[results["split"].eq("analysis_train")].drop_duplicates(
        ["ticker", "seed", "model", "artifact_dir"]
    )
    rows = []
    for row in selected.itertuples(index=False):
        path = Path(row.artifact_dir) / "training_trace.csv"
        if not path.exists():
            continue
        trace = pd.read_csv(path)
        record = {
            "stage": stage,
            "n_prototypes": int(n_prototypes),
            "ticker": row.ticker,
            "seed": int(row.seed),
            "model": row.model,
            "epochs_recorded": int(len(trace)),
        }
        for group in ("prototype", "projection", "base"):
            column = f"optimization_{group}_gradient_norm"
            if column in trace:
                values = pd.to_numeric(trace[column], errors="coerce")
                record[f"{group}_gradient_norm_max"] = float(values.max())
                record[f"{group}_gradient_norm_fraction_above_one"] = float(
                    (values > 1.0).mean()
                )
                record[f"{group}_gradient_all_finite"] = bool(
                    np.isfinite(values.dropna()).all()
                )
        if "learning_rate" in trace and not trace.empty:
            record["final_learning_rate"] = float(trace["learning_rate"].iloc[-1])
        rows.append(record)
    contexts = pd.DataFrame(rows)
    if contexts.empty:
        return contexts, pd.DataFrame()
    numeric = [
        column
        for column in contexts.columns
        if column not in {"stage", "n_prototypes", "ticker", "seed", "model"}
        and pd.api.types.is_numeric_dtype(contexts[column])
    ]
    summary = contexts.groupby(
        ["stage", "n_prototypes", "model"], as_index=False
    )[numeric].mean()
    return contexts, summary


def _decision_audit(effects, mechanism):
    audit = effects.merge(
        mechanism,
        left_on=["stage", "n_prototypes", "candidate"],
        right_on=["stage", "n_prototypes", "model"],
        how="left",
        validate="many_to_one",
    )
    minimum_usage = np.maximum(3.0, 0.05 * audit["n_prototypes"])
    audit["performance_promising"] = (
        audit["mean_cvar05_gap"].gt(0.0)
        & audit["median_cvar05_gap"].gt(0.0)
        & audit["context_win_rate"].ge(0.60)
        & audit["largest_context_absolute_share"].le(0.50)
    )
    audit["performance_robust"] = (
        audit["mean_cvar05_gap"].gt(0.0)
        & audit["median_cvar05_gap"].gt(0.0)
        & audit["context_win_rate"].ge(2.0 / 3.0)
        & audit["minimum_leave_one_seed_mean"].ge(0.0)
        & audit["minimum_leave_one_ticker_mean"].ge(0.0)
    )
    audit["usage_repaired"] = (
        audit["global_soft_effective_prototypes"].ge(minimum_usage)
        & audit["global_hard_active_prototypes"].ge(minimum_usage)
        & audit["global_soft_max_prototype_share"].le(0.50)
    )
    audit["within_interpretability_tolerance"] = audit["mean_cvar05_gap"].ge(
        -0.001
    )
    audit["eligible_interpretable_finalist"] = (
        audit["performance_robust"]
        & audit["usage_repaired"]
        & audit["within_interpretability_tolerance"]
    )
    return audit.drop(columns=["model"], errors="ignore")


def summarize_v8(
    k100_results,
    k100_diagnostics,
    k50_results,
    k50_diagnostics,
    matched_results,
    matched_diagnostics,
    *,
    output_root=None,
):
    """Create the prespecified V8 analysis and decision tables."""
    stage_payloads = [
        (
            "real_k100",
            100,
            k100_results,
            k100_diagnostics,
            v8_k100_specs(),
        ),
        ("real_k50", 50, k50_results, k50_diagnostics, v8_k50_specs()),
        (
            "matched_k100",
            100,
            matched_results,
            matched_diagnostics,
            v8_matched_specs(),
        ),
    ]
    context_frames = []
    mechanism_context_frames = []
    mechanism_frames = []
    convergence_context_frames = []
    convergence_frames = []
    trace_context_frames = []
    trace_frames = []
    for stage, count, results, diagnostics, specs in stage_payloads:
        context_frames.append(
            _context_effects(results, specs, stage=stage, n_prototypes=count)
        )
        mechanism_context, mechanism = _mechanism_summary(
            diagnostics, stage=stage, n_prototypes=count
        )
        mechanism_context_frames.append(mechanism_context)
        mechanism_frames.append(mechanism)
        convergence_context, convergence = _convergence_summary(
            results, stage=stage, n_prototypes=count
        )
        convergence_context_frames.append(convergence_context)
        convergence_frames.append(convergence)
        trace_context, trace = _training_trace_summary(
            results, stage=stage, n_prototypes=count
        )
        trace_context_frames.append(trace_context)
        trace_frames.append(trace)

    contexts = pd.concat(context_frames, ignore_index=True, sort=False)
    effects = _effect_summary(contexts)
    mechanism_contexts = pd.concat(
        mechanism_context_frames, ignore_index=True, sort=False
    )
    mechanism = pd.concat(mechanism_frames, ignore_index=True, sort=False)
    convergence_contexts = pd.concat(
        convergence_context_frames, ignore_index=True, sort=False
    )
    convergence = pd.concat(convergence_frames, ignore_index=True, sort=False)
    trace_contexts = pd.concat(trace_context_frames, ignore_index=True, sort=False)
    trace_summary = pd.concat(trace_frames, ignore_index=True, sort=False)
    audit = _decision_audit(effects, mechanism)

    count_models = sorted(
        set(k100_results["model"]).intersection(set(k50_results["model"]))
        - {"vanilla"}
    )
    count_rows = []
    for model in count_models:
        left = k50_results[
            k50_results["split"].eq("analysis_train")
            & k50_results["model"].eq(model)
        ][["ticker", "seed", "gains_cvar05"]]
        right = k100_results[
            k100_results["split"].eq("analysis_train")
            & k100_results["model"].eq(model)
        ][["ticker", "seed", "gains_cvar05"]]
        paired = left.merge(
            right,
            on=["ticker", "seed"],
            suffixes=("_k50", "_k100"),
            validate="one_to_one",
        )
        for row in paired.itertuples(index=False):
            count_rows.append(
                {
                    "model": model,
                    "ticker": row.ticker,
                    "seed": int(row.seed),
                    "k50_minus_k100_cvar05": float(
                        row.gains_cvar05_k50 - row.gains_cvar05_k100
                    ),
                }
            )
    count_contexts = pd.DataFrame(count_rows)
    count_summary = (
        count_contexts.groupby("model", as_index=False)
        .agg(
            n_contexts=("k50_minus_k100_cvar05", "size"),
            mean_k50_minus_k100_cvar05=("k50_minus_k100_cvar05", "mean"),
            median_k50_minus_k100_cvar05=("k50_minus_k100_cvar05", "median"),
            k50_win_rate=(
                "k50_minus_k100_cvar05",
                lambda values: float(np.mean(values > 0.0)),
            ),
        )
        if not count_contexts.empty
        else pd.DataFrame()
    )

    tables = {
        "context_effects": contexts,
        "effect_summary": effects,
        "mechanism_contexts": mechanism_contexts,
        "mechanism_summary": mechanism,
        "convergence_contexts": convergence_contexts,
        "convergence_summary": convergence,
        "gradient_contexts": trace_contexts,
        "gradient_summary": trace_summary,
        "decision_audit": audit,
        "count_contexts": count_contexts,
        "count_summary": count_summary,
    }
    if output_root is not None:
        root = Path(output_root)
        root.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_csv(root / f"{name}.csv", index=False)
    return tables


def run_v8_analysis_inference(
    diagnostics,
    specs,
    *,
    output_root,
    repeats=2000,
    random_state=20260814,
):
    """Run development-only seed-aware moving-block intervals by baseline."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    groups = {}
    for candidate, baseline in _baseline_map(specs).items():
        groups.setdefault(baseline, []).append(candidate)
    summaries = []
    contexts = []
    leave_one_out = []
    for group_index, (baseline, candidates) in enumerate(sorted(groups.items())):
        result = seed_aware_paired_block_bootstrap(
            diagnostics,
            candidates=tuple(candidates),
            baseline=baseline,
            split="analysis_train",
            block_length=20,
            repeats=int(repeats),
            random_state=int(random_state) + group_index,
            output_root=output_root / f"baseline_{baseline}",
        )
        summaries.append(result["summary"])
        contexts.append(result["contexts"])
        leave_one_out.append(result["leave_one_out"])
    combined = {
        "summary": pd.concat(summaries, ignore_index=True, sort=False),
        "contexts": pd.concat(contexts, ignore_index=True, sort=False),
        "leave_one_out": pd.concat(leave_one_out, ignore_index=True, sort=False),
    }
    for name, frame in combined.items():
        frame.to_csv(output_root / f"combined_{name}.csv", index=False)
    return combined


def summarize_v8_synthetic(diagnostics, *, output_root=None):
    groups = {}
    for candidate, baseline in _baseline_map(v8_synthetic_specs()).items():
        groups.setdefault(baseline, []).append(candidate)
    context_frames = []
    aggregate_frames = []
    for baseline, candidates in sorted(groups.items()):
        result = summarize_synthetic_effects(
            diagnostics,
            candidates=tuple(candidates),
            baseline=baseline,
            split="test",
        )
        context_frames.append(result["contexts"])
        aggregate_frames.append(result["aggregate"])
    tables = {
        "contexts": pd.concat(context_frames, ignore_index=True, sort=False),
        "aggregate": pd.concat(aggregate_frames, ignore_index=True, sort=False),
    }
    if output_root is not None:
        root = Path(output_root)
        root.mkdir(parents=True, exist_ok=True)
        for name, frame in tables.items():
            frame.to_csv(root / f"synthetic_{name}.csv", index=False)
    return tables
