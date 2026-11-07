"""Version 7 convergence, collapse, and matched-control development study.

This module is deliberately analysis-only. It may use ``train``, ``val``, and
``analysis_train`` but never scores calibration or test outcomes. The selected
method and optimizer can therefore be frozen before the next confirmation.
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
    phase2_variant_specs,
    run_phase2_real_study,
)
from deephedging.paper_study_torch import (
    ALL_TICKERS,
    empirical_panel_readiness,
)


V7_SCHEMA = "moving_protohedge.development.v7"
V7_SEEDS = (4242, 9001)
V7_COUNT_TICKERS = ("SPY", "IWM")
V7_PROTOTYPE_COUNTS = (25, 50, 100, 200)
V7_MAX_EPOCHS = 250


V7_DEVELOPMENT_PROTOCOL = {
    "schema": V7_SCHEMA,
    "status": "post_confirmation_analysis_only_development",
    "purpose": (
        "Resolve convergence, isolate prototype movement from projection movement, "
        "and reduce prototype collapse before another held-out confirmation."
    ),
    "outcome_firewall": {
        "training": "pre-2016 train partition",
        "checkpoint_selection": "2016-2018 validation partition",
        "method_development": "2019-2021 analysis partition",
        "calibration": "not scored",
        "test": "not scored",
    },
    "data": {
        "target_tickers": list(ALL_TICKERS),
        "eligibility": (
            "OptionMetrics and CRSP RET/DlyRet through 2025-08-29 plus corrected "
            "fixed-contract v3 episodes"
        ),
        "automatic_expansion": True,
        "fallback": (
            "Run every eligible ticker and report exclusions; never substitute "
            "price-only returns."
        ),
    },
    "convergence": {
        "seeds": list(V7_SEEDS),
        "prototype_count": 100,
        "max_epochs": V7_MAX_EPOCHS,
        "learning_rate": 1e-3,
        "plateau_decay_factor": 0.5,
        "plateau_patience": 12,
        "minimum_learning_rate": 1e-5,
        "global_gradient_clip": 1.0,
        "early_stopping_patience": 35,
        "early_stopping_min_delta": 1e-5,
        "early_stopping_min_epoch": 60,
    },
    "core_models": [
        "proto_static",
        "moving_joint",
        "moving_strong_anchor",
        "moving_manifold",
        "moving_strong_usage_1e4",
        "moving_strong_usage_1e3",
    ],
    "collapse_screen": {
        "prototype_counts": list(V7_PROTOTYPE_COUNTS),
        "tickers": list(V7_COUNT_TICKERS),
        "seeds": list(V7_SEEDS),
        "usage_balance_weights": [0.0, 1e-4, 1e-3],
        "primary_usage_penalty": (
            "KL divergence between aggregate prototype responsibility and uniform usage"
        ),
    },
    "matched_control": {
        "common_start": "selected converged K=100 static checkpoint",
        "continuation_epochs": 100,
        "continuation_learning_rate": 2.5e-4,
        "models": [
            "matched_static_adaptive_projection",
            "matched_moving_adaptive_projection",
            "matched_static_frozen_projection",
            "matched_moving_frozen_projection",
        ],
        "contrast_adaptive": (
            "matched_moving_adaptive_projection - matched_static_adaptive_projection"
        ),
        "contrast_frozen": (
            "matched_moving_frozen_projection - matched_static_frozen_projection"
        ),
    },
    "development_selection_rules": {
        "performance_tolerance": 0.001,
        "usage_candidate": (
            "A usage-balanced candidate must be within 0.001 analysis CVaR5 of "
            "moving_strong_anchor and improve effective prototype usage."
        ),
        "prototype_count": (
            "Choose the smallest K within 0.001 analysis CVaR5 of the best K, "
            "subject to no material deterioration in seed stability."
        ),
        "convergence": (
            "Do not freeze a final schedule if more than 20% of fits select within "
            "the final 10% of the epoch budget."
        ),
        "matched_control": (
            "Interpret movement as independently useful only if the frozen-projection "
            "paired contrast is positive without one context dominating it."
        ),
    },
    "ideal_result": [
        "validation-selected checkpoints no longer accumulate at the epoch cap",
        "anchored movement improves analysis CVaR5 across assets and seeds",
        "usage balancing materially increases effective prototypes for <=0.001 CVaR5 cost",
        "K=25 or K=50 matches K=100, yielding a simpler interpretable model",
        "matched prototype movement remains helpful with a converged frozen projection",
    ],
    "next_after_v7": (
        "Freeze one method, K, and optimizer; then run rolling origins, 10-12 seeds, "
        "newly eligible assets, synthetic mechanism experiments, and one untouched "
        "confirmation."
    ),
}


CONVERGENCE_TRAINING = {
    "lr": 1e-3,
    "clipvalue": 1.0,
    "global_clipnorm": 1.0,
    "lr_decay_factor": 0.5,
    "lr_decay_patience": 12,
    "lr_min": 1e-5,
    "scheduler_monitor": "val",
    "early_stopping_patience": 35,
    "early_stopping_min_delta": 1e-5,
    "early_stopping_min_epoch": 60,
}


CONTINUATION_TRAINING = {
    "lr": 2.5e-4,
    "clipvalue": 1.0,
    "global_clipnorm": 1.0,
    "lr_decay_factor": 0.5,
    "lr_decay_patience": 8,
    "lr_min": 1e-5,
    "scheduler_monitor": "val",
    "early_stopping_patience": 25,
    "early_stopping_min_delta": 1e-5,
    "early_stopping_min_epoch": 10,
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


def v7_protocol_sha256(protocol=None):
    payload = copy.deepcopy(protocol or V7_DEVELOPMENT_PROTOCOL)
    payload.pop("protocol_sha256", None)
    serialized = json.dumps(
        _jsonable(payload), sort_keys=True, separators=(",", ":")
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def freeze_v7_protocol(output_root, protocol=None):
    """Persist the analysis-only v7 plan before running its development grid."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(protocol or V7_DEVELOPMENT_PROTOCOL)
    payload.pop("protocol_sha256", None)
    if payload.get("schema") != V7_SCHEMA:
        raise ValueError("Unknown v7 development protocol schema")
    payload["protocol_sha256"] = v7_protocol_sha256(payload)
    path = output_root / "frozen_v7_development_protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != payload:
            raise ValueError(
                "The v7 development protocol changed. Use a new output root."
            )
    else:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(path)
    return payload, path


def eligible_v7_tickers(repo_root=None):
    readiness = empirical_panel_readiness(repo_root, tickers=ALL_TICKERS)
    return tuple(readiness.loc[readiness["eligible"], "ticker"].tolist())


def _merge_training(spec, overrides):
    result = copy.deepcopy(spec)
    result.setdefault("training", {}).update(copy.deepcopy(overrides))
    return result


def v7_core_specs():
    """Convergence and usage-balance candidates at K=100."""
    base = {
        spec["name"]: spec
        for spec in phase2_variant_specs(
            [
                "proto_static",
                "moving_joint",
                "moving_strong_anchor",
            ]
        )
    }
    manifold = {
        "name": "moving_manifold",
        "description": "Local-convex-hull moving prototypes under the v7 optimizer",
        "baseline": "proto_static",
        "model": {
            "proto_variant": "manifold",
            "learn_prototypes": True,
            "projection_mode": "learned",
            "anchor_neighbor_count": 64,
            "anchor_temperature": 1.0,
            "anchor_initial_logit_gap": 8.0,
        },
        "training": {},
    }
    usage_1e4 = copy.deepcopy(base["moving_strong_anchor"])
    usage_1e4.update(
        {
            "name": "moving_strong_usage_1e4",
            "description": "Strong anchoring plus 1e-4 aggregate usage-balance penalty",
        }
    )
    usage_1e4["training"]["similarity_usage_balance_weight"] = 1e-4
    usage_1e3 = copy.deepcopy(base["moving_strong_anchor"])
    usage_1e3.update(
        {
            "name": "moving_strong_usage_1e3",
            "description": "Strong anchoring plus 1e-3 aggregate usage-balance penalty",
        }
    )
    usage_1e3["training"]["similarity_usage_balance_weight"] = 1e-3
    specs = [
        base["proto_static"],
        base["moving_joint"],
        base["moving_strong_anchor"],
        manifold,
        usage_1e4,
        usage_1e3,
    ]
    return [_merge_training(spec, CONVERGENCE_TRAINING) for spec in specs]


def v7_count_specs():
    """Static, anchored, and usage-balanced models for the K screen."""
    lookup = {spec["name"]: spec for spec in v7_core_specs()}
    return [
        copy.deepcopy(lookup["proto_static"]),
        copy.deepcopy(lookup["moving_strong_anchor"]),
        copy.deepcopy(lookup["moving_strong_usage_1e3"]),
    ]


def v7_matched_specs():
    """Four continuations cloned from the same selected static checkpoint."""
    standard_static = {
        "model": {
            "proto_variant": "standard",
            "learn_prototypes": False,
            "projection_mode": "learned",
        },
        "training": copy.deepcopy(CONTINUATION_TRAINING),
        "initialize_from": "proto_static",
    }
    standard_moving = {
        "model": {
            "proto_variant": "standard",
            "learn_prototypes": True,
            "projection_mode": "learned",
        },
        "training": {
            **copy.deepcopy(CONTINUATION_TRAINING),
            "proto_anchor_weight": 1e-3,
            "proto_diversity_weight": 1e-3,
            "proto_l2_weight": 1e-4,
            "prototype_lr_scale": 0.25,
        },
        "initialize_from": "proto_static",
    }
    return [
        {
            **copy.deepcopy(standard_static),
            "name": "matched_static_adaptive_projection",
            "description": "Static continuation with projection and actions adaptive",
        },
        {
            **copy.deepcopy(standard_moving),
            "name": "matched_moving_adaptive_projection",
            "description": "Add anchored prototype movement with projection adaptive",
            "baseline": "matched_static_adaptive_projection",
        },
        {
            **copy.deepcopy(standard_static),
            "name": "matched_static_frozen_projection",
            "description": "Static continuation with converged projection frozen",
            "training": {
                **copy.deepcopy(standard_static["training"]),
                "projection_freeze_epoch": 0,
            },
        },
        {
            **copy.deepcopy(standard_moving),
            "name": "matched_moving_frozen_projection",
            "description": "Add anchored movement while converged projection stays frozen",
            "baseline": "matched_static_frozen_projection",
            "training": {
                **copy.deepcopy(standard_moving["training"]),
                "projection_freeze_epoch": 0,
            },
        },
    ]


def run_v7_core(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_v7/core_k100",
    tickers=None,
):
    repo_root = find_repo_root(repo_root)
    tickers = tuple(tickers or eligible_v7_tickers(repo_root))
    if not tickers:
        raise ValueError("No ticker passes the corrected total-return data gate")
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root,
        tickers=tickers,
        seeds=V7_SEEDS,
        variants=v7_core_specs(),
        epochs=V7_MAX_EPOCHS,
        batch_size=64,
        n_prototypes=100,
        n_steps=20,
        include_vanilla=False,
        score_splits=("val", "analysis_train"),
        diagnostic_splits=("analysis_train",),
    )


def run_v7_count_screen(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_v7/count_screen",
    tickers=None,
    counts=(25, 50, 200),
):
    repo_root = find_repo_root(repo_root)
    eligible = set(eligible_v7_tickers(repo_root))
    requested = tuple(tickers or V7_COUNT_TICKERS)
    tickers = tuple(ticker for ticker in requested if ticker in eligible)
    if not tickers:
        raise ValueError("None of the prototype-count screen tickers is eligible")
    root = Path(output_root)
    if not root.is_absolute():
        root = repo_root / root
    result_frames = []
    diagnostic_frames = []
    for count_value in counts:
        count = int(count_value)
        if count == 100:
            raise ValueError("K=100 comes from the v7 core run; do not retrain it here")
        results, diagnostics = run_phase2_real_study(
            repo_root=repo_root,
            output_root=root / f"k_{count}",
            tickers=tickers,
            seeds=V7_SEEDS,
            variants=v7_count_specs(),
            epochs=V7_MAX_EPOCHS,
            batch_size=64,
            n_prototypes=count,
            n_steps=20,
            include_vanilla=False,
            score_splits=("val", "analysis_train"),
            diagnostic_splits=("analysis_train",),
        )
        results = results.copy()
        diagnostics = diagnostics.copy()
        results["n_prototypes_study"] = count
        diagnostics["n_prototypes_study"] = count
        result_frames.append(results)
        diagnostic_frames.append(diagnostics)
    combined_results = pd.concat(result_frames, ignore_index=True, sort=False)
    combined_diagnostics = pd.concat(
        diagnostic_frames, ignore_index=True, sort=False
    )
    root.mkdir(parents=True, exist_ok=True)
    combined_results.to_csv(root / "count_screen_results.csv", index=False)
    combined_diagnostics.to_csv(root / "count_screen_diagnostics.csv", index=False)
    return combined_results, combined_diagnostics


def run_v7_matched_controls(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/moving_prototypes_v7/matched_controls",
    source_root=".deephedging_real_runs/moving_prototypes_v7/core_k100",
    tickers=None,
):
    repo_root = find_repo_root(repo_root)
    eligible = set(eligible_v7_tickers(repo_root))
    requested = tuple(tickers or V7_COUNT_TICKERS)
    tickers = tuple(ticker for ticker in requested if ticker in eligible)
    if not tickers:
        raise ValueError("None of the matched-control tickers is eligible")
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root,
        tickers=tickers,
        seeds=V7_SEEDS,
        variants=v7_matched_specs(),
        epochs=100,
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


def _analysis_context_table(results, baseline, candidates):
    selected = results[results["split"].eq("analysis_train")].copy()
    pivot = selected.pivot(
        index=["ticker", "seed"], columns="model", values="gains_cvar05"
    )
    rows = []
    for candidate in candidates:
        if candidate not in pivot or baseline not in pivot:
            continue
        gap = pivot[candidate] - pivot[baseline]
        rows.extend(
            {
                "candidate": candidate,
                "baseline": baseline,
                "ticker": ticker,
                "seed": int(seed),
                "analysis_cvar05_gap": float(value),
            }
            for (ticker, seed), value in gap.items()
        )
    return pd.DataFrame(rows)


def summarize_v7(
    core_results,
    core_diagnostics,
    count_results,
    count_diagnostics,
    matched_results,
    matched_diagnostics,
    *,
    output_root=None,
):
    """Produce analysis-only tables used to freeze the next paper run."""
    core_analysis = core_results[core_results["split"].eq("analysis_train")].copy()
    core_models = [
        "moving_joint",
        "moving_strong_anchor",
        "moving_manifold",
        "moving_strong_usage_1e4",
        "moving_strong_usage_1e3",
    ]
    context_effects = _analysis_context_table(
        core_results, "proto_static", core_models
    )
    core_effects = (
        context_effects.groupby(["candidate", "baseline"], as_index=False)
        .agg(
            n_contexts=("analysis_cvar05_gap", "size"),
            mean_cvar05_gap=("analysis_cvar05_gap", "mean"),
            median_cvar05_gap=("analysis_cvar05_gap", "median"),
            cvar05_gap_std=("analysis_cvar05_gap", "std"),
            context_win_rate=(
                "analysis_cvar05_gap", lambda values: float(np.mean(values > 0.0))
            ),
        )
    )

    mechanism_columns = [
        "full_active_prototypes",
        "full_effective_prototypes",
        "full_max_prototype_share",
        "full_usage_hhi",
        "prototype_drift_mean",
        "prototype_bank_distance_mean",
    ]
    available = [column for column in mechanism_columns if column in core_diagnostics]
    core_mechanism = (
        core_diagnostics.groupby(["ticker", "seed", "model"], as_index=False)[
            available
        ]
        .mean()
        .groupby("model", as_index=False)[available]
        .mean()
    )

    convergence = core_analysis.drop_duplicates(
        ["ticker", "seed", "model", "artifact_dir"]
    ).copy()
    convergence["selected_fraction"] = (
        convergence["selected_epoch"] + 1
    ) / convergence["requested_epochs"].replace(0, np.nan)
    convergence["selected_in_final_10pct"] = convergence["selected_fraction"] >= 0.90
    convergence_summary = (
        convergence.groupby("model", as_index=False)
        .agg(
            n_fits=("model", "size"),
            requested_epochs=("requested_epochs", "max"),
            completed_epochs_mean=("completed_epochs", "mean"),
            early_stop_rate=("stopped_early", "mean"),
            selected_epoch_median=("selected_epoch", "median"),
            selected_final_10pct_rate=("selected_in_final_10pct", "mean"),
        )
    )

    count_core_models = {
        "proto_static",
        "moving_strong_anchor",
        "moving_strong_usage_1e3",
    }
    count_context_tickers = set(count_results["ticker"].unique())
    count_context_seeds = set(count_results["seed"].unique())
    core_k100_results = core_results[
        core_results["model"].isin(count_core_models)
        & core_results["ticker"].isin(count_context_tickers)
        & core_results["seed"].isin(count_context_seeds)
    ].copy()
    core_k100_results["n_prototypes_study"] = 100
    all_count_results = pd.concat(
        [count_results, core_k100_results], ignore_index=True, sort=False
    )
    count_summary = (
        all_count_results[all_count_results["split"].eq("analysis_train")]
        .groupby(["n_prototypes_study", "model"], as_index=False)
        .agg(
            n_contexts=("run_key", "size"),
            analysis_cvar05=("gains_cvar05", "mean"),
            analysis_mean_gain=("gains_mean", "mean"),
            analysis_error_rmse=("premium_adjusted_hedging_error_rmse", "mean"),
        )
    )
    core_k100_diagnostics = core_diagnostics[
        core_diagnostics["model"].isin(count_core_models)
        & core_diagnostics["ticker"].isin(count_context_tickers)
        & core_diagnostics["seed"].isin(count_context_seeds)
    ].copy()
    core_k100_diagnostics["n_prototypes_study"] = 100
    all_count_diagnostics = pd.concat(
        [count_diagnostics, core_k100_diagnostics], ignore_index=True, sort=False
    )
    count_mechanism = (
        all_count_diagnostics.groupby(
            ["n_prototypes_study", "model"], as_index=False
        )
        .agg(
            effective_prototypes=("full_effective_prototypes", "mean"),
            max_prototype_share=("full_max_prototype_share", "mean"),
            active_prototypes=("full_active_prototypes", "mean"),
        )
    )
    count_summary = count_summary.merge(
        count_mechanism,
        on=["n_prototypes_study", "model"],
        how="left",
        validate="one_to_one",
    )

    matched_effects = pd.concat(
        [
            _analysis_context_table(
                matched_results,
                "matched_static_adaptive_projection",
                ["matched_moving_adaptive_projection"],
            ),
            _analysis_context_table(
                matched_results,
                "matched_static_frozen_projection",
                ["matched_moving_frozen_projection"],
            ),
        ],
        ignore_index=True,
    )
    matched_summary = (
        matched_effects.groupby(["candidate", "baseline"], as_index=False)
        .agg(
            n_contexts=("analysis_cvar05_gap", "size"),
            mean_cvar05_gap=("analysis_cvar05_gap", "mean"),
            median_cvar05_gap=("analysis_cvar05_gap", "median"),
            context_win_rate=(
                "analysis_cvar05_gap", lambda values: float(np.mean(values > 0.0))
            ),
            minimum_context_gap=("analysis_cvar05_gap", "min"),
            maximum_context_gap=("analysis_cvar05_gap", "max"),
        )
    )

    result = {
        "core_context_effects": context_effects,
        "core_effects": core_effects,
        "core_mechanism": core_mechanism,
        "convergence": convergence,
        "convergence_summary": convergence_summary,
        "count_summary": count_summary,
        "matched_context_effects": matched_effects,
        "matched_summary": matched_summary,
    }
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        for name, frame in result.items():
            frame.to_csv(output_root / f"{name}.csv", index=False)
    return result
