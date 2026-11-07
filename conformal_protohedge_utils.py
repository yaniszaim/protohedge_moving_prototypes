"""Leakage-safe diagnostics and uncertainty utilities for the method study."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from deephedging.panel_data_pipeline import episode_metadata


def _np(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def find_repo_root(start=None):
    start = Path.cwd() if start is None else Path(start)
    for candidate in (start.expanduser().resolve(), *start.expanduser().resolve().parents):
        if (candidate / "run_train_torch.py").exists() and (candidate / "Data").exists():
            return candidate
    raise FileNotFoundError("Could not locate the ProtoHedge repository root")


def episode_metadata_from_features(path, n_steps=20, max_gap_days=4):
    """Compatibility name for authoritative corrected episode metadata."""
    if Path(path).suffix.lower() != ".npz":
        raise ValueError("Pass a corrected .npz episode file, not a legacy feature CSV")
    metadata = episode_metadata(path)
    spans = metadata["source_end_row"] - metadata["source_start_row"]
    if not spans.eq(int(n_steps)).all():
        raise ValueError("Requested n_steps does not match the episode dataset")
    return metadata


def chronological_embargo_splits(metadata, fractions=None, embargo=19):
    """Create ordered partitions with purged episode boundaries."""
    metadata = metadata.sort_values(["start_date", "episode_index"]).reset_index(drop=True)
    fractions = fractions or {
        "train": 0.50,
        "val": 0.10,
        "analysis_train": 0.10,
        "calibration": 0.15,
        "test": 0.15,
    }
    names = ["train", "val", "analysis_train", "calibration", "test"]
    if list(fractions) != names:
        raise ValueError(f"Split order must be {names}")
    if not math.isclose(sum(map(float, fractions.values())), 1.0, abs_tol=1e-10):
        raise ValueError("Split fractions must sum to one")
    purge = int(embargo)
    usable = len(metadata) - purge * (len(names) - 1)
    if usable < len(names):
        raise ValueError("Too few episodes after boundary purging")
    counts = {
        name: int(np.floor(usable * float(fractions[name]))) for name in names[:-1]
    }
    counts[names[-1]] = usable - sum(counts.values())
    splits = {}
    cursor = 0
    for position, name in enumerate(names):
        stop = cursor + counts[name]
        splits[name] = metadata.iloc[cursor:stop]["episode_index"].to_numpy(np.int64)
        cursor = stop + (purge if position < len(names) - 1 else 0)
    validate_embargo_splits(metadata, splits)
    return splits


def chronological_date_splits(metadata, split_start_dates):
    """Create fixed calendar splits and purge episodes crossing boundaries."""
    names = ["train", "val", "analysis_train", "calibration", "test"]
    if list(split_start_dates) != names[1:]:
        raise ValueError(f"split_start_dates must define {names[1:]} in order")
    starts = {name: pd.Timestamp(value) for name, value in split_start_dates.items()}
    if list(starts.values()) != sorted(starts.values()):
        raise ValueError("Calendar split dates must be strictly chronological")
    frame = metadata.copy()
    frame["start_date"] = pd.to_datetime(frame["start_date"])
    frame["end_date"] = pd.to_datetime(frame["end_date"])
    boundaries = [starts[name] for name in names[1:]]
    conditions = {
        "train": frame["end_date"] < boundaries[0],
        "val": (frame["start_date"] >= boundaries[0])
        & (frame["end_date"] < boundaries[1]),
        "analysis_train": (frame["start_date"] >= boundaries[1])
        & (frame["end_date"] < boundaries[2]),
        "calibration": (frame["start_date"] >= boundaries[2])
        & (frame["end_date"] < boundaries[3]),
        "test": frame["start_date"] >= boundaries[3],
    }
    splits = {
        name: frame.loc[conditions[name], "episode_index"].to_numpy(dtype=np.int64)
        for name in names
    }
    validate_embargo_splits(frame, splits)
    return splits


def validate_embargo_splits(metadata, splits):
    indexed = metadata.set_index("episode_index")
    prior_end = None
    used = set()
    for name in ("train", "val", "analysis_train", "calibration", "test"):
        indices = np.asarray(splits[name], dtype=np.int64)
        if len(indices) == 0:
            raise ValueError(f"Split {name} is empty")
        if used.intersection(indices.tolist()):
            raise ValueError(f"Split {name} reuses episode indices")
        used.update(indices.tolist())
        starts = pd.to_datetime(indexed.loc[indices, "start_date"])
        ends = pd.to_datetime(indexed.loc[indices, "end_date"])
        if not starts.is_monotonic_increasing:
            raise ValueError(f"Split {name} is not chronological")
        if prior_end is not None and starts.min() <= prior_end:
            raise ValueError(f"Underlying dates overlap before split {name}")
        prior_end = ends.max()
    return True


def split_manifest(metadata, splits):
    frame = metadata.copy()
    frame["split"] = "purged"
    for name, indices in splits.items():
        frame.loc[frame["episode_index"].isin(indices), "split"] = name
    return frame


def nonoverlapping_episode_indices(metadata, indices):
    subset = metadata[metadata["episode_index"].isin(np.asarray(indices, dtype=np.int64))]
    subset = subset.sort_values(["start_date", "end_date"])
    selected = []
    prior_end = None
    for row in subset.itertuples(index=False):
        start, end = pd.Timestamp(row.start_date), pd.Timestamp(row.end_date)
        if prior_end is None or start > prior_end:
            selected.append(int(row.episode_index))
            prior_end = end
    return np.asarray(selected, dtype=np.int64)


def conformal_quantile(scores, alpha, weights=None, test_weight=1.0):
    """Finite-sample split-conformal quantile, optionally recency weighted."""
    scores = np.asarray(scores, dtype=float).reshape(-1)
    finite = np.isfinite(scores)
    scores = scores[finite]
    if len(scores) == 0:
        raise ValueError("Cannot calibrate without finite scores")
    alpha = float(alpha)
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1)")
    if weights is None:
        rank = int(math.ceil((len(scores) + 1) * (1.0 - alpha)))
        return float("inf") if rank > len(scores) else float(np.partition(scores, rank - 1)[rank - 1])
    weights = np.asarray(weights, dtype=float).reshape(-1)[finite]
    if len(weights) != len(scores) or np.any(weights < 0.0) or not np.isfinite(weights).all():
        raise ValueError("Conformal weights must be aligned, finite, and non-negative")
    order = np.argsort(scores)
    denominator = weights.sum() + float(test_weight)
    cumulative = np.cumsum(weights[order]) / denominator
    hit = np.flatnonzero(cumulative >= 1.0 - alpha)
    return float(scores[order][hit[0]]) if len(hit) else float("inf")


def effective_sample_size(weights):
    weights = np.asarray(weights, dtype=float)
    denominator = np.square(weights).sum()
    return float(np.square(weights.sum()) / denominator) if denominator > 0.0 else 0.0


def online_residual_conformal(
    calibration_scores,
    test_predictions,
    test_outcomes,
    *,
    alpha=0.10,
    method="fixed",
    rolling_window=250,
    decay=0.99,
):
    """Sequential intervals; adaptive modes update only after each outcome arrives."""
    calibration_scores = np.asarray(calibration_scores, dtype=float).reshape(-1)
    predictions = np.asarray(test_predictions, dtype=float).reshape(-1)
    outcomes = np.asarray(test_outcomes, dtype=float).reshape(-1)
    if len(predictions) != len(outcomes):
        raise ValueError("Predictions and outcomes must have equal length")
    history = list(calibration_scores)
    rows = []
    for index, (prediction, outcome) in enumerate(zip(predictions, outcomes)):
        if method == "fixed":
            active, weights = calibration_scores, None
        elif method == "rolling":
            active, weights = np.asarray(history[-int(rolling_window) :]), None
        elif method in {"decay", "exponential"}:
            active = np.asarray(history)
            ages = np.arange(len(active) - 1, -1, -1, dtype=float)
            weights = np.power(float(decay), ages)
        else:
            raise ValueError("method must be fixed, rolling, or decay")
        qhat = conformal_quantile(active, alpha, weights=weights)
        lower, upper = prediction - qhat, prediction + qhat
        rows.append(
            {
                "sequence_index": index,
                "method": method,
                "alpha": float(alpha),
                "prediction": prediction,
                "outcome": outcome,
                "lower": lower,
                "upper": upper,
                "width": upper - lower,
                "covered": bool(lower <= outcome <= upper),
                "qhat": qhat,
                "effective_sample_size": effective_sample_size(weights)
                if weights is not None
                else float(len(active)),
            }
        )
        if method != "fixed":
            history.append(abs(outcome - prediction))
    return pd.DataFrame(rows)


def _summary_columns(values, prefix):
    values = np.asarray(values, dtype=float)
    return {
        f"{prefix}_mean": values.mean(axis=1),
        f"{prefix}_max": values.max(axis=1),
        f"{prefix}_p95": np.quantile(values, 0.95, axis=1),
    }


def _path_regime_features(world):
    spot = np.asarray(world.details.spot_all, dtype=float)
    if "total_return" in world.details:
        simple_returns = np.asarray(world.details.total_return, dtype=float)
        log_returns = np.log1p(np.maximum(simple_returns, -1.0 + 1e-12))
        wealth = np.concatenate(
            [
                np.ones((len(simple_returns), 1), dtype=float),
                np.cumprod(1.0 + simple_returns, axis=1),
            ],
            axis=1,
        )
    else:
        log_returns = np.diff(np.log(np.maximum(spot, 1e-12)), axis=1)
        wealth = spot / np.maximum(spot[:, :1], 1e-12)
    running_peak = np.maximum.accumulate(wealth, axis=1)
    return {
        "terminal_return": wealth[:, -1] - 1.0,
        "realized_vol": log_returns.std(axis=1),
        "max_drawdown": (wealth / np.maximum(running_peak, 1e-12) - 1.0).min(axis=1),
        "average_ivol": np.asarray(world.details.ivol, dtype=float).mean(axis=1),
    }


def episode_diagnostics(
    *,
    gym,
    world,
    result,
    model,
    split,
    seed,
    ticker=None,
    scenario=None,
    episode_indices=None,
    episode_metadata=None,
    prototype_payload=None,
    prefix_steps=5,
):
    """Return one auditable diagnostic row per evaluated episode."""
    gains = _np(result["gains"]).reshape(-1).astype(float)
    actions = _np(result["actions"]).astype(float)
    deltas = _np(result["deltas"]).astype(float)
    n = len(gains)
    indices = np.arange(n, dtype=np.int64) if episode_indices is None else np.asarray(episode_indices, dtype=np.int64)
    if len(indices) != n:
        raise ValueError("episode_indices do not align with evaluation rows")
    rows = {
        "model": np.repeat(str(model), n),
        "split": np.repeat(str(split), n),
        "seed": np.repeat(int(seed), n),
        "episode_index": indices,
        "gains": gains,
        "loss": -gains,
        "shortfall_zero": gains < 0.0,
        "payoff": _np(result["payoff"]).reshape(-1),
        "pnl": _np(result["pnl"]).reshape(-1),
        "cost": _np(result["cost"]).reshape(-1),
        "action_abs_mean": np.abs(actions).mean(axis=(1, 2)),
        "action_abs_max": np.abs(actions).max(axis=(1, 2)),
        "delta_abs_mean": np.abs(deltas).mean(axis=(1, 2)),
        "delta_abs_max": np.abs(deltas).max(axis=(1, 2)),
        **_path_regime_features(world),
    }
    rows["gross_hedging_error"] = rows["payoff"] + rows["pnl"]
    rows["premium_adjusted_hedging_error"] = (
        rows["gross_hedging_error"]
        if bool(getattr(world, "include_premium", False))
        else np.full(n, np.nan)
    )
    if ticker is not None:
        rows["ticker"] = np.repeat(str(ticker), n)
    if scenario is not None:
        rows["scenario"] = np.repeat(str(scenario), n)
    market = world.data.market
    upper_trade, lower_trade = _np(market.ubnd_a), _np(market.lbnd_a)
    trade_scale = np.maximum(upper_trade - lower_trade, 1e-8)
    at_exact_trade_bound = (
        np.abs(actions - upper_trade) <= 1e-4 * trade_scale
    ) | (
        np.abs(actions - lower_trade) <= 1e-4 * trade_scale
    )
    at_trade_bound = (
        np.abs(actions - upper_trade) <= 0.05 * trade_scale
    ) | (
        np.abs(actions - lower_trade) <= 0.05 * trade_scale
    )
    action_capacity = np.where(
        actions >= 0.0,
        np.maximum(upper_trade, 1e-8),
        np.maximum(-lower_trade, 1e-8),
    )
    rows["trade_bound_occupancy"] = at_trade_bound.mean(axis=(1, 2))
    rows["path_touches_trade_bound"] = at_trade_bound.any(axis=(1, 2))
    rows["exact_trade_bound_occupancy"] = at_exact_trade_bound.mean(axis=(1, 2))
    rows["trade_bound_utilization"] = np.clip(
        np.abs(actions) / action_capacity, 0.0, 1.0
    ).mean(axis=(1, 2))
    if "ubnd_delta" in market:
        upper, lower = _np(market.ubnd_delta), _np(market.lbnd_delta)
        at_bound = np.isclose(deltas, upper, atol=1e-4) | np.isclose(deltas, lower, atol=1e-4)
        rows["bound_occupancy"] = at_bound.mean(axis=(1, 2))
        rows["path_touches_bound"] = at_bound.any(axis=(1, 2))
        rows["position_bound_occupancy"] = rows["bound_occupancy"]
        rows["path_touches_position_bound"] = rows["path_touches_bound"]

    features = _np(result["agent_features"]).astype(np.float32) if "agent_features" in result else None
    if features is not None:
        for column in range(features.shape[-1]):
            rows[f"initial_state_feature_{column}"] = features[:, 0, column]
    agent = gym.agent
    if features is not None and hasattr(agent, "compute_similarity"):
        with torch.no_grad():
            similarities_t, distances_t = agent.compute_similarity(
                torch.as_tensor(features), return_distances=True
            )
        similarities, distances = _np(similarities_t), _np(distances_t)
        minimum = distances.min(axis=2)
        entropy = -np.sum(similarities * np.log(np.clip(similarities, 1e-12, 1.0)), axis=2)
        sorted_weights = np.sort(similarities, axis=2)
        margin = (
            sorted_weights[:, :, -1] - sorted_weights[:, :, -2]
            if similarities.shape[2] > 1
            else np.ones_like(minimum)
        )
        assignments = similarities.argmax(axis=2)
        responsibility_usage = similarities.mean(axis=1)
        usage_hhi = np.square(responsibility_usage).sum(axis=1)
        usage_max = responsibility_usage.max(axis=1)
        dominant = responsibility_usage.argmax(axis=1).astype(np.int64)
        hard_usage_hhi = np.empty(n, dtype=float)
        hard_dominant = np.empty(n, dtype=np.int64)
        for path_index, path_assignments in enumerate(assignments):
            counts = np.bincount(
                path_assignments, minlength=similarities.shape[2]
            ).astype(float)
            frequencies = counts / max(float(counts.sum()), 1.0)
            hard_usage_hhi[path_index] = np.square(frequencies).sum()
            hard_dominant[path_index] = int(np.argmax(counts))
        global_soft_usage = similarities.mean(axis=(0, 1))
        global_soft_hhi = float(np.square(global_soft_usage).sum())
        global_hard_counts = np.bincount(
            assignments.reshape(-1), minlength=similarities.shape[2]
        ).astype(float)
        global_hard_usage = global_hard_counts / max(
            float(global_hard_counts.sum()), 1.0
        )
        global_hard_hhi = float(np.square(global_hard_usage).sum())
        episode_dominant_counts = np.bincount(
            dominant, minlength=similarities.shape[2]
        )
        hard_episode_dominant_counts = np.bincount(
            hard_dominant, minlength=similarities.shape[2]
        )
        prototype_actions = _np(agent.prototype_actions)
        if len(prototype_actions) >= 2:
            action_distances = np.linalg.norm(
                prototype_actions[:, None, :] - prototype_actions[None, :, :],
                axis=-1,
            )
            action_triangle = action_distances[
                np.triu_indices(len(prototype_actions), k=1)
            ]
            prototype_action_pair_distance_mean = float(action_triangle.mean())
        else:
            prototype_action_pair_distance_mean = 0.0
        mean_action = np.einsum("ntk,ka->nta", similarities, prototype_actions)
        second = np.einsum("ntk,ka->nta", similarities, np.square(prototype_actions))
        disagreement = np.sqrt(np.maximum(second - np.square(mean_action), 0.0).sum(axis=2))
        prefix = max(1, min(int(prefix_steps), features.shape[1]))
        rows.update(
            {
                "initial_proto_min_distance": minimum[:, 0],
                "initial_weight_entropy": entropy[:, 0],
                "initial_top2_margin": margin[:, 0],
                "initial_action_disagreement": disagreement[:, 0],
                **_summary_columns(minimum, "full_proto_min_distance"),
                **_summary_columns(entropy, "full_weight_entropy"),
                **_summary_columns(margin, "full_top2_margin"),
                **_summary_columns(disagreement, "full_action_disagreement"),
                **_summary_columns(minimum[:, :prefix], "prefix_proto_min_distance"),
                **_summary_columns(entropy[:, :prefix], "prefix_weight_entropy"),
                "full_prototype_switch_rate": (
                    (assignments[:, 1:] != assignments[:, :-1]).mean(axis=1)
                    if assignments.shape[1] > 1
                    else np.zeros(n)
                ),
                "full_active_prototypes": np.asarray(
                    [len(np.unique(path)) for path in assignments], dtype=np.int64
                ),
                "initial_prototype": assignments[:, 0],
                "dominant_prototype": dominant,
                "full_usage_hhi": usage_hhi,
                "full_effective_prototypes": 1.0 / np.maximum(usage_hhi, 1e-12),
                "full_max_prototype_share": usage_max,
                "hard_dominant_prototype": hard_dominant,
                "full_hard_assignment_usage_hhi": hard_usage_hhi,
                "global_soft_effective_prototypes": np.repeat(
                    1.0 / max(global_soft_hhi, 1e-12), n
                ),
                "global_soft_max_prototype_share": np.repeat(
                    float(global_soft_usage.max()), n
                ),
                "global_hard_effective_prototypes": np.repeat(
                    1.0 / max(global_hard_hhi, 1e-12), n
                ),
                "global_hard_active_prototypes": np.repeat(
                    int(np.count_nonzero(global_hard_counts)), n
                ),
                "global_hard_max_prototype_share": np.repeat(
                    float(global_hard_usage.max()), n
                ),
                "global_episode_dominant_active_prototypes": np.repeat(
                    int(np.count_nonzero(episode_dominant_counts)), n
                ),
                "global_hard_episode_dominant_active_prototypes": np.repeat(
                    int(np.count_nonzero(hard_episode_dominant_counts)), n
                ),
                "prototype_action_std": np.repeat(
                    float(np.std(prototype_actions)), n
                ),
                "prototype_action_pair_distance_mean": np.repeat(
                    prototype_action_pair_distance_mean, n
                ),
                "similarity_temperature": np.repeat(
                    float(_np(agent.similarity_temperature)), n
                ),
            }
        )
        if prototype_payload is not None and prototype_payload.get("feature_bank") is not None:
            bank = np.asarray(prototype_payload["feature_bank"], dtype=np.float32)
            nearest = NearestNeighbors(n_neighbors=1).fit(bank)
            normalized = _np(agent._normalize(torch.as_tensor(features))).astype(np.float32)
            state_distance = nearest.kneighbors(
                normalized.reshape(-1, normalized.shape[-1]), return_distance=True
            )[0].reshape(n, features.shape[1])
            rows.update(_summary_columns(state_distance, "full_state_bank_distance"))
            prototype_distance = nearest.kneighbors(
                _np(agent.prototypes).astype(np.float32), return_distance=True
            )[0].reshape(-1)
            rows["prototype_bank_distance_mean"] = np.repeat(prototype_distance.mean(), n)
            rows["prototype_bank_distance_max"] = np.repeat(prototype_distance.max(), n)
        if hasattr(agent, "initial_prototypes"):
            drift = np.linalg.norm(_np(agent.prototypes) - _np(agent.initial_prototypes), axis=1)
            rows["prototype_drift_mean"] = np.repeat(drift.mean(), n)
            rows["prototype_drift_max"] = np.repeat(drift.max(), n)

    frame = pd.DataFrame(rows)
    if episode_metadata is not None:
        columns = [
            column
            for column in (
                "episode_index",
                "start_date",
                "end_date",
                "expiry_date",
                "contract_id",
                "source_start_row",
                "source_end_row",
                "split",
            )
            if column in episode_metadata
        ]
        metadata = episode_metadata[columns].copy()
        if "split" in metadata:
            metadata = metadata.drop(columns="split")
        frame = frame.merge(metadata, on="episode_index", how="left", validate="one_to_one")
    return frame


def _lower_expected_shortfall(values, alpha=0.05):
    values = np.asarray(values, dtype=float)
    k = max(1, int(np.ceil(float(alpha) * len(values))))
    return float(np.sort(values)[:k].mean())


def summarize_diagnostic_gains(frame):
    gains = pd.to_numeric(frame["gains"], errors="raise").to_numpy(dtype=float)
    result = {
        "gains_mean": float(gains.mean()),
        "gains_std": float(gains.std(ddof=1)) if len(gains) > 1 else 0.0,
        "gains_p01": float(np.quantile(gains, 0.01)),
        "gains_p05": float(np.quantile(gains, 0.05)),
        "gains_cvar05": _lower_expected_shortfall(gains),
        "gains_p50": float(np.quantile(gains, 0.50)),
        "gains_p95": float(np.quantile(gains, 0.95)),
        "shortfall_prob": float(np.mean(gains < 0.0)),
    }
    error_column = (
        "premium_adjusted_hedging_error"
        if "premium_adjusted_hedging_error" in frame
        and pd.to_numeric(
            frame["premium_adjusted_hedging_error"], errors="coerce"
        ).notna().any()
        else "gross_hedging_error"
    )
    if error_column in frame:
        error = pd.to_numeric(
            frame[error_column], errors="raise"
        ).to_numpy(dtype=float)
        result.update(
            {
                "premium_adjusted_hedging_error_mean": float(error.mean()),
                "premium_adjusted_hedging_error_mae": float(np.abs(error).mean()),
                "premium_adjusted_hedging_error_rmse": float(
                    np.sqrt(np.mean(np.square(error)))
                ),
            }
        )
    for column in (
        "cost",
        "trade_bound_occupancy",
        "position_bound_occupancy",
    ):
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce").to_numpy(dtype=float)
            result[f"{column}_mean"] = float(np.nanmean(values))
    return result


def calibrate_policy_risk_control(
    paired_calibration,
    *,
    risk_level=0.10,
    underperformance_tolerance=0.0,
    moving_prefix="proto_moving",
    static_prefix="proto_static",
):
    """Calibrate a split-conformal upper regret bound.

    ``routing_score`` is any point prediction of moving-minus-static regret.
    Authorization requires its conformal upper bound to be at most the declared
    tolerance. Under exchangeability, unsafe authorization is then a subset of
    the one-sided conformal miscoverage event.
    """
    risk_level = float(risk_level)
    if not 0.0 < risk_level < 1.0:
        raise ValueError("risk_level must lie in (0, 1)")
    n = len(paired_calibration)
    if n < 2:
        raise ValueError("Risk control requires at least two calibration episodes")
    scores = pd.to_numeric(
        paired_calibration["routing_score"], errors="raise"
    ).to_numpy(float)
    moving = paired_calibration[f"{moving_prefix}_gains"].to_numpy(float)
    static = paired_calibration[f"{static_prefix}_gains"].to_numpy(float)
    regret = static - moving
    bad = regret > float(underperformance_tolerance)
    signed_residual = regret - scores
    qhat = conformal_quantile(signed_residual, risk_level)
    threshold = float(underperformance_tolerance) - qhat
    authorized = scores <= threshold
    return {
        "routing_threshold": threshold,
        "conformal_regret_qhat": float(qhat),
        "risk_level": risk_level,
        "calibration_unsafe_authorization_rate": float(np.mean(authorized & bad)),
        "calibration_authorization_rate": float(authorized.mean()),
        "calibration_bad_moving_rate": float(bad.mean()),
        "n_calibration": int(n),
        "finite_sample_correction_feasible": bool(np.isfinite(qhat)),
        "guarantee": "split_conformal_one_sided_under_exchangeability",
    }


def evaluate_policy_risk_control(
    paired_test,
    *,
    routing_threshold,
    underperformance_tolerance=0.0,
    moving_prefix="proto_moving",
    static_prefix="proto_static",
):
    scores = paired_test["routing_score"].to_numpy(float)
    moving = paired_test[f"{moving_prefix}_gains"].to_numpy(float)
    static = paired_test[f"{static_prefix}_gains"].to_numpy(float)
    authorized = scores <= float(routing_threshold)
    bad = moving < static - float(underperformance_tolerance)
    routed = np.where(authorized, moving, static)
    unsafe = authorized & bad
    return {
        "n_test": int(len(routed)),
        "test_authorization_rate": float(authorized.mean()),
        "test_fallback_rate": float((~authorized).mean()),
        "test_bad_moving_rate": float(bad.mean()),
        "test_unsafe_authorization_rate": float(unsafe.mean()),
        "test_unsafe_given_authorized": float(unsafe.sum() / authorized.sum())
        if authorized.any()
        else np.nan,
        "routed_gains_mean": float(routed.mean()),
        "routed_gains_cvar05": _lower_expected_shortfall(routed),
        "routed_shortfall_prob": float(np.mean(routed < 0.0)),
        "gap_mean_vs_moving": float(routed.mean() - moving.mean()),
        "gap_cvar_vs_moving": _lower_expected_shortfall(routed)
        - _lower_expected_shortfall(moving),
        "gap_shortfall_vs_moving": float(np.mean(routed < 0.0) - np.mean(moving < 0.0)),
        "gap_mean_vs_static": float(routed.mean() - static.mean()),
        "gap_cvar_vs_static": _lower_expected_shortfall(routed)
        - _lower_expected_shortfall(static),
        "gap_shortfall_vs_static": float(np.mean(routed < 0.0) - np.mean(static < 0.0)),
    }
