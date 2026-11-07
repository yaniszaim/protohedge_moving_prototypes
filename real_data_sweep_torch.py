"""Shared configuration and evaluation utilities for corrected experiments."""

from __future__ import annotations

import numpy as np
import torch

from deephedging.base_torch import torchCast
from deephedging.world_real_torch import RealWorld_Spot_ATM_Torch


MODEL_FEATURES = ["price", "delta", "time_left"]
REAL_STATE_AUGMENTATION = ["liability_price", "liability_delta", "ivol"]
DEFAULT_SPOT_DELTA_BAND_GRID = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15)


def world_cfg(
    data_path,
    indices,
    val_indices=None,
    seed=1234,
    normalize=True,
    include_premium=True,
    require_total_return=True,
    position_bounds=False,
    trade_bounds=None,
    cumulative_bounds=None,
    **kwargs,
):
    """Build the only supported empirical-world configuration."""
    if "hedge_mode" in kwargs:
        raise ValueError("hedge_mode was removed; corrected empirical PnL is always self-financing")
    trade_bounds = trade_bounds or {"lbnd_as": -5.0, "ubnd_as": 5.0}
    cumulative_bounds = cumulative_bounds or {
        "lbnd_delta_s": -2.0,
        "ubnd_delta_s": 2.0,
    }
    config = {
        "world_type": "real",
        "data_path": str(data_path),
        "sample_indices": [int(index) for index in indices],
        "shuffle": False,
        "seed": int(seed),
        "normalize": bool(normalize),
        "include_premium": bool(include_premium),
        "require_total_return": bool(require_total_return),
        "position_bounds": bool(position_bounds),
        **trade_bounds,
        **kwargs,
    }
    if position_bounds:
        config.update(cumulative_bounds)
    if val_indices is not None:
        config["val_sample_indices"] = [int(index) for index in val_indices]
    return config


def training_cfg(
    epochs=5,
    lr=1e-3,
    batch_size=None,
    epoch_refresh=None,
    selection_metric="val_loss",
    selection_alpha_action_abs=0.0,
    selection_alpha_delta_abs=0.0,
    selection_alpha_bound_occupancy=0.0,
    selection_alpha_path_bound_touch=0.0,
    selection_min_epoch=0,
    early_stopping_patience=None,
    early_stopping_min_delta=0.0,
    early_stopping_min_epoch=0,
    proto_anchor_weight=0.0,
    proto_proximity_weight=0.0,
    proto_diversity_weight=0.0,
    proto_l2_weight=0.0,
    prototype_lr_scale=1.0,
    prototype_unfreeze_epoch=0,
    projection_freeze_epoch=None,
    alternating_prototype_epochs=0,
    alternating_base_epochs=0,
    alternating_start_epoch=None,
    similarity_entropy_weight=0.0,
    similarity_usage_balance_weight=0.0,
    similarity_margin_weight=0.0,
    similarity_margin_target=0.10,
    projection_identity_weight=0.0,
    manifold_entropy_weight=0.0,
    affine_l2_weight=0.0,
    tail_loss_weight=0.0,
    regime_entropy_weight=0.0,
    action_penalty_weight=0.0,
    delta_penalty_weight=0.0,
):
    epoch_refresh = int(epoch_refresh or max(1, int(epochs)))
    return {
        "epochs": int(epochs),
        "lr": float(lr),
        "batch_size": batch_size,
        "epoch_refresh": max(1, epoch_refresh),
        "clipvalue": 1.0,
        "global_clipnorm": 1.0,
        "lr_decay_factor": None,
        "lr_decay_patience": None,
        "selection_metric": str(selection_metric),
        "selection_alpha_action_abs": float(selection_alpha_action_abs),
        "selection_alpha_delta_abs": float(selection_alpha_delta_abs),
        "selection_alpha_bound_occupancy": float(selection_alpha_bound_occupancy),
        "selection_alpha_path_bound_touch": float(selection_alpha_path_bound_touch),
        "selection_min_epoch": int(selection_min_epoch),
        "early_stopping_patience": (
            None
            if early_stopping_patience is None
            else int(early_stopping_patience)
        ),
        "early_stopping_min_delta": float(early_stopping_min_delta),
        "early_stopping_min_epoch": int(early_stopping_min_epoch),
        "proto_anchor_weight": float(proto_anchor_weight),
        "proto_proximity_weight": float(proto_proximity_weight),
        "proto_diversity_weight": float(proto_diversity_weight),
        "proto_l2_weight": float(proto_l2_weight),
        "prototype_lr_scale": float(prototype_lr_scale),
        "prototype_unfreeze_epoch": int(prototype_unfreeze_epoch),
        "projection_freeze_epoch": projection_freeze_epoch,
        "alternating_prototype_epochs": int(alternating_prototype_epochs),
        "alternating_base_epochs": int(alternating_base_epochs),
        "alternating_start_epoch": alternating_start_epoch,
        "similarity_entropy_weight": float(similarity_entropy_weight),
        "similarity_usage_balance_weight": float(similarity_usage_balance_weight),
        "similarity_margin_weight": float(similarity_margin_weight),
        "similarity_margin_target": float(similarity_margin_target),
        "projection_identity_weight": float(projection_identity_weight),
        "manifold_entropy_weight": float(manifold_entropy_weight),
        "affine_l2_weight": float(affine_l2_weight),
        "tail_loss_weight": float(tail_loss_weight),
        "regime_entropy_weight": float(regime_entropy_weight),
        "action_penalty_weight": float(action_penalty_weight),
        "delta_penalty_weight": float(delta_penalty_weight),
    }


def objective_cfg(risk_measure="cvar", risk_aversion=None):
    """Return an OCE objective; lambda=19 corresponds to lower-tail 5% CVaR."""
    risk_measure = str(risk_measure)
    if risk_aversion is None:
        risk_aversion = 19.0 if risk_measure == "cvar" else 1.0
    return {"risk_measure": risk_measure, "risk_aversion": float(risk_aversion)}


def vanilla_model_cfg(feature_list=None):
    return {
        "agent_type": "feed_forward",
        "feature_list": list(feature_list or MODEL_FEATURES),
        "network_width": 20,
        "network_depth": 3,
        "activation": "softplus",
    }


def proto_model_cfg(
    prototype_path,
    proto_variant="standard",
    weighted_similarity=False,
    learn_distance_feature_weights=False,
    learn_prototypes=False,
    feature_list=None,
    **kwargs,
):
    config = {
        "agent_type": "protopnet",
        "proto_variant": str(proto_variant),
        "prototype_path": str(prototype_path),
        "feature_list": list(feature_list or MODEL_FEATURES),
        "weighted_similarity": bool(weighted_similarity),
        "learn_distance_feature_weights": bool(learn_distance_feature_weights),
        "learn_prototypes": bool(learn_prototypes),
    }
    config.update(kwargs)
    return config


def _as_numpy(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def empirical_expected_shortfall(values, alpha=0.05):
    """Mean of exactly the worst ceil(alpha * n) observations."""
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) == 0:
        return np.nan
    k = max(1, int(np.ceil(float(alpha) * len(values))))
    return float(np.sort(values)[:k].mean())


def _prototype_drift_metrics(model):
    if not hasattr(model, "prototypes") or not hasattr(model, "initial_prototypes"):
        return {"prototype_drift_l2_mean": np.nan, "prototype_drift_l2_max": np.nan}
    drift = _as_numpy(model.prototypes) - _as_numpy(model.initial_prototypes)
    norms = np.linalg.norm(drift, axis=1)
    return {
        "prototype_drift_l2_mean": float(norms.mean()),
        "prototype_drift_l2_max": float(norms.max()),
    }


def _bound_metrics(result, market, tolerance=0.05):
    actions = _as_numpy(result["actions"])
    deltas = _as_numpy(result["deltas"])
    lower = _as_numpy(market["lbnd_a"])
    upper = _as_numpy(market["ubnd_a"])
    scale = np.maximum(upper - lower, 1e-8)
    at_trade_bound = (np.abs(actions - lower) <= tolerance * scale) | (
        np.abs(actions - upper) <= tolerance * scale
    )
    at_exact_trade_bound = (np.abs(actions - lower) <= 1e-4 * scale) | (
        np.abs(actions - upper) <= 1e-4 * scale
    )
    action_capacity = np.where(actions >= 0.0, np.maximum(upper, 1e-8), np.maximum(-lower, 1e-8))
    output = {
        "action_abs_mean": float(np.abs(actions).mean()),
        "action_abs_max": float(np.abs(actions).max()),
        "delta_abs_mean": float(np.abs(deltas).mean()),
        "delta_abs_max": float(np.abs(deltas).max()),
        "pct_at_any_trade_bound": float(at_trade_bound.mean()),
        "pct_at_exact_trade_bound": float(at_exact_trade_bound.mean()),
        "trade_bound_utilization_mean": float(
            np.clip(np.abs(actions) / action_capacity, 0.0, 1.0).mean()
        ),
    }
    if "lbnd_delta" in market and "ubnd_delta" in market:
        low_delta = _as_numpy(market["lbnd_delta"])
        high_delta = _as_numpy(market["ubnd_delta"])
        delta_scale = np.maximum(high_delta - low_delta, 1e-8)
        at_position = (np.abs(deltas - low_delta) <= tolerance * delta_scale) | (
            np.abs(deltas - high_delta) <= tolerance * delta_scale
        )
        output["pct_at_any_position_bound"] = float(at_position.mean())
        output["pct_paths_touch_any_position_bound"] = float(at_position.any(axis=(1, 2)).mean())
    else:
        output["pct_at_any_position_bound"] = np.nan
        output["pct_paths_touch_any_position_bound"] = np.nan
    return output


def summarize_result(result, market=None):
    gains = _as_numpy(result["gains"]).reshape(-1)
    payoff = _as_numpy(result["payoff"]).reshape(-1)
    pnl = _as_numpy(result["pnl"]).reshape(-1)
    cost = _as_numpy(result["cost"]).reshape(-1)
    premium_adjusted_error = payoff + pnl
    metrics = {
        "gains_mean": float(gains.mean()),
        "gains_std": float(gains.std(ddof=1)) if len(gains) > 1 else 0.0,
        "gains_cvar05": empirical_expected_shortfall(gains, 0.05),
        "loss_probability": float(np.mean(gains < 0.0)),
        # Kept as an alias for old analysis readers; premium is now included.
        "shortfall_probability": float(np.mean(gains < 0.0)),
        "payoff_mean": float(payoff.mean()),
        "pnl_mean": float(pnl.mean()),
        "cost_mean": float(cost.mean()),
        "gross_hedging_error_mean": float(premium_adjusted_error.mean()),
        "gross_hedging_error_mae": float(np.abs(premium_adjusted_error).mean()),
        "gross_hedging_error_rmse": float(
            np.sqrt(np.mean(np.square(premium_adjusted_error)))
        ),
        "premium_adjusted_hedging_error_mean": float(premium_adjusted_error.mean()),
        "premium_adjusted_hedging_error_mae": float(
            np.abs(premium_adjusted_error).mean()
        ),
        "premium_adjusted_hedging_error_rmse": float(
            np.sqrt(np.mean(np.square(premium_adjusted_error)))
        ),
        "n_paths": int(len(gains)),
    }
    if market is not None and "actions" in result:
        metrics.update(_bound_metrics(result, market))
    return metrics


def _assert_result(result, label):
    for name in ("payoff", "pnl", "cost", "gains", "actions", "deltas"):
        if name in result and not np.isfinite(_as_numpy(result[name])).all():
            raise FloatingPointError(f"{label}: non-finite values in {name}")


def evaluate_gym(gym, data_path, indices, label, world_kwargs):
    config = world_cfg(data_path=data_path, indices=indices, **dict(world_kwargs))
    world = RealWorld_Spot_ATM_Torch(config)
    data = torchCast(world.torch_data)
    gym.eval()
    with torch.no_grad():
        result = gym.forward(data, training=False, return_paths=True)
    result = {key: value.detach().cpu() if isinstance(value, torch.Tensor) else value for key, value in result.items()}
    _assert_result(result, label)
    metrics = summarize_result(result, world.data.market)
    metrics.update(_prototype_drift_metrics(gym.agent))
    return world, result, metrics


def _baseline_result(world, actions, deltas, pnl, cost):
    payoff = np.asarray(world.data.market.payoff, dtype=np.float32)
    gains = payoff + pnl - cost
    return {
        "payoff": torch.tensor(payoff),
        "pnl": torch.tensor(pnl),
        "cost": torch.tensor(cost),
        "gains": torch.tensor(gains),
        "actions": torch.tensor(actions),
        "deltas": torch.tensor(deltas),
    }


def evaluate_unhedged(data_path, indices, world_kwargs):
    world = RealWorld_Spot_ATM_Torch(
        world_cfg(data_path=data_path, indices=indices, **dict(world_kwargs))
    )
    shape = np.asarray(world.data.market.hedges).shape
    zeros = np.zeros(shape, dtype=np.float32)
    result = _baseline_result(
        world, zeros, zeros, np.zeros(shape[0], dtype=np.float32), np.zeros(shape[0], dtype=np.float32)
    )
    return world, result, summarize_result(result, world.data.market)


def _evaluate_spot_delta_rule(data_path, indices, world_kwargs, band=0.0, label="spot_delta"):
    world = RealWorld_Spot_ATM_Torch(
        world_cfg(data_path=data_path, indices=indices, **dict(world_kwargs))
    )
    market = world.data.market
    increments = np.asarray(market.hedges, dtype=np.float64)[:, :, 0]
    unit_cost = np.asarray(market.cost, dtype=np.float64)[:, :, 0]
    targets = np.asarray(world.data.features.per_step.liability_delta, dtype=np.float64)
    lower = np.asarray(market.lbnd_a, dtype=np.float64)[:, :, 0]
    upper = np.asarray(market.ubnd_a, dtype=np.float64)[:, :, 0]
    n_paths, n_steps = targets.shape
    actions = np.zeros((n_paths, n_steps, 1), dtype=np.float64)
    deltas = np.zeros_like(actions)
    pnl = np.zeros(n_paths, dtype=np.float64)
    cost = np.zeros(n_paths, dtype=np.float64)
    held = np.zeros(n_paths, dtype=np.float64)
    for step in range(n_steps):
        desired = targets[:, step]
        trade = desired - held
        trade[np.abs(trade) < float(band)] = 0.0
        trade = np.clip(trade, lower[:, step], upper[:, step])
        if "lbnd_delta" in market and "ubnd_delta" in market:
            next_held = np.clip(
                held + trade,
                np.asarray(market.lbnd_delta)[:, step, 0],
                np.asarray(market.ubnd_delta)[:, step, 0],
            )
            trade = next_held - held
        held = held + trade
        cost += np.abs(trade) * unit_cost[:, step]
        pnl += held * increments[:, step]
        actions[:, step, 0] = trade
        deltas[:, step, 0] = held
    result = _baseline_result(
        world,
        actions.astype(np.float32),
        deltas.astype(np.float32),
        pnl.astype(np.float32),
        cost.astype(np.float32),
    )
    _assert_result(result, label)
    return world, result, summarize_result(result, market)


def evaluate_spot_delta(data_path, indices, world_kwargs):
    return _evaluate_spot_delta_rule(data_path, indices, world_kwargs, band=0.0)


def evaluate_spot_delta_band(data_path, indices, world_kwargs, band=0.05):
    return _evaluate_spot_delta_rule(data_path, indices, world_kwargs, band=band)


def select_spot_delta_band(
    data_path,
    indices,
    world_kwargs,
    band_grid=DEFAULT_SPOT_DELTA_BAND_GRID,
    selection_metric="gains_mean",
):
    candidates = []
    for band in band_grid:
        _, _, metrics = evaluate_spot_delta_band(data_path, indices, world_kwargs, band)
        candidates.append({"band": float(band), **metrics})
    best = max(candidates, key=lambda row: row[selection_metric])
    return {"best_band": best["band"], "candidates": candidates}
