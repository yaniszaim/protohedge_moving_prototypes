"""
Prototype extraction helpers for the PyTorch ProtoHedge pipeline.

The original notebooks build prototypes by:
1. constructing the same feature matrix the agent sees,
2. standardizing it with ``StandardScaler``,
3. clustering with KMeans, and
4. storing the closest real standardized point to each cluster center.

This module makes that workflow reusable for synthetic and real-data worlds.
"""

from pathlib import Path
import pickle

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


PROTOTYPE_SCHEMA = "protohedge.prototype_payload.v2"


def _np(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _as_3d_per_step(x):
    x = _np(x)
    if x.ndim == 2:
        return x[:, :, None]
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected a 2D or 3D per-step feature, got shape {x.shape}")


def _result_actions(result, n_paths, n_steps, n_inst, dtype=np.float32):
    if result is None or "actions" not in result:
        return np.zeros((n_paths, n_steps, n_inst), dtype=dtype)

    actions = _as_3d_per_step(result["actions"]).astype(dtype, copy=False)
    if actions.shape[:2] != (n_paths, n_steps):
        raise ValueError(
            f"Action path shape {actions.shape[:2]} does not match world shape {(n_paths, n_steps)}"
        )
    if actions.shape[2] != n_inst:
        raise ValueError(f"Action instrument count {actions.shape[2]} does not match world nInst {n_inst}")

    return actions


def _actions_to_delta(result, n_paths, n_steps, n_inst, dtype=np.float32):
    actions = _result_actions(result, n_paths, n_steps, n_inst, dtype=dtype)
    # Delta at step t is the position before trading at t, matching the TF notebooks.
    return np.cumsum(actions, axis=1) - actions


def extract_agent_feature_matrix(world, result=None, feature_names=None):
    """
    Return the flattened raw feature matrix used for prototype extraction.

    ``feature_names`` are sorted to match ``run_train_torch.py`` and the
    TensorFlow ProtoAgent behavior.
    """
    feature_names = sorted(feature_names or ["price", "delta", "time_left"])
    per_step = world.data.features.per_step
    hedges = _as_3d_per_step(world.data.market.hedges)
    n_paths, n_steps, n_inst = hedges.shape
    dtype = hedges.dtype
    actions = _result_actions(result, n_paths, n_steps, n_inst, dtype=dtype)
    delta = np.cumsum(actions, axis=1) - actions
    previous_action = np.concatenate(
        [np.zeros_like(actions[:, :1, :]), actions[:, :-1, :]], axis=1
    )
    trading_cost = _as_3d_per_step(world.data.market.cost).astype(dtype, copy=False)
    cumulative_cost = np.cumsum(
        np.sum(np.abs(actions) * trading_cost, axis=2), axis=1
    )
    cost_before_trade = cumulative_cost - np.sum(
        np.abs(actions) * trading_cost, axis=2
    )
    market = world.data.market
    if hasattr(market, "keys"):
        self_financing_value = (
            market["self_financing"] if "self_financing" in market.keys() else 0.0
        )
    else:
        self_financing_value = vars(market).get("self_financing", 0.0)
    self_financing = bool(np.asarray(self_financing_value).item())
    held_position = np.cumsum(actions, axis=1)
    pnl_increment = np.sum(
        (held_position if self_financing else actions) * hedges,
        axis=2,
    )
    cumulative_pnl = np.cumsum(pnl_increment, axis=1)
    pnl_before_trade = cumulative_pnl - pnl_increment

    columns = []
    for name in feature_names:
        if name in per_step:
            value = _as_3d_per_step(per_step[name]).astype(dtype, copy=False)
            if value.shape[:2] != (n_paths, n_steps):
                raise ValueError(
                    f"Feature '{name}' shape {value.shape[:2]} does not match world shape {(n_paths, n_steps)}"
                )
            columns.append(value)
        elif name == "delta":
            columns.append(delta)
        elif name == "action":
            columns.append(previous_action)
        elif name == "pnl":
            columns.append(pnl_before_trade[:, :, None])
        elif name == "cost":
            columns.append(cost_before_trade[:, :, None])
        else:
            raise KeyError(f"Unknown feature '{name}' for prototype extraction")

    x = np.concatenate(columns, axis=2)
    return x.reshape(n_paths * n_steps, x.shape[2]), feature_names


def build_payload_from_feature_matrix(x_raw, n_prototypes, random_state=0, max_points=None):
    x_raw = np.asarray(x_raw, dtype=np.float32)
    if x_raw.ndim != 2:
        raise ValueError(f"Expected 2D feature matrix, got shape {x_raw.shape}")
    if not np.isfinite(x_raw).all():
        raise ValueError("Prototype feature matrix contains NaN or infinite values")

    if max_points is not None and int(max_points) > 0 and x_raw.shape[0] > int(max_points):
        rng = np.random.default_rng(int(random_state))
        idx = rng.choice(x_raw.shape[0], size=int(max_points), replace=False)
        x_raw = x_raw[idx]

    n_prototypes = int(n_prototypes)
    if n_prototypes <= 0:
        raise ValueError("n_prototypes must be positive")
    if n_prototypes > x_raw.shape[0]:
        raise ValueError(
            f"Cannot extract {n_prototypes} prototypes from only {x_raw.shape[0]} feature rows"
        )

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_raw)
    n_distinct = int(np.unique(x_scaled, axis=0).shape[0])
    if n_distinct < n_prototypes:
        raise ValueError(
            f"Only {n_distinct} distinct training states are available, so "
            f"n_prototypes={n_prototypes} occupied clusters cannot be formed"
        )

    with threadpool_limits(limits=1):
        kmeans = KMeans(n_clusters=n_prototypes, random_state=int(random_state), n_init="auto")
        labels = kmeans.fit_predict(x_scaled)

        real_prototypes = []
        for cluster_idx in range(n_prototypes):
            cluster_points = x_scaled[labels == cluster_idx]
            if len(cluster_points) == 0:
                continue
            center = kmeans.cluster_centers_[cluster_idx].reshape(1, -1)
            closest_idx, _ = pairwise_distances_argmin_min(center, cluster_points)
            real_prototypes.append(cluster_points[closest_idx[0]])

    if len(real_prototypes) != n_prototypes:
        raise ValueError(
            f"KMeans produced {len(real_prototypes)} occupied clusters for "
            f"n_prototypes={n_prototypes}; provide more distinct training states"
        )

    return {
        "schema_version": PROTOTYPE_SCHEMA,
        "prototypes": np.stack(real_prototypes, axis=0).astype(np.float32),
        "feature_bank": x_scaled.astype(np.float32),
        "scaler": scaler,
        "requested_n_prototypes": n_prototypes,
    }


def validate_prototype_payload(payload):
    """Validate the standardized-medoid contract used by ProtoHedge."""
    if not isinstance(payload, dict):
        raise TypeError("Prototype payload must be a dictionary")
    if payload.get("schema_version") != PROTOTYPE_SCHEMA:
        raise ValueError(f"Expected prototype schema {PROTOTYPE_SCHEMA}")
    missing = {"prototypes", "feature_bank", "scaler"}.difference(payload)
    if missing:
        raise ValueError(f"Prototype payload is missing fields: {sorted(missing)}")
    prototypes = np.asarray(payload["prototypes"], dtype=np.float32)
    feature_bank = np.asarray(payload["feature_bank"], dtype=np.float32)
    if prototypes.ndim != 2 or feature_bank.ndim != 2:
        raise ValueError("Prototypes and feature_bank must both be two-dimensional")
    if prototypes.shape[0] < 1 or prototypes.shape[1] != feature_bank.shape[1]:
        raise ValueError("Prototype and feature-bank dimensions do not align")
    if feature_bank.shape[0] < prototypes.shape[0]:
        raise ValueError("Feature bank cannot contain fewer states than prototypes")
    if not np.isfinite(prototypes).all() or not np.isfinite(feature_bank).all():
        raise ValueError("Prototype payload contains non-finite states")
    scaler = payload["scaler"]
    mean = np.asarray(getattr(scaler, "mean_", []), dtype=float).reshape(-1)
    scale = np.asarray(getattr(scaler, "scale_", []), dtype=float).reshape(-1)
    if mean.shape != (prototypes.shape[1],) or scale.shape != mean.shape:
        raise ValueError("Prototype scaler dimensions do not match prototype features")
    if not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0.0).any():
        raise ValueError("Prototype scaler has invalid mean or scale values")
    nearest = pairwise_distances_argmin_min(prototypes, feature_bank)[1]
    if np.any(nearest > 1e-5):
        raise ValueError("Every initial prototype must be an observed standardized state")
    feature_names = payload.get("feature_names")
    if feature_names is not None:
        if not isinstance(feature_names, (list, tuple)) or not feature_names:
            raise ValueError("feature_names must be a non-empty sequence")
        if any(not isinstance(name, str) or not name for name in feature_names):
            raise ValueError("feature_names must contain non-empty strings")
        if len(set(feature_names)) != len(feature_names):
            raise ValueError("feature_names must be unique")
        # A logical feature may expand to several instrument columns. The
        # numerical dimensionality is therefore governed by input_dim, not by
        # the number of feature names.
    if "input_dim" in payload and int(payload["input_dim"]) != prototypes.shape[1]:
        raise ValueError("input_dim does not match prototype dimensionality")
    if (
        "requested_n_prototypes" in payload
        and int(payload["requested_n_prototypes"]) != prototypes.shape[0]
    ):
        raise ValueError("requested_n_prototypes does not match stored prototypes")
    return True


def build_prototype_payload(
    world,
    n_prototypes,
    result=None,
    feature_names=None,
    random_state=0,
    max_points=None,
):
    x_raw, sorted_feature_names = extract_agent_feature_matrix(
        world=world,
        result=result,
        feature_names=feature_names,
    )
    payload = build_payload_from_feature_matrix(
        x_raw=x_raw,
        n_prototypes=n_prototypes,
        random_state=random_state,
        max_points=max_points,
    )
    payload["feature_names"] = sorted_feature_names
    payload["input_dim"] = int(x_raw.shape[1])
    payload["n_source_states"] = int(x_raw.shape[0])
    payload["n_feature_bank_states"] = int(payload["feature_bank"].shape[0])
    payload["random_state"] = int(random_state)
    if hasattr(world, "episode_indices"):
        payload["source_episode_indices"] = np.asarray(
            world.episode_indices, dtype=np.int64
        )
    if hasattr(world, "data_path"):
        payload["source_data_path"] = str(world.data_path)
    return payload


def save_prototype_payload(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_prototype_payload(payload)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "wb") as f:
        pickle.dump(payload, f)
    temporary.replace(path)
    return path


def build_and_save_prototype_payload(path, **kwargs):
    payload = build_prototype_payload(**kwargs)
    save_prototype_payload(payload, path)
    return payload
