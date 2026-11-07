from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from deephedging.proto_analysis_torch import load_prototype_payload
from deephedging.prototype_extraction_torch import extract_agent_feature_matrix
from deephedging.real_data_analysis_torch import (
    build_regime_frame,
    evaluate_saved_artifact,
    paired_result_stats,
    prototype_usage_by_regime,
    prototype_usage_table,
)


def _as_path(path_like):
    return Path(path_like).expanduser().resolve()


def _existing_cols(df, cols):
    return [col for col in cols if col in df.columns]


def _variant_best_col(variant_col):
    return f"{variant_col}_best"


def _variant_static_col(variant_col):
    return f"{variant_col}_static"


def _cvar05(x):
    x = np.asarray(x, dtype=float).reshape(-1)
    p05 = float(np.quantile(x, 0.05))
    tail = x[x <= p05]
    return float(tail.mean()) if len(tail) else p05


def load_sweep_metrics(root_output_dir, variant_col="variant"):
    root = _as_path(root_output_dir)
    frames = []
    for metrics_path in sorted(root.glob("*/sweep_metrics.csv")):
        df = pd.read_csv(metrics_path)
        df[variant_col] = metrics_path.parent.name
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No sweep_metrics.csv files found under {root}")
    return pd.concat(frames, ignore_index=True)


def summarize_proto_test(metrics_df, variant_col="variant", context_cols=()):
    proto = metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["model_family"] == "proto")
    ].copy()

    group_cols = list(context_cols) + [
        variant_col,
        "learn_prototypes",
        "n_prototypes",
    ]
    group_cols += _existing_cols(
        proto,
        [
            "proto_anchor_weight",
            "proto_proximity_weight",
            "prototype_lr_scale",
            "prototype_unfreeze_epoch",
        ],
    )

    summary = (
        proto.groupby(group_cols, dropna=False)
        .agg(
            n_seeds=("seed", "nunique"),
            gains_mean_avg=("gains_mean", "mean"),
            gains_mean_std=("gains_mean", "std"),
            gains_cvar05_avg=("gains_cvar05", "mean"),
            shortfall_prob_avg=("shortfall_prob", "mean"),
            bound_occupancy_avg=("pct_at_any_position_bound", "mean"),
            path_touch_avg=("pct_paths_touch_any_position_bound", "mean"),
            action_abs_mean_avg=("action_abs_mean", "mean"),
            delta_abs_mean_avg=("delta_abs_mean", "mean"),
            prototype_drift_l2_avg=("prototype_drift_l2_mean", "mean"),
            prototype_drift_l2_max_avg=("prototype_drift_l2_max", "mean"),
        )
        .reset_index()
        .sort_values(list(context_cols) + ["n_prototypes", "gains_mean_avg"], ascending=[True] * len(context_cols) + [True, False])
    )
    return summary.reset_index(drop=True)


def best_moving_vs_static(proto_summary, variant_col="variant", static_variant="static_reference", context_cols=()):
    static = proto_summary[proto_summary[variant_col] == static_variant].copy()
    moving = proto_summary[proto_summary["learn_prototypes"] == True].copy()

    sort_cols = list(context_cols) + ["n_prototypes", "gains_mean_avg", "gains_cvar05_avg"]
    best_moving = (
        moving.sort_values(sort_cols, ascending=[True] * len(context_cols) + [True, False, False])
        .groupby(list(context_cols) + ["n_prototypes"], as_index=False)
        .head(1)
        .reset_index(drop=True)
    )

    merged = static.merge(
        best_moving,
        on=list(context_cols) + ["n_prototypes"],
        suffixes=("_static", "_best"),
    )
    merged["mean_gap_best_minus_static"] = (
        merged["gains_mean_avg_best"] - merged["gains_mean_avg_static"]
    )
    merged["cvar_gap_best_minus_static"] = (
        merged["gains_cvar05_avg_best"] - merged["gains_cvar05_avg_static"]
    )
    merged["bound_gap_best_minus_static"] = (
        merged["bound_occupancy_avg_best"] - merged["bound_occupancy_avg_static"]
    )
    merged["path_touch_gap_best_minus_static"] = (
        merged["path_touch_avg_best"] - merged["path_touch_avg_static"]
    )
    return merged


def selected_artifact_pairs(metrics_df, best_vs_static_df, variant_col="variant", static_variant="static_reference", context_cols=()):
    proto_test = metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["model_family"] == "proto")
    ].copy()

    rows = []
    best_variant_col = _variant_best_col(variant_col)
    for _, best_row in best_vs_static_df.iterrows():
        context_mask = np.ones(len(proto_test), dtype=bool)
        for col in context_cols:
            context_mask &= proto_test[col] == best_row[col]

        static_rows = proto_test[
            context_mask
            & (proto_test[variant_col] == static_variant)
            & (proto_test["n_prototypes"] == best_row["n_prototypes"])
        ][["seed", "artifact_dir"]].drop_duplicates().rename(columns={"artifact_dir": "static_artifact_dir"})

        moving_rows = proto_test[
            context_mask
            & (proto_test[variant_col] == best_row[best_variant_col])
            & (proto_test["n_prototypes"] == best_row["n_prototypes"])
        ][["seed", "artifact_dir"]].drop_duplicates().rename(columns={"artifact_dir": "moving_artifact_dir"})

        paired = static_rows.merge(moving_rows, on="seed")
        paired["n_prototypes"] = best_row["n_prototypes"]
        paired[best_variant_col] = best_row[best_variant_col]
        for col in context_cols:
            paired[col] = best_row[col]
        rows.append(paired)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def seed_level_gap_table(metrics_df, best_vs_static_df, variant_col="variant", static_variant="static_reference", context_cols=()):
    proto_test = metrics_df[
        (metrics_df["split"] == "test")
        & (metrics_df["model_family"] == "proto")
    ].copy()

    metric_cols = [
        "gains_mean",
        "gains_cvar05",
        "shortfall_prob",
        "pct_at_any_position_bound",
        "pct_paths_touch_any_position_bound",
        "prototype_drift_l2_mean",
        "artifact_dir",
    ]
    rows = []
    best_variant_col = _variant_best_col(variant_col)
    for _, best_row in best_vs_static_df.iterrows():
        context_mask = np.ones(len(proto_test), dtype=bool)
        for col in context_cols:
            context_mask &= proto_test[col] == best_row[col]

        static_rows = proto_test[
            context_mask
            & (proto_test[variant_col] == static_variant)
            & (proto_test["n_prototypes"] == best_row["n_prototypes"])
        ][["seed"] + metric_cols].drop_duplicates(subset=["seed"]).rename(
            columns={col: f"{col}_static" for col in metric_cols}
        )
        moving_rows = proto_test[
            context_mask
            & (proto_test[variant_col] == best_row[best_variant_col])
            & (proto_test["n_prototypes"] == best_row["n_prototypes"])
        ][["seed"] + metric_cols].drop_duplicates(subset=["seed"]).rename(
            columns={col: f"{col}_moving" for col in metric_cols}
        )
        paired = static_rows.merge(moving_rows, on="seed")
        paired["n_prototypes"] = best_row["n_prototypes"]
        paired[best_variant_col] = best_row[best_variant_col]
        paired["gains_mean_gap"] = paired["gains_mean_moving"] - paired["gains_mean_static"]
        paired["gains_cvar05_gap"] = paired["gains_cvar05_moving"] - paired["gains_cvar05_static"]
        paired["shortfall_gap"] = paired["shortfall_prob_static"] - paired["shortfall_prob_moving"]
        paired["bound_gap"] = (
            paired["pct_at_any_position_bound_moving"] - paired["pct_at_any_position_bound_static"]
        )
        paired["path_touch_gap"] = (
            paired["pct_paths_touch_any_position_bound_moving"]
            - paired["pct_paths_touch_any_position_bound_static"]
        )
        for col in context_cols:
            paired[col] = best_row[col]
        rows.append(paired)

    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def cross_k_proto_table(proto_summary, variant_col="variant", static_variant="static_reference", context_cols=()):
    static = proto_summary[proto_summary[variant_col] == static_variant].copy()
    best = best_moving_vs_static(
        proto_summary,
        variant_col=variant_col,
        static_variant=static_variant,
        context_cols=context_cols,
    ).copy()

    rows = []
    for _, moving_row in best.iterrows():
        moving_k = moving_row["n_prototypes"]
        static_mask = static["n_prototypes"] >= moving_k
        for col in context_cols:
            static_mask &= static[col] == moving_row[col]
        for _, static_row in static[static_mask].iterrows():
            row = {
                "moving_k": moving_k,
                "static_k": static_row["n_prototypes"],
                "moving_variant": moving_row[_variant_best_col(variant_col)],
                "mean_gap_moving_minus_static": (
                    moving_row["gains_mean_avg_best"] - static_row["gains_mean_avg"]
                ),
                "cvar_gap_moving_minus_static": (
                    moving_row["gains_cvar05_avg_best"] - static_row["gains_cvar05_avg"]
                ),
                "bound_gap_moving_minus_static": (
                    moving_row["bound_occupancy_avg_best"] - static_row["bound_occupancy_avg"]
                ),
                "path_touch_gap_moving_minus_static": (
                    moving_row["path_touch_avg_best"] - static_row["path_touch_avg"]
                ),
            }
            for col in context_cols:
                row[col] = moving_row[col]
            rows.append(row)
    return pd.DataFrame(rows)


def _bootstrap_paired_gaps(gains_a, gains_b, n_boot=500, bootstrap_seed=0):
    gains_a = np.asarray(gains_a, dtype=float).reshape(-1)
    gains_b = np.asarray(gains_b, dtype=float).reshape(-1)
    if gains_a.shape != gains_b.shape:
        raise ValueError(f"Shape mismatch for paired bootstrap: {gains_a.shape} vs {gains_b.shape}")

    rng = np.random.default_rng(int(bootstrap_seed))
    n = gains_a.shape[0]
    mean_gaps = np.empty(int(n_boot), dtype=float)
    cvar_gaps = np.empty(int(n_boot), dtype=float)
    win_rates = np.empty(int(n_boot), dtype=float)

    for i in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        sample_a = gains_a[idx]
        sample_b = gains_b[idx]
        diff = sample_a - sample_b
        mean_gaps[i] = diff.mean()
        cvar_gaps[i] = _cvar05(sample_a) - _cvar05(sample_b)
        win_rates[i] = np.mean(diff > 0.0)

    return {
        "mean_gap_ci05": float(np.quantile(mean_gaps, 0.05)),
        "mean_gap_ci50": float(np.quantile(mean_gaps, 0.50)),
        "mean_gap_ci95": float(np.quantile(mean_gaps, 0.95)),
        "cvar_gap_ci05": float(np.quantile(cvar_gaps, 0.05)),
        "cvar_gap_ci50": float(np.quantile(cvar_gaps, 0.50)),
        "cvar_gap_ci95": float(np.quantile(cvar_gaps, 0.95)),
        "win_rate_ci05": float(np.quantile(win_rates, 0.05)),
        "win_rate_ci50": float(np.quantile(win_rates, 0.50)),
        "win_rate_ci95": float(np.quantile(win_rates, 0.95)),
    }


def paired_bootstrap_table(
    metrics_df,
    best_vs_static_df,
    variant_col="variant",
    static_variant="static_reference",
    context_cols=(),
    split="test",
    n_boot=500,
    bootstrap_seed=0,
):
    pairs = selected_artifact_pairs(
        metrics_df,
        best_vs_static_df,
        variant_col=variant_col,
        static_variant=static_variant,
        context_cols=context_cols,
    )
    if pairs.empty:
        return pd.DataFrame(), pd.DataFrame()

    rows = []
    cache = {}
    best_variant_col = _variant_best_col(variant_col)
    for i, pair in enumerate(pairs.itertuples(index=False), start=1):
        moving_dir = getattr(pair, "moving_artifact_dir")
        static_dir = getattr(pair, "static_artifact_dir")
        if moving_dir not in cache:
            cache[moving_dir] = evaluate_saved_artifact(moving_dir, split=split)
        if static_dir not in cache:
            cache[static_dir] = evaluate_saved_artifact(static_dir, split=split)

        moving_bundle, moving_result, _ = cache[moving_dir]
        static_bundle, static_result, _ = cache[static_dir]
        pair_stats = paired_result_stats(moving_result, static_result, "moving", "static")
        boot = _bootstrap_paired_gaps(
            moving_result["gains"],
            static_result["gains"],
            n_boot=n_boot,
            bootstrap_seed=int(bootstrap_seed) + i,
        )
        row = {
            "seed": getattr(pair, "seed"),
            "n_prototypes": getattr(pair, "n_prototypes"),
            best_variant_col: getattr(pair, best_variant_col),
            "moving_artifact_dir": moving_dir,
            "static_artifact_dir": static_dir,
            **pair_stats,
            **boot,
        }
        for col in context_cols:
            row[col] = getattr(pair, col)
        rows.append(row)

    raw = pd.DataFrame(rows)
    summary = (
        raw.groupby(list(context_cols) + ["n_prototypes", best_variant_col], dropna=False)
        .agg(
            n_seeds=("seed", "nunique"),
            mean_gap_avg=("mean_gap", "mean"),
            mean_gap_std=("mean_gap", "std"),
            cvar_gap_avg=("cvar05_gap", "mean"),
            cvar_gap_std=("cvar05_gap", "std"),
            win_rate_avg=("win_rate", "mean"),
            mean_gap_ci05_avg=("mean_gap_ci05", "mean"),
            mean_gap_ci95_avg=("mean_gap_ci95", "mean"),
            cvar_gap_ci05_avg=("cvar_gap_ci05", "mean"),
            cvar_gap_ci95_avg=("cvar_gap_ci95", "mean"),
        )
        .reset_index()
        .sort_values(list(context_cols) + ["n_prototypes"])
    )
    return raw, summary


def _prototype_weight_summary(result):
    weights = np.asarray(result["prototype_weights"], dtype=float)
    eps = 1e-12
    entropy = -np.sum(weights * np.log(np.clip(weights, eps, 1.0)), axis=-1)
    top1 = weights.argmax(axis=-1).reshape(-1)
    freq = np.bincount(top1, minlength=weights.shape[-1]).astype(float)
    freq = freq / max(freq.sum(), 1.0)
    return {
        "prototype_entropy_mean": float(entropy.mean()),
        "prototype_entropy_std": float(entropy.std()),
        "top1_hhi": float(np.sum(freq ** 2)),
        "top1_max_frequency": float(freq.max()),
        "n_active_top1": int(np.sum(freq > 0.0)),
    }


def prototype_manifold_distance_table(bundle, result):
    meta = bundle["metadata"]
    proto_path = meta.get("prototype_path")
    if not proto_path:
        raise ValueError("Artifact does not have a prototype_path")

    payload = load_prototype_payload(proto_path)
    feature_names = payload.get("feature_names", meta.get("config", {}).get("model", {}).get("feature_list"))
    scaler = payload.get("scaler")
    prototypes = bundle["gym"].agent.prototypes.detach().cpu().numpy()
    x_raw, _ = extract_agent_feature_matrix(
        world=bundle["eval_world"],
        result=result,
        feature_names=feature_names,
    )
    x_scaled = scaler.transform(x_raw) if scaler is not None else x_raw
    sq_dist = np.sum((prototypes[:, None, :] - x_scaled[None, :, :]) ** 2, axis=-1)
    nearest_sq = sq_dist.min(axis=1)
    nearest_idx = sq_dist.argmin(axis=1)
    return pd.DataFrame({
        "prototype_index": np.arange(prototypes.shape[0], dtype=int),
        "nearest_sq_distance": nearest_sq.astype(float),
        "nearest_l2_distance": np.sqrt(np.maximum(nearest_sq, 0.0)).astype(float),
        "nearest_state_index": nearest_idx.astype(int),
    })


def regime_specialization_scores(usage_by_regime_df):
    rows = []
    for (regime_type, prototype), grp in usage_by_regime_df.groupby(["regime_type", "prototype"], observed=True):
        mean_weight = grp["mean_weight"].to_numpy(dtype=float)
        rows.append({
            "regime_type": str(regime_type),
            "prototype": str(prototype),
            "specialization_gap": float(mean_weight.max() - mean_weight.mean()),
            "specialization_peak": float(mean_weight.max()),
        })
    return pd.DataFrame(rows)


def interpretability_report(artifact_dir, split="test", top_n=15):
    bundle, result, metrics = evaluate_saved_artifact(artifact_dir, split=split)
    regime_frame = build_regime_frame(bundle["eval_world"], {"model": result})
    top_usage, full_usage = prototype_usage_table(bundle, result, top_n=top_n)
    usage_by_regime = prototype_usage_by_regime(result, regime_frame)
    specialization = regime_specialization_scores(usage_by_regime)
    manifold = prototype_manifold_distance_table(bundle, result)
    weight_summary = _prototype_weight_summary(result)
    drift = bundle["gym"].agent.prototype_drift.detach().cpu().numpy()
    drift_l2 = np.linalg.norm(drift, axis=1)

    summary = {
        "artifact_dir": str(_as_path(artifact_dir)),
        "seed": int(bundle["metadata"]["seed"]),
        "model_name": str(bundle["metadata"]["model_name"]),
        "n_prototypes": int(bundle["metadata"]["n_prototypes"]),
        "gains_mean": float(metrics["gains_mean"]),
        "gains_cvar05": float(metrics["gains_cvar05"]),
        "shortfall_prob": float(metrics["shortfall_prob"]),
        "bound_occupancy": float(metrics["pct_at_any_position_bound"]),
        "path_touch_rate": float(metrics["pct_paths_touch_any_position_bound"]),
        "drift_l2_mean": float(drift_l2.mean()),
        "drift_l2_max": float(drift_l2.max()),
        "manifold_l2_mean": float(manifold["nearest_l2_distance"].mean()),
        "manifold_l2_p90": float(manifold["nearest_l2_distance"].quantile(0.90)),
        "return_specialization_gap_mean": float(
            specialization[specialization["regime_type"] == "return_regime"]["specialization_gap"].mean()
        ),
        "vol_specialization_gap_mean": float(
            specialization[specialization["regime_type"] == "vol_regime"]["specialization_gap"].mean()
        ),
        "drawdown_specialization_gap_mean": float(
            specialization[specialization["regime_type"] == "drawdown_regime"]["specialization_gap"].mean()
        ),
        **weight_summary,
    }
    return {
        "summary": summary,
        "top_usage": top_usage,
        "full_usage": full_usage,
        "usage_by_regime": usage_by_regime,
        "specialization": specialization,
        "manifold": manifold,
    }


def build_interpretability_summary(
    artifact_pairs_df,
    context_cols=(),
    split="test",
    top_n=15,
):
    if artifact_pairs_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    cache = {}
    summary_rows = []
    regime_rows = []
    manifold_rows = []

    for row in artifact_pairs_df.itertuples(index=False):
        for label, artifact_col in [("static", "static_artifact_dir"), ("moving", "moving_artifact_dir")]:
            artifact_dir = getattr(row, artifact_col)
            if artifact_dir not in cache:
                cache[artifact_dir] = interpretability_report(artifact_dir, split=split, top_n=top_n)
            report = cache[artifact_dir]

            summary_row = {
                "label": label,
                "seed": getattr(row, "seed"),
                "n_prototypes": getattr(row, "n_prototypes"),
                **report["summary"],
            }
            for col in context_cols:
                summary_row[col] = getattr(row, col)
            summary_rows.append(summary_row)

            regime_df = report["specialization"].copy()
            regime_df["label"] = label
            regime_df["seed"] = getattr(row, "seed")
            regime_df["n_prototypes"] = getattr(row, "n_prototypes")
            for col in context_cols:
                regime_df[col] = getattr(row, col)
            regime_rows.append(regime_df)

            manifold_df = report["manifold"].copy()
            manifold_df["label"] = label
            manifold_df["seed"] = getattr(row, "seed")
            manifold_df["n_prototypes"] = getattr(row, "n_prototypes")
            for col in context_cols:
                manifold_df[col] = getattr(row, col)
            manifold_rows.append(manifold_df)

    return (
        pd.DataFrame(summary_rows),
        pd.concat(regime_rows, ignore_index=True) if regime_rows else pd.DataFrame(),
        pd.concat(manifold_rows, ignore_index=True) if manifold_rows else pd.DataFrame(),
    )
