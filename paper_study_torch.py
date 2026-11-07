"""Frozen confirmation, inference, and robustness workflow for the method paper."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_mutual_info_score, normalized_mutual_info_score
from sklearn.pipeline import Pipeline

from deephedging.conformal_protohedge_utils import conformal_quantile, find_repo_root
from deephedging.moving_prototypes_phase2_utils import (
    DEFAULT_INITIAL_FEATURES,
    phase2_variant_specs,
    run_bound_sensitivity_study,
    run_identifiability_audit,
    run_phase2_real_study,
    run_phase2_synthetic_study,
    run_prototype_count_sensitivity,
    run_rolling_origin_study,
    run_synthetic_training_condition_study,
    synthetic_environment_grid,
)
from deephedging.panel_data_pipeline import (
    episode_metadata,
    load_episode_dataset,
    parse_wrds_dates,
)
from deephedging.real_data_analysis_torch import code_fingerprint


PAPER_PROTOCOL_SCHEMA = "moving_protohedge.paper_protocol.v1"
READINESS_AMENDMENT_SCHEMA = "moving_protohedge.data_readiness_amendment.v1"
FOLLOWUP_PROTOCOL_SCHEMA = "moving_protohedge.post_confirmation_followup.v1"
ALL_TICKERS = ("SPY", "QQQ", "IWM", "XLF", "XLK", "XLE", "XLV", "TLT", "AAPL", "NVDA")
CONFIRMATION_TICKERS = ("SPY", "QQQ", "IWM", "XLF")
CONFIRMATION_SEEDS = (1234, 2025, 31415, 27182)
FOLLOWUP_NEW_SEEDS = (4242, 9001)
FOLLOWUP_ALL_SEEDS = CONFIRMATION_SEEDS + FOLLOWUP_NEW_SEEDS
CONFIRMATION_MODELS = (
    "vanilla",
    "proto_static",
    "moving_joint",
    "moving_strong_anchor",
)
FOLLOWUP_MODELS = CONFIRMATION_MODELS + (
    "moving_projection_frozen",
    "moving_manifold",
)
PRIMARY_CVAR_ALPHA = 0.05
MIN_PRIMARY_TAIL_OBSERVATIONS = 5
ORIGINAL_MIN_TEST_EPISODES = 100


def minimum_episodes_for_tail_observations(
    alpha=PRIMARY_CVAR_ALPHA,
    minimum_tail_observations=MIN_PRIMARY_TAIL_OBSERVATIONS,
):
    """Smallest sample whose exact empirical lower tail contains ``minimum`` rows."""
    alpha = float(alpha)
    minimum_tail_observations = int(minimum_tail_observations)
    if not 0.0 < alpha <= 1.0:
        raise ValueError("alpha must be in (0, 1]")
    if minimum_tail_observations < 1:
        raise ValueError("minimum_tail_observations must be positive")
    # ceil(alpha * n) >= m iff n > (m - 1) / alpha.
    return int(math.floor((minimum_tail_observations - 1) / alpha)) + 1


def empirical_tail_observations(n_episodes, alpha=PRIMARY_CVAR_ALPHA):
    """Number of observations used by the exact worst-ceil(alpha*n) estimator."""
    n_episodes = int(n_episodes)
    if n_episodes < 0:
        raise ValueError("n_episodes cannot be negative")
    return 0 if n_episodes == 0 else int(math.ceil(float(alpha) * n_episodes))


def structural_variant_specs():
    """Secondary variants that probe geometry and joint-identification effects."""
    specs = phase2_variant_specs(["proto_static", "moving_joint"])
    specs.extend(
        [
            {
                "name": "moving_projection_frozen",
                "description": "Move prototypes after freezing the learned projection at unfreeze",
                "baseline": "proto_static",
                "model": {
                    "proto_variant": "standard",
                    "learn_prototypes": True,
                    "projection_mode": "learned",
                },
                "training": {"projection_freeze_epoch": 5},
            },
            {
                "name": "moving_manifold",
                "description": "Move prototypes inside fixed local training-state convex hulls",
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
            },
        ]
    )
    return specs


def structural_control_specs():
    """Return only the two controls that isolate prototype-position movement."""
    wanted = {"moving_projection_frozen", "moving_manifold"}
    return [spec for spec in structural_variant_specs() if spec["name"] in wanted]


def followup_variant_specs():
    """Core variants plus the two prespecified post-confirmation controls."""
    return phase2_variant_specs() + structural_control_specs()


FROZEN_PAPER_PROTOCOL = {
    "schema": PAPER_PROTOCOL_SCHEMA,
    "research_questions": [
        "Do trainable prototype positions improve lower-tail hedging performance relative to fixed ProtoHedge?",
        "When movement changes performance, is it accompanied by coherent changes in prototype geometry, usage, and policy actions?",
        "Can a calibration-only conformal fallback limit unsafe authorization of moving ProtoHedge under stated assumptions?",
    ],
    "primary_outcome": {
        "name": "paired_cvar05_gap",
        "contrast": "moving_joint - proto_static",
        "definition": "CVaR05(moving net gain) - CVaR05(static net gain)",
        "direction": "higher_is_better",
        "estimator": "mean of exactly the worst ceil(0.05*n) episodes",
        "inference": "paired synchronized moving-block bootstrap",
        "block_length": 20,
        "confidence": 0.95,
        "bootstrap_repeats": 5000,
    },
    "secondary_outcomes": [
        {
            "name": "paired_mean_gain_gap",
            "definition": "mean moving net gain - mean static net gain",
            "direction": "higher_is_better",
        },
        {
            "name": "paired_premium_adjusted_error_rmse_gap",
            "definition": "RMSE(premium - liability + hedge PnL), moving - static, before costs",
            "direction": "lower_is_better",
        },
        {
            "name": "paired_transaction_cost_gap",
            "definition": "mean moving transaction cost - mean static transaction cost",
            "direction": "lower_is_better",
        },
        {
            "name": "paired_trade_bound_occupancy_gap",
            "definition": "moving - static fraction of actions within 5% of a trade bound",
            "direction": "descriptive",
        },
    ],
    "confirmation": {
        "models": list(CONFIRMATION_MODELS),
        "tickers": list(CONFIRMATION_TICKERS),
        "seeds": list(CONFIRMATION_SEEDS),
        "n_prototypes": 100,
        "epochs": 110,
        "batch_size": 64,
        "n_steps": 20,
        "objective": "OCE lower-tail CVaR05 with lambda=19",
        "split_dates": {
            "val": "2016-01-01",
            "analysis_train": "2019-01-01",
            "calibration": "2022-01-01",
            "test": "2025-01-01",
        },
    },
    "conformal_fallback": {
        "candidate": "moving_joint",
        "baseline": "proto_static",
        "miscoverage_alpha": 0.10,
        "underperformance_tolerance": 0.001,
        "unsafe_definition": "authorize moving when static gain - moving gain exceeds 0.001",
        "primary_method": "pooled_nonoverlap",
    },
    "robustness": {
        "rolling_endpoint_fractions": [0.70, 0.85, 1.0],
        "prototype_counts": [25, 50, 100, 200],
        "trade_bounds": [1.0, 2.5, 5.0, 10.0],
        "tickers": list(ALL_TICKERS),
    },
    "multiplicity": {
        "primary_candidate": "moving_joint",
        "secondary_model_contrast": "moving_strong_anchor - proto_static",
        "rule": "The strong-anchor and vanilla contrasts are secondary; do not relabel them as primary.",
    },
}


FROZEN_READINESS_AMENDMENT = {
    "schema": READINESS_AMENDMENT_SCHEMA,
    "amendment_id": "optionmetrics-2025-vendor-endpoint",
    "timing": "frozen before any corrected 2025 model outcome was opened",
    "reason": (
        "The WRDS IvyDB US web query available for this study ends on 2025-08-29. "
        "After outcome-blind fixed-contract construction, XLF has 94 valid test episodes "
        "and therefore misses the original round-number gate of 100 by six episodes."
    ),
    "original_readiness_gate": {
        "minimum_test_episodes": ORIGINAL_MIN_TEST_EPISODES,
        "statistical_basis": "round-number implementation safeguard",
    },
    "amended_readiness_gate": {
        "primary_tail_alpha": PRIMARY_CVAR_ALPHA,
        "minimum_tail_observations": MIN_PRIMARY_TAIL_OBSERVATIONS,
        "implied_minimum_test_episodes": minimum_episodes_for_tail_observations(),
        "definition": (
            "Every ticker must contribute at least five observations to the exact "
            "worst-ceil(0.05*n) empirical CVaR5 estimator."
        ),
    },
    "outcome_blinding": (
        "The amendment uses only quote availability and episode counts. No hedging gain, "
        "model score, test metric, or test diagnostic was inspected."
    ),
    "unchanged_protocol_elements": [
        "models",
        "tickers",
        "seeds",
        "prototype count",
        "training epochs",
        "objective",
        "primary contrast",
        "primary and secondary metrics",
        "bootstrap procedure",
        "conformal procedure",
    ],
}


POST_CONFIRMATION_FOLLOWUP = {
    "schema": FOLLOWUP_PROTOCOL_SCHEMA,
    "status": "secondary_post_confirmation_analysis",
    "timing": (
        "Specified after the frozen 2025 outcomes were examined; results from this "
        "study cannot replace or be described as the preregistered primary result."
    ),
    "purpose": [
        "quantify optimization-seed and context sensitivity",
        "audit the XLF static-model failure without outcome-driven retuning",
        "evaluate projection-frozen and local-convex-hull movement controls",
        "repair conformal eligibility and low-test-support reporting",
        "increase out-of-training temporal and cross-asset evidence where valid data permit",
    ],
    "target_tickers": list(ALL_TICKERS),
    "ticker_eligibility": (
        "Use every ticker with OptionMetrics through 2025-08-29, CRSP RET/DlyRet "
        "through that endpoint, and a current corrected v3 fixed-contract dataset."
    ),
    "existing_seeds": list(CONFIRMATION_SEEDS),
    "new_seeds": list(FOLLOWUP_NEW_SEEDS),
    "all_seeds": list(FOLLOWUP_ALL_SEEDS),
    "models": [
        "vanilla",
        "proto_static",
        "moving_joint",
        "moving_strong_anchor",
        "moving_projection_frozen",
        "moving_manifold",
    ],
    "training": {
        "epochs": 110,
        "batch_size": 64,
        "n_prototypes": 100,
        "n_steps": 20,
        "objective": "OCE lower-tail CVaR05 with lambda=19",
        "per_ticker_models": True,
        "simulated_training": False,
    },
    "evaluation": {
        "primary_preserved": "2025 frozen test remains unchanged",
        "secondary_extended_window": "2022-01-01 through 2025-08-29",
        "extended_window_warning": (
            "Calibration episodes increase precision for model-performance robustness, "
            "but are not a second untouched confirmation and remain calibration-only "
            "for conformal threshold construction."
        ),
    },
    "inference": {
        "time_resampling": "synchronized 20-start-date moving blocks",
        "optimization_resampling": "seed labels resampled as clusters across tickers",
        "sensitivity": ["leave-one-context", "leave-one-seed", "leave-one-ticker"],
    },
}


METRIC_DIRECTIONS = {
    "paired_cvar05_gap": "higher_is_better",
    "paired_mean_gain_gap": "higher_is_better",
    "paired_premium_adjusted_error_rmse_gap": "lower_is_better",
    "paired_transaction_cost_gap": "lower_is_better",
    "paired_trade_bound_occupancy_gap": "descriptive",
    "paired_trade_bound_touch_gap": "descriptive",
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


def protocol_sha256(protocol=None):
    payload = json.dumps(
        _jsonable(protocol or FROZEN_PAPER_PROTOCOL),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def readiness_amendment_sha256(amendment=None):
    payload = copy.deepcopy(amendment or FROZEN_READINESS_AMENDMENT)
    payload.pop("amendment_sha256", None)
    serialized = json.dumps(
        _jsonable(payload),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def followup_protocol_sha256(protocol=None):
    payload = copy.deepcopy(protocol or POST_CONFIRMATION_FOLLOWUP)
    payload.pop("protocol_sha256", None)
    serialized = json.dumps(
        _jsonable(payload),
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def freeze_paper_protocol(output_root, protocol=None):
    """Write an immutable protocol before any held-out evaluation is opened."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(protocol or FROZEN_PAPER_PROTOCOL)
    payload.pop("protocol_sha256", None)
    if payload.get("schema") != PAPER_PROTOCOL_SCHEMA:
        raise ValueError("Unknown paper protocol schema")
    payload["protocol_sha256"] = protocol_sha256(payload)
    path = output_root / "frozen_paper_protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != payload:
            raise ValueError(
                "The frozen paper protocol changed. Use a new output directory rather than overwriting it."
            )
    else:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(path)
    return payload, path


def freeze_readiness_amendment(output_root, amendment=None):
    """Persist the outcome-blind sample-readiness amendment before test evaluation."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / "frozen_data_readiness_amendment.json"
    payload = copy.deepcopy(amendment or FROZEN_READINESS_AMENDMENT)
    payload.pop("amendment_sha256", None)
    if payload.get("schema") != READINESS_AMENDMENT_SCHEMA:
        raise ValueError("Unknown data-readiness amendment schema")
    payload["amendment_sha256"] = readiness_amendment_sha256(payload)

    if path.exists():
        previous = json.loads(path.read_text())
        if previous != payload:
            raise ValueError(
                "The frozen data-readiness amendment changed. Use a new output "
                "directory rather than overwriting it."
            )
        return payload, path

    outcome_markers = [
        output_root / "test_partition_opened.json",
        output_root / "model_results.csv",
        output_root / "episode_diagnostics.csv",
    ]
    if any(marker.exists() for marker in outcome_markers):
        raise ValueError(
            "Cannot create a prospective data-readiness amendment after held-out "
            "evaluation artifacts exist."
        )
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2))
    temporary.replace(path)
    return payload, path


def freeze_followup_protocol(output_root, protocol=None):
    """Persist the explicitly post-confirmation secondary analysis plan."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    payload = copy.deepcopy(protocol or POST_CONFIRMATION_FOLLOWUP)
    payload.pop("protocol_sha256", None)
    if payload.get("schema") != FOLLOWUP_PROTOCOL_SCHEMA:
        raise ValueError("Unknown follow-up protocol schema")
    payload["protocol_sha256"] = followup_protocol_sha256(payload)
    path = output_root / "post_confirmation_followup_protocol.json"
    if path.exists():
        previous = json.loads(path.read_text())
        if previous != payload:
            raise ValueError(
                "The follow-up plan changed. Use a new output directory rather than "
                "mixing incompatible secondary analyses."
            )
    else:
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2))
        temporary.replace(path)
    return payload, path


def _corrected_data_paths(repo_root, tickers):
    base = Path(repo_root) / "Data" / "CORRECTED_PANEL"
    paths = {
        ticker: base / "episodes" / f"{ticker}_contract_episodes_v3.npz"
        for ticker in tickers
    }
    missing = [str(path) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Build the corrected fixed-contract datasets before training: " + ", ".join(missing)
        )
    return paths


def raw_spot_coverage(
    repo_root=None,
    tickers=CONFIRMATION_TICKERS,
    required_end="2025-08-29",
):
    """Preflight date coverage and distribution-inclusive CRSP return fields."""
    repo_root = find_repo_root(repo_root)
    rows = []
    required = pd.Timestamp(required_end)
    for ticker in tuple(tickers):
        path = repo_root / "Data" / "NEW DATA" / f"{ticker}_crsp.csv"
        if not path.exists():
            rows.append(
                {
                    "ticker": ticker,
                    "raw_spot_path": str(path),
                    "latest_raw_spot_date": pd.NaT,
                    "required_end": required,
                    "has_total_return": False,
                    "coverage_ok": False,
                }
            )
            continue
        columns = pd.read_csv(path, nrows=0).columns
        column_lookup = {str(column).lower(): column for column in columns}
        date_column = column_lookup.get("date") or column_lookup.get("dlycaldt")
        if date_column is None:
            raise KeyError(f"No CRSP date column found in {path}")
        has_total_return = "ret" in column_lookup or "dlyret" in column_lookup
        dates = pd.read_csv(path, usecols=[date_column])[date_column]
        latest = parse_wrds_dates(dates).max()
        rows.append(
            {
                "ticker": ticker,
                "raw_spot_path": str(path),
                "latest_raw_spot_date": latest,
                "required_end": required,
                "has_total_return": bool(has_total_return),
                "coverage_ok": bool(
                    pd.notna(latest) and latest >= required and has_total_return
                ),
            }
        )
    return pd.DataFrame(rows)


def raw_confirmation_spot_coverage(repo_root=None, required_end="2025-08-29"):
    return raw_spot_coverage(
        repo_root=repo_root,
        tickers=CONFIRMATION_TICKERS,
        required_end=required_end,
    )


def corrected_coverage_report(
    repo_root=None,
    tickers=CONFIRMATION_TICKERS,
    min_test_episodes=None,
    tail_alpha=PRIMARY_CVAR_ALPHA,
    minimum_tail_observations=MIN_PRIMARY_TAIL_OBSERVATIONS,
):
    """Verify that every dataset can estimate the prespecified empirical tail."""
    repo_root = find_repo_root(repo_root)
    if min_test_episodes is None:
        min_test_episodes = minimum_episodes_for_tail_observations(
            tail_alpha,
            minimum_tail_observations,
        )
    paths = _corrected_data_paths(repo_root, tuple(tickers))
    test_start = pd.Timestamp(
        FROZEN_PAPER_PROTOCOL["confirmation"]["split_dates"]["test"]
    )
    rows = []
    for ticker, path in paths.items():
        dataset = load_episode_dataset(path)
        metadata = episode_metadata(dataset)
        hedge_return_source = str(dataset["hedge_return_source"].item())
        test = metadata[pd.to_datetime(metadata["start_date"]) >= test_start]
        n_test_episodes = int(len(test))
        n_tail_observations = empirical_tail_observations(
            n_test_episodes,
            tail_alpha,
        )
        rows.append(
            {
                "ticker": ticker,
                "data_path": str(path),
                "latest_episode_start": pd.to_datetime(metadata["start_date"]).max(),
                "latest_episode_end": pd.to_datetime(metadata["end_date"]).max(),
                "test_start": test_start,
                "n_test_episodes": n_test_episodes,
                "minimum_required": int(min_test_episodes),
                "tail_alpha": float(tail_alpha),
                "n_tail_observations": n_tail_observations,
                "minimum_tail_observations": int(minimum_tail_observations),
                "hedge_return_source": hedge_return_source,
                "coverage_ok": (
                    n_test_episodes >= int(min_test_episodes)
                    and n_tail_observations >= int(minimum_tail_observations)
                    and hedge_return_source == "crsp_total_return"
                ),
            }
        )
    return pd.DataFrame(rows)


def confirmation_coverage_report(
    repo_root=None,
    min_test_episodes=None,
    tail_alpha=PRIMARY_CVAR_ALPHA,
    minimum_tail_observations=MIN_PRIMARY_TAIL_OBSERVATIONS,
):
    """Verify that every confirmation asset genuinely reaches the frozen test."""
    return corrected_coverage_report(
        repo_root=repo_root,
        tickers=CONFIRMATION_TICKERS,
        min_test_episodes=min_test_episodes,
        tail_alpha=tail_alpha,
        minimum_tail_observations=minimum_tail_observations,
    )


def empirical_panel_readiness(
    repo_root=None,
    tickers=ALL_TICKERS,
    required_end="2025-08-29",
):
    """Report why each requested ticker is or is not eligible for paper runs."""
    repo_root = find_repo_root(repo_root)
    required = pd.Timestamp(required_end)
    spot = raw_spot_coverage(repo_root, tickers=tickers, required_end=required_end)
    spot = spot.set_index("ticker")
    rows = []
    for ticker_value in tickers:
        ticker = str(ticker_value).upper()
        option_path = repo_root / "Data" / "NEW DATA" / f"{ticker}_options.csv"
        option_latest = pd.NaT
        if option_path.exists():
            columns = pd.read_csv(option_path, nrows=0).columns
            lookup = {str(column).lower(): column for column in columns}
            date_column = lookup.get("date") or lookup.get("quotedate")
            if date_column is not None:
                with open(option_path, "rb") as handle:
                    handle.seek(0, 2)
                    file_size = handle.tell()
                    handle.seek(max(0, file_size - 65536))
                    tail_lines = handle.read().decode("utf-8", errors="replace").splitlines()
                if tail_lines:
                    last_values = next(csv.reader([tail_lines[-1]]))
                    date_position = list(columns).index(date_column)
                    if date_position < len(last_values):
                        option_latest = parse_wrds_dates(
                            pd.Series([last_values[date_position]])
                        ).iloc[0]
        option_coverage_ok = bool(
            pd.notna(option_latest) and option_latest >= required
        )

        episode_path = (
            repo_root
            / "Data"
            / "CORRECTED_PANEL"
            / "episodes"
            / f"{ticker}_contract_episodes_v3.npz"
        )
        clean_spot_path = (
            repo_root
            / "Data"
            / "CORRECTED_PANEL"
            / "clean_spot"
            / f"{ticker}_clean_spot_v3.csv"
        )
        raw_spot_path = Path(spot.loc[ticker, "raw_spot_path"])
        corrected_exists = episode_path.exists() and clean_spot_path.exists()
        corrected_stale = False
        if corrected_exists and raw_spot_path.exists() and option_path.exists():
            newest_input = max(raw_spot_path.stat().st_mtime_ns, option_path.stat().st_mtime_ns)
            oldest_output = min(
                episode_path.stat().st_mtime_ns,
                clean_spot_path.stat().st_mtime_ns,
            )
            corrected_stale = newest_input > oldest_output

        corrected_error = ""
        hedge_return_source = ""
        latest_episode_start = pd.NaT
        latest_episode_end = pd.NaT
        n_episodes = 0
        n_extended_episodes = 0
        n_test_episodes = 0
        n_tail_observations = 0
        if corrected_exists:
            try:
                dataset = load_episode_dataset(episode_path)
                metadata = episode_metadata(dataset)
                starts = pd.to_datetime(metadata["start_date"])
                hedge_return_source = str(dataset["hedge_return_source"].item())
                latest_episode_start = starts.max()
                latest_episode_end = pd.to_datetime(metadata["end_date"]).max()
                n_episodes = int(len(metadata))
                n_extended_episodes = int((starts >= pd.Timestamp("2022-01-01")).sum())
                n_test_episodes = int((starts >= pd.Timestamp("2025-01-01")).sum())
                n_tail_observations = empirical_tail_observations(n_test_episodes)
            except (KeyError, OSError, TypeError, ValueError) as error:
                corrected_error = str(error)

        raw_spot_ok = bool(spot.loc[ticker, "coverage_ok"])
        corrected_content_ok = bool(
            corrected_exists
            and not corrected_error
            and hedge_return_source == "crsp_total_return"
            and n_tail_observations >= MIN_PRIMARY_TAIL_OBSERVATIONS
        )
        raw_ready = raw_spot_ok and option_coverage_ok
        needs_corrected_build = bool(
            raw_ready and (not corrected_content_ok or corrected_stale)
        )
        eligible = bool(raw_ready and corrected_content_ok and not corrected_stale)
        reasons = []
        if not raw_spot_path.exists():
            reasons.append("missing CRSP file")
        elif not bool(spot.loc[ticker, "has_total_return"]):
            reasons.append("CRSP RET/DlyRet missing")
        elif pd.isna(spot.loc[ticker, "latest_raw_spot_date"]) or pd.Timestamp(
            spot.loc[ticker, "latest_raw_spot_date"]
        ) < required:
            reasons.append("CRSP ends before required endpoint")
        if not option_path.exists():
            reasons.append("missing OptionMetrics file")
        elif not option_coverage_ok:
            reasons.append("OptionMetrics ends before required endpoint")
        if raw_ready and not corrected_exists:
            reasons.append("corrected v3 dataset not built")
        if corrected_stale:
            reasons.append("corrected v3 dataset is older than a raw input")
        if corrected_error:
            reasons.append(f"corrected v3 load error: {corrected_error}")
        if corrected_exists and hedge_return_source not in ("", "crsp_total_return"):
            reasons.append("corrected hedge returns are not CRSP total returns")
        if corrected_exists and n_tail_observations < MIN_PRIMARY_TAIL_OBSERVATIONS:
            reasons.append("too few 2025 episodes for five CVaR5 tail observations")
        rows.append(
            {
                "ticker": ticker,
                "latest_raw_spot_date": spot.loc[ticker, "latest_raw_spot_date"],
                "has_total_return": bool(spot.loc[ticker, "has_total_return"]),
                "latest_raw_option_date": option_latest,
                "raw_ready": raw_ready,
                "corrected_exists": corrected_exists,
                "corrected_stale": corrected_stale,
                "needs_corrected_build": needs_corrected_build,
                "hedge_return_source": hedge_return_source,
                "n_episodes": n_episodes,
                "n_extended_2022_2025": n_extended_episodes,
                "n_test_2025": n_test_episodes,
                "n_test_tail_observations": n_tail_observations,
                "latest_episode_start": latest_episode_start,
                "latest_episode_end": latest_episode_end,
                "eligible": eligible,
                "ineligible_reason": "; ".join(reasons),
            }
        )
    return pd.DataFrame(rows)


def eligible_followup_tickers(repo_root=None, tickers=ALL_TICKERS):
    readiness = empirical_panel_readiness(repo_root, tickers=tickers)
    return tuple(readiness.loc[readiness["eligible"], "ticker"].tolist())


def confirmation_completeness(results, diagnostics):
    expected_models = set(CONFIRMATION_MODELS)
    expected_tickers = set(CONFIRMATION_TICKERS)
    expected_seeds = set(CONFIRMATION_SEEDS)
    expected_splits = {"analysis_train", "calibration", "test"}
    expected = {
        (ticker, seed, model, split)
        for ticker in expected_tickers
        for seed in expected_seeds
        for model in expected_models
        for split in expected_splits
    }
    observed = set()
    if results is not None and not results.empty:
        observed = set(
            results[["ticker", "seed", "model", "split"]]
            .itertuples(index=False, name=None)
        )
    missing = sorted(expected - observed)
    diagnostic_expected = {
        (ticker, seed, model, split)
        for ticker in expected_tickers
        for seed in expected_seeds
        for model in expected_models
        for split in expected_splits
    }
    diagnostic_observed = set()
    duplicate_diagnostic_rows = 0
    inconsistent_diagnostic_counts = []
    if diagnostics is not None and not diagnostics.empty:
        diagnostic_keys = [
            "ticker",
            "seed",
            "model",
            "split",
            "episode_index",
        ]
        duplicate_diagnostic_rows = int(
            diagnostics.duplicated(diagnostic_keys, keep=False).sum()
        )
        diagnostic_observed = set(
            diagnostics[["ticker", "seed", "model", "split"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        counts = (
            diagnostics.groupby(["ticker", "seed", "split", "model"])[
                "episode_index"
            ]
            .nunique()
            .unstack("model")
        )
        for context, row in counts.iterrows():
            present = row.dropna()
            if len(present) != len(expected_models) or present.nunique() != 1:
                inconsistent_diagnostic_counts.append(
                    {
                        "ticker": context[0],
                        "seed": int(context[1]),
                        "split": context[2],
                        "counts": {
                            str(model): int(value)
                            for model, value in present.items()
                        },
                    }
                )
    diagnostics_complete = (
        diagnostic_expected.issubset(diagnostic_observed)
        and duplicate_diagnostic_rows == 0
        and not inconsistent_diagnostic_counts
    )
    return {
        "expected_result_groups": len(expected),
        "observed_result_groups": len(expected & observed),
        "missing_result_groups": missing,
        "expected_diagnostic_groups": len(diagnostic_expected),
        "observed_diagnostic_groups": len(diagnostic_expected & diagnostic_observed),
        "missing_diagnostic_groups": sorted(diagnostic_expected - diagnostic_observed),
        "duplicate_diagnostic_rows": duplicate_diagnostic_rows,
        "inconsistent_diagnostic_counts": inconsistent_diagnostic_counts,
        "complete": not missing and diagnostics_complete,
    }


def merge_followup_outputs(*studies):
    """Merge disjoint checkpointed study outputs and reject accidental overlap."""
    result_frames = []
    diagnostic_frames = []
    for study in studies:
        if study is None:
            continue
        if isinstance(study, dict):
            result, diagnostic = study.get("results"), study.get("diagnostics")
        else:
            result, diagnostic = study
        if result is not None and not result.empty:
            result_frames.append(result.copy())
        if diagnostic is not None and not diagnostic.empty:
            diagnostic_frames.append(diagnostic.copy())
    results = (
        pd.concat(result_frames, ignore_index=True, sort=False)
        if result_frames
        else pd.DataFrame()
    )
    diagnostics = (
        pd.concat(diagnostic_frames, ignore_index=True, sort=False)
        if diagnostic_frames
        else pd.DataFrame()
    )
    if not results.empty:
        result_keys = ["ticker", "seed", "model", "split"]
        duplicates = results.duplicated(result_keys, keep=False)
        if duplicates.any():
            records = results.loc[duplicates, result_keys].drop_duplicates().to_dict("records")
            raise ValueError(f"Follow-up result sources overlap: {records[:10]}")
    if not diagnostics.empty:
        diagnostic_keys = ["ticker", "seed", "model", "split", "episode_index"]
        duplicates = diagnostics.duplicated(diagnostic_keys, keep=False)
        if duplicates.any():
            records = (
                diagnostics.loc[duplicates, diagnostic_keys]
                .drop_duplicates()
                .head(10)
                .to_dict("records")
            )
            raise ValueError(f"Follow-up diagnostic sources overlap: {records}")
    return results, diagnostics


def followup_completeness(results, diagnostics, *, tickers):
    """Check the six-model, six-seed, three-split follow-up matrix."""
    tickers = {str(ticker).upper() for ticker in tickers}
    expected = {
        (ticker, seed, model, split)
        for ticker in tickers
        for seed in FOLLOWUP_ALL_SEEDS
        for model in FOLLOWUP_MODELS
        for split in ("analysis_train", "calibration", "test")
    }
    observed_results = set()
    if results is not None and not results.empty:
        observed_results = set(
            results[["ticker", "seed", "model", "split"]].itertuples(
                index=False, name=None
            )
        )
    observed_diagnostics = set()
    duplicate_rows = 0
    if diagnostics is not None and not diagnostics.empty:
        observed_diagnostics = set(
            diagnostics[["ticker", "seed", "model", "split"]]
            .drop_duplicates()
            .itertuples(index=False, name=None)
        )
        duplicate_rows = int(
            diagnostics.duplicated(
                ["ticker", "seed", "model", "split", "episode_index"],
                keep=False,
            ).sum()
        )
    missing_results = sorted(expected - observed_results)
    missing_diagnostics = sorted(expected - observed_diagnostics)
    return {
        "tickers": sorted(tickers),
        "models": list(FOLLOWUP_MODELS),
        "seeds": list(FOLLOWUP_ALL_SEEDS),
        "expected_groups": len(expected),
        "observed_result_groups": len(expected & observed_results),
        "observed_diagnostic_groups": len(expected & observed_diagnostics),
        "missing_result_groups": missing_results,
        "missing_diagnostic_groups": missing_diagnostics,
        "duplicate_diagnostic_rows": duplicate_rows,
        "complete": not missing_results and not missing_diagnostics and duplicate_rows == 0,
    }


def run_frozen_confirmation(
    *,
    repo_root=None,
    output_root=".deephedging_real_runs/paper_confirmation_v2",
    open_test=False,
):
    """Run exactly the frozen four-model, four-ticker, four-seed confirmation."""
    if not open_test:
        raise ValueError(
            "Confirmation opens the untouched test partition. Set open_test=True only after accepting the frozen protocol."
        )
    repo_root = find_repo_root(repo_root)
    output_root = (repo_root / output_root).resolve()
    protocol, _ = freeze_paper_protocol(output_root)
    readiness_amendment, _ = freeze_readiness_amendment(output_root)
    raw_coverage = raw_confirmation_spot_coverage(repo_root)
    raw_coverage.to_csv(output_root / "confirmation_raw_spot_coverage.csv", index=False)
    if not raw_coverage["coverage_ok"].all():
        failed = raw_coverage.loc[~raw_coverage["coverage_ok"], "ticker"].tolist()
        raise ValueError(
            "Raw spot data lack the frozen endpoint and/or RET/DlyRet for "
            f"{failed}. Refresh those CRSP files through at least August 2025 with "
            "daily total returns before training."
        )
    _corrected_data_paths(repo_root, CONFIRMATION_TICKERS)
    coverage = confirmation_coverage_report(repo_root)
    coverage.to_csv(output_root / "confirmation_data_coverage.csv", index=False)
    if not coverage["coverage_ok"].all():
        failed = coverage.loc[
            ~coverage["coverage_ok"],
            [
                "ticker",
                "n_test_episodes",
                "minimum_required",
                "n_tail_observations",
                "minimum_tail_observations",
            ],
        ].to_dict("records")
        raise ValueError(
            "Frozen 2025 confirmation coverage does not satisfy the amended "
            f"empirical-tail readiness rule: {failed}."
        )
    marker = output_root / "test_partition_opened.json"
    marker_payload = {
        "protocol_sha256": protocol["protocol_sha256"],
        "readiness_amendment_sha256": readiness_amendment["amendment_sha256"],
        "code_sha256": code_fingerprint(repo_root),
        "test_start": protocol["confirmation"]["split_dates"]["test"],
        "purpose": "single frozen confirmation evaluation",
    }
    if marker.exists() and json.loads(marker.read_text()) != marker_payload:
        raise ValueError("The test-opening marker does not match the frozen protocol")
    marker.write_text(json.dumps(marker_payload, indent=2))

    results, diagnostics = run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root,
        tickers=CONFIRMATION_TICKERS,
        seeds=CONFIRMATION_SEEDS,
        variants=phase2_variant_specs(),
        epochs=110,
        batch_size=64,
        n_prototypes=100,
        n_steps=20,
        include_vanilla=True,
        score_splits=("analysis_train", "calibration", "test"),
        diagnostic_splits=("analysis_train", "calibration", "test"),
    )
    completeness = confirmation_completeness(results, diagnostics)
    (output_root / "confirmation_completeness.json").write_text(
        json.dumps(_jsonable(completeness), indent=2)
    )
    if not completeness["complete"]:
        print("Confirmation is checkpointed but incomplete; rerun the same cell to resume.")
    return results, diagnostics, completeness


def _expected_shortfall(values, alpha=0.05):
    values = np.asarray(values, dtype=float).reshape(-1)
    if len(values) == 0:
        return np.nan
    k = max(1, int(np.ceil(float(alpha) * len(values))))
    return float(np.sort(values)[:k].mean())


def _paired_context_frames(diagnostics, candidate, baseline, split):
    selected = diagnostics[diagnostics["split"].eq(split)].copy()
    required = {
        "ticker",
        "seed",
        "model",
        "episode_index",
        "start_date",
        "gains",
        "premium_adjusted_hedging_error",
        "cost",
        "trade_bound_occupancy",
        "path_touches_trade_bound",
    }
    missing = required.difference(selected.columns)
    if missing:
        raise ValueError(f"Diagnostics are missing paired-inference columns: {sorted(missing)}")
    frames = {}
    value_columns = [
        "gains",
        "premium_adjusted_hedging_error",
        "cost",
        "trade_bound_occupancy",
        "path_touches_trade_bound",
    ]
    keys = ["ticker", "seed", "episode_index", "start_date"]
    for (ticker, seed), group in selected.groupby(["ticker", "seed"], sort=True):
        moving = group[group["model"].eq(candidate)][keys + value_columns].copy()
        static = group[group["model"].eq(baseline)][keys + value_columns].copy()
        if moving.empty or static.empty:
            continue
        if len(moving) != len(static):
            raise ValueError(
                f"Unbalanced diagnostics for {ticker}, seed={seed}: "
                f"{candidate} has {len(moving)} rows and {baseline} has {len(static)}"
            )
        paired = moving.merge(
            static,
            on=keys,
            suffixes=("_candidate", "_baseline"),
            validate="one_to_one",
        ).sort_values("start_date")
        if len(paired) != len(moving):
            raise ValueError(
                f"Episode keys do not match for {ticker}, seed={seed}, "
                f"{candidate} versus {baseline}"
            )
        paired["start_date"] = pd.to_datetime(paired["start_date"])
        if not paired.empty:
            frames[(str(ticker), int(seed))] = paired.reset_index(drop=True)
    if not frames:
        raise ValueError(f"No paired {candidate} versus {baseline} diagnostics for {split}")
    return frames


def _paired_metrics(frame):
    candidate_gain = frame["gains_candidate"].to_numpy(dtype=float)
    baseline_gain = frame["gains_baseline"].to_numpy(dtype=float)
    candidate_error = frame[
        "premium_adjusted_hedging_error_candidate"
    ].to_numpy(dtype=float)
    baseline_error = frame[
        "premium_adjusted_hedging_error_baseline"
    ].to_numpy(dtype=float)
    return {
        "paired_cvar05_gap": _expected_shortfall(candidate_gain)
        - _expected_shortfall(baseline_gain),
        "paired_mean_gain_gap": float(np.mean(candidate_gain - baseline_gain)),
        "paired_premium_adjusted_error_rmse_gap": float(
            np.sqrt(np.mean(np.square(candidate_error)))
            - np.sqrt(np.mean(np.square(baseline_error)))
        ),
        "paired_transaction_cost_gap": float(
            frame["cost_candidate"].mean() - frame["cost_baseline"].mean()
        ),
        "paired_trade_bound_occupancy_gap": float(
            frame["trade_bound_occupancy_candidate"].mean()
            - frame["trade_bound_occupancy_baseline"].mean()
        ),
        "paired_trade_bound_touch_gap": float(
            frame["path_touches_trade_bound_candidate"].mean()
            - frame["path_touches_trade_bound_baseline"].mean()
        ),
    }


def moving_block_positions(n_positions, block_length, rng):
    """Sample a non-circular moving-block bootstrap sequence of length n."""
    n_positions = int(n_positions)
    block_length = int(block_length)
    if n_positions < 2:
        raise ValueError("Moving-block bootstrap needs at least two ordered dates")
    if block_length < 1:
        raise ValueError("block_length must be positive")
    block_length = min(block_length, n_positions)
    n_blocks = int(np.ceil(n_positions / block_length))
    starts = rng.integers(0, n_positions - block_length + 1, size=n_blocks)
    positions = np.concatenate(
        [np.arange(start, start + block_length, dtype=np.int64) for start in starts]
    )
    return positions[:n_positions]


def paired_moving_block_bootstrap(
    diagnostics,
    *,
    candidates=("moving_joint", "moving_strong_anchor"),
    baseline="proto_static",
    split="test",
    block_length=20,
    repeats=5000,
    confidence=0.95,
    random_state=20260806,
    output_root=None,
):
    """Recompute paired nonlinear metrics inside synchronized calendar blocks.

    A single resampled start-date sequence is shared by all tickers and seeds in
    each draw. This preserves seed dependence and much of contemporaneous
    cross-asset dependence rather than pretending all episode rows are IID.
    """
    rng = np.random.default_rng(int(random_state))
    alpha = 1.0 - float(confidence)
    summary_rows = []
    context_rows = []
    draw_frames = []
    for candidate in candidates:
        contexts = _paired_context_frames(diagnostics, candidate, baseline, split)
        all_dates = np.asarray(
            sorted(
                set().union(
                    *[set(frame["start_date"].tolist()) for frame in contexts.values()]
                )
            ),
            dtype="datetime64[ns]",
        )
        if len(all_dates) <= int(block_length):
            raise ValueError(
                f"Only {len(all_dates)} dates are available for block length {block_length}"
            )
        date_lookup = {
            key: {
                np.datetime64(date, "ns"): index
                for index, date in enumerate(frame["start_date"].to_numpy(dtype="datetime64[ns]"))
            }
            for key, frame in contexts.items()
        }
        observed_by_context = {}
        for (ticker, seed), frame in contexts.items():
            metrics = _paired_metrics(frame)
            observed_by_context[(ticker, seed)] = metrics
            context_rows.extend(
                {
                    "candidate": candidate,
                    "baseline": baseline,
                    "split": split,
                    "ticker": ticker,
                    "seed": seed,
                    "metric": metric,
                    "estimate": value,
                    "n_episodes": len(frame),
                }
                for metric, value in metrics.items()
            )

        metric_names = list(METRIC_DIRECTIONS)
        draws = {metric: np.empty(int(repeats), dtype=float) for metric in metric_names}
        for repeat in range(int(repeats)):
            positions = moving_block_positions(len(all_dates), block_length, rng)
            sampled_dates = all_dates[positions]
            context_metrics = []
            for key, frame in contexts.items():
                lookup = date_lookup[key]
                row_positions = [lookup[date] for date in sampled_dates if date in lookup]
                if len(row_positions) < 2:
                    continue
                context_metrics.append(_paired_metrics(frame.iloc[row_positions]))
            if not context_metrics:
                raise RuntimeError("A bootstrap draw contained no paired contexts")
            for metric in metric_names:
                draws[metric][repeat] = float(
                    np.mean([item[metric] for item in context_metrics])
                )
        for metric in metric_names:
            observed = float(
                np.mean([item[metric] for item in observed_by_context.values()])
            )
            values = draws[metric]
            direction = METRIC_DIRECTIONS[metric]
            if direction == "higher_is_better":
                favorable_probability = float(np.mean(values > 0.0))
            elif direction == "lower_is_better":
                favorable_probability = float(np.mean(values < 0.0))
            else:
                favorable_probability = np.nan
            summary_rows.append(
                {
                    "candidate": candidate,
                    "baseline": baseline,
                    "split": split,
                    "metric": metric,
                    "direction": direction,
                    "estimate": observed,
                    "ci_low": float(np.quantile(values, alpha / 2.0)),
                    "ci_high": float(np.quantile(values, 1.0 - alpha / 2.0)),
                    "bootstrap_probability_favorable": favorable_probability,
                    "block_length": int(block_length),
                    "bootstrap_repeats": int(repeats),
                    "n_calendar_dates": int(len(all_dates)),
                    "n_ticker_seed_contexts": int(len(contexts)),
                }
            )
        draw_frames.append(
            pd.DataFrame(
                {
                    "candidate": candidate,
                    "repeat": np.arange(int(repeats)),
                    **draws,
                }
            )
        )
    result = {
        "summary": pd.DataFrame(summary_rows),
        "contexts": pd.DataFrame(context_rows),
        "draws": pd.concat(draw_frames, ignore_index=True),
    }
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        result["summary"].to_csv(output_root / "paired_block_bootstrap_summary.csv", index=False)
        result["contexts"].to_csv(output_root / "paired_context_estimates.csv", index=False)
        result["draws"].to_csv(output_root / "paired_block_bootstrap_draws.csv", index=False)
    return result


def seed_aware_paired_block_bootstrap(
    diagnostics,
    *,
    candidates=("moving_joint", "moving_strong_anchor"),
    baseline="proto_static",
    split="test",
    block_length=20,
    repeats=5000,
    confidence=0.95,
    random_state=20260812,
    output_root=None,
):
    """Resample optimization seeds as clusters and market dates in blocks.

    A sampled seed label carries all of its ticker fits together. Calendar blocks
    are synchronized across every sampled context, preserving contemporaneous
    cross-asset dependence while adding optimization-seed uncertainty that the
    fixed-seed bootstrap intentionally omits.
    """
    if int(repeats) < 1:
        raise ValueError("repeats must be positive")
    rng = np.random.default_rng(int(random_state))
    interval_alpha = 1.0 - float(confidence)
    summary_rows = []
    context_rows = []
    leave_one_out_rows = []
    draw_frames = []
    for candidate in candidates:
        contexts = _paired_context_frames(diagnostics, candidate, baseline, split)
        seeds = np.asarray(sorted({key[1] for key in contexts}), dtype=np.int64)
        tickers = sorted({key[0] for key in contexts})
        all_dates = np.asarray(
            sorted(
                set().union(
                    *[set(frame["start_date"].tolist()) for frame in contexts.values()]
                )
            ),
            dtype="datetime64[ns]",
        )
        if len(all_dates) <= int(block_length):
            raise ValueError(
                f"Only {len(all_dates)} dates are available for block length {block_length}"
            )
        calendar_row_lookup = {}
        for key, frame in contexts.items():
            lookup = np.full(len(all_dates), -1, dtype=np.int64)
            context_dates = frame["start_date"].to_numpy(dtype="datetime64[ns]")
            calendar_positions = np.searchsorted(all_dates, context_dates)
            lookup[calendar_positions] = np.arange(len(frame), dtype=np.int64)
            calendar_row_lookup[key] = lookup
        observed_by_context = {
            key: _paired_metrics(frame) for key, frame in contexts.items()
        }
        for (ticker, seed), metrics in observed_by_context.items():
            context_rows.extend(
                {
                    "candidate": candidate,
                    "baseline": baseline,
                    "split": split,
                    "ticker": ticker,
                    "seed": seed,
                    "metric": metric,
                    "estimate": value,
                    "n_episodes": len(contexts[(ticker, seed)]),
                }
                for metric, value in metrics.items()
            )

        metric_names = list(METRIC_DIRECTIONS)
        full_estimate = {
            metric: float(
                np.mean([values[metric] for values in observed_by_context.values()])
            )
            for metric in metric_names
        }
        omissions = []
        omissions.extend(
            (
                "context",
                f"{ticker}|{seed}",
                {key for key in contexts if key != (ticker, seed)},
            )
            for ticker, seed in sorted(contexts)
        )
        omissions.extend(
            (
                "seed",
                str(seed),
                {key for key in contexts if key[1] != seed},
            )
            for seed in seeds
        )
        omissions.extend(
            (
                "ticker",
                ticker,
                {key for key in contexts if key[0] != ticker},
            )
            for ticker in tickers
        )
        for omission_level, omitted, remaining in omissions:
            if not remaining:
                continue
            for metric in metric_names:
                estimate = float(
                    np.mean([observed_by_context[key][metric] for key in remaining])
                )
                leave_one_out_rows.append(
                    {
                        "candidate": candidate,
                        "baseline": baseline,
                        "split": split,
                        "omission_level": omission_level,
                        "omitted": omitted,
                        "metric": metric,
                        "full_estimate": full_estimate[metric],
                        "leave_one_out_estimate": estimate,
                        "change_from_full": estimate - full_estimate[metric],
                        "n_remaining_contexts": len(remaining),
                    }
                )

        draws = {metric: np.empty(int(repeats), dtype=float) for metric in metric_names}
        for repeat in range(int(repeats)):
            sampled_calendar_positions = moving_block_positions(
                len(all_dates), block_length, rng
            )
            sampled_seeds = rng.choice(seeds, size=len(seeds), replace=True)
            sampled_context_metrics = []
            for sampled_seed in sampled_seeds:
                for ticker in tickers:
                    key = (ticker, int(sampled_seed))
                    if key not in contexts:
                        continue
                    positions = calendar_row_lookup[key][sampled_calendar_positions]
                    positions = positions[positions >= 0]
                    if len(positions) >= 2:
                        sampled_context_metrics.append(
                            _paired_metrics(contexts[key].iloc[positions])
                        )
            if not sampled_context_metrics:
                raise RuntimeError("A seed-aware bootstrap draw contained no paired contexts")
            for metric in metric_names:
                draws[metric][repeat] = float(
                    np.mean([values[metric] for values in sampled_context_metrics])
                )

        for metric in metric_names:
            values = draws[metric]
            direction = METRIC_DIRECTIONS[metric]
            favorable = np.nan
            if direction == "higher_is_better":
                favorable = float(np.mean(values > 0.0))
            elif direction == "lower_is_better":
                favorable = float(np.mean(values < 0.0))
            summary_rows.append(
                {
                    "candidate": candidate,
                    "baseline": baseline,
                    "split": split,
                    "metric": metric,
                    "direction": direction,
                    "estimate": full_estimate[metric],
                    "ci_low": float(np.quantile(values, interval_alpha / 2.0)),
                    "ci_high": float(
                        np.quantile(values, 1.0 - interval_alpha / 2.0)
                    ),
                    "bootstrap_probability_favorable": favorable,
                    "block_length": int(block_length),
                    "bootstrap_repeats": int(repeats),
                    "n_calendar_dates": int(len(all_dates)),
                    "n_seeds": int(len(seeds)),
                    "n_tickers": int(len(tickers)),
                    "n_ticker_seed_contexts": int(len(contexts)),
                    "resampling": "seed clusters plus synchronized moving date blocks",
                }
            )
        draw_frames.append(
            pd.DataFrame(
                {
                    "candidate": candidate,
                    "repeat": np.arange(int(repeats)),
                    **draws,
                }
            )
        )

    result = {
        "summary": pd.DataFrame(summary_rows),
        "contexts": pd.DataFrame(context_rows),
        "leave_one_out": pd.DataFrame(leave_one_out_rows),
        "draws": pd.concat(draw_frames, ignore_index=True),
    }
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        result["summary"].to_csv(output_root / "seed_aware_bootstrap_summary.csv", index=False)
        result["contexts"].to_csv(output_root / "seed_aware_context_estimates.csv", index=False)
        result["leave_one_out"].to_csv(
            output_root / "leave_one_context_seed_ticker.csv", index=False
        )
        result["draws"].to_csv(output_root / "seed_aware_bootstrap_draws.csv", index=False)
    return result


def combine_out_of_training_splits(
    diagnostics,
    *,
    source_splits=("calibration", "test"),
    label="extended_2022_2025",
):
    """Create a secondary evaluation window without altering source split labels."""
    selected = diagnostics[diagnostics["split"].isin(source_splits)].copy()
    if selected.empty:
        raise ValueError(f"No diagnostics found for source splits {source_splits}")
    selected["source_split"] = selected["split"]
    selected["split"] = str(label)
    keys = ["ticker", "seed", "model", "episode_index"]
    if selected.duplicated(keys).any():
        raise ValueError("Combined evaluation window contains duplicate episode keys")
    return selected.reset_index(drop=True)


def paired_calendar_period_sensitivity(
    diagnostics,
    *,
    candidates=("moving_joint", "moving_strong_anchor"),
    baseline="proto_static",
    split="extended_2022_2025",
    output_root=None,
):
    """Estimate paired effects separately by calendar year and context."""
    context_rows = []
    for candidate in candidates:
        contexts = _paired_context_frames(diagnostics, candidate, baseline, split)
        for (ticker, seed), frame in contexts.items():
            periods = pd.to_datetime(frame["start_date"]).dt.year
            for year, period_frame in frame.groupby(periods, sort=True):
                if len(period_frame) < 2:
                    continue
                context_rows.extend(
                    {
                        "candidate": candidate,
                        "baseline": baseline,
                        "split": split,
                        "year": int(year),
                        "ticker": ticker,
                        "seed": int(seed),
                        "metric": metric,
                        "estimate": estimate,
                        "n_episodes": int(len(period_frame)),
                    }
                    for metric, estimate in _paired_metrics(period_frame).items()
                )
    contexts = pd.DataFrame(context_rows)
    aggregate = pd.DataFrame()
    if not contexts.empty:
        aggregate = (
            contexts.groupby(
                ["candidate", "baseline", "split", "year", "metric"],
                as_index=False,
            )
            .agg(
                estimate=("estimate", "mean"),
                context_std=("estimate", "std"),
                n_contexts=("estimate", "size"),
                n_tickers=("ticker", "nunique"),
                n_seeds=("seed", "nunique"),
                n_episodes=("n_episodes", "sum"),
            )
        )
        aggregate["aggregation"] = "equal weight per ticker-seed context"
    result = {"contexts": contexts, "aggregate": aggregate}
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        contexts.to_csv(output_root / "year_context_effects.csv", index=False)
        aggregate.to_csv(output_root / "year_effects_aggregate.csv", index=False)
    return result


def _safe_nmi(frame, regime_column):
    if "dominant_prototype" not in frame or regime_column not in frame or len(frame) < 3:
        return np.nan
    values = pd.to_numeric(frame[regime_column], errors="coerce")
    valid = values.notna() & frame["dominant_prototype"].notna()
    if valid.sum() < 3:
        return np.nan
    try:
        regimes = pd.qcut(values[valid], q=3, labels=False, duplicates="drop")
    except ValueError:
        return np.nan
    if pd.Series(regimes).nunique() < 2:
        return np.nan
    return float(
        normalized_mutual_info_score(
            regimes,
            frame.loc[valid, "dominant_prototype"].astype(int),
        )
    )


def _safe_ami(frame, regime_column):
    """Chance-adjusted regime specialization for many prototype labels."""
    if "dominant_prototype" not in frame or regime_column not in frame or len(frame) < 3:
        return np.nan
    values = pd.to_numeric(frame[regime_column], errors="coerce")
    valid = values.notna() & frame["dominant_prototype"].notna()
    if valid.sum() < 3:
        return np.nan
    try:
        regimes = pd.qcut(values[valid], q=3, labels=False, duplicates="drop")
    except ValueError:
        return np.nan
    if pd.Series(regimes).nunique() < 2:
        return np.nan
    return float(
        adjusted_mutual_info_score(
            regimes,
            frame.loc[valid, "dominant_prototype"].astype(int),
        )
    )


def _gradient_trace_summary(results, split):
    rows = []
    selected = results[results["split"].eq(split)].drop_duplicates(
        ["ticker", "seed", "model", "artifact_dir"]
    )
    for row in selected.itertuples(index=False):
        path = Path(row.artifact_dir) / "training_trace.csv"
        if not path.exists():
            continue
        trace = pd.read_csv(path)
        record = {"ticker": row.ticker, "seed": int(row.seed), "model": row.model}
        for family in ("prototype", "projection", "base"):
            column = f"optimization_{family}_gradient_norm"
            if column not in trace:
                continue
            raw_values = pd.to_numeric(trace[column], errors="coerce").to_numpy(float)
            finite = np.isfinite(raw_values)
            values = raw_values[finite]
            if len(values) == 0:
                record[f"{family}_gradient_finite_rate"] = 0.0
                continue
            mean = float(values.mean())
            record.update(
                {
                    f"{family}_gradient_mean": mean,
                    f"{family}_gradient_p95": float(np.quantile(values, 0.95)),
                    f"{family}_gradient_max": float(values.max()),
                    f"{family}_gradient_cv": float(values.std(ddof=1) / mean)
                    if len(values) > 1 and mean > 0.0
                    else np.nan,
                    f"{family}_gradient_finite_rate": float(finite.mean()),
                    f"{family}_gradient_zero_rate": float(
                        np.isclose(values, 0.0, atol=1e-14, rtol=0.0).mean()
                    ),
                }
            )
            if family == "prototype" and "optimization_phase" in trace:
                active = pd.Series(trace["optimization_phase"]).isin(
                    ["joint", "prototype_only"]
                ).to_numpy()
                active_values = raw_values[active & finite]
                record["prototype_gradient_post_unfreeze_mean"] = (
                    float(active_values.mean()) if len(active_values) else np.nan
                )
        rows.append(record)
    return pd.DataFrame(rows)


def complete_mechanism_analysis(
    results,
    diagnostics,
    *,
    split="test",
    candidates=("moving_joint", "moving_strong_anchor"),
    output_root=None,
):
    """Summarize geometry, usage, regime specialization, policy, and gradients."""
    selected = diagnostics[diagnostics["split"].eq(split)].copy()
    rows = []
    for (ticker, seed, model), frame in selected.groupby(["ticker", "seed", "model"]):
        dominant = (
            frame["dominant_prototype"].dropna().astype(int)
            if "dominant_prototype" in frame
            else pd.Series(dtype=int)
        )
        frequencies = dominant.value_counts(normalize=True)
        global_hhi = float(np.square(frequencies).sum()) if len(frequencies) else np.nan
        rows.append(
            {
                "ticker": ticker,
                "seed": int(seed),
                "model": model,
                "split": split,
                "prototype_drift_mean": float(frame["prototype_drift_mean"].mean())
                if "prototype_drift_mean" in frame
                else np.nan,
                "prototype_bank_distance_mean": float(
                    frame["prototype_bank_distance_mean"].mean()
                )
                if "prototype_bank_distance_mean" in frame
                else np.nan,
                "active_prototypes_per_path_mean": float(
                    frame["full_active_prototypes"].mean()
                )
                if "full_active_prototypes" in frame
                else np.nan,
                "active_dominant_prototypes": int(dominant.nunique()),
                "dominant_usage_hhi": global_hhi,
                "dominant_effective_prototypes": 1.0 / global_hhi
                if np.isfinite(global_hhi) and global_hhi > 0.0
                else np.nan,
                "path_usage_hhi_mean": float(frame["full_usage_hhi"].mean())
                if "full_usage_hhi" in frame
                else np.nan,
                "path_effective_prototypes_mean": float(
                    frame["full_effective_prototypes"].mean()
                )
                if "full_effective_prototypes" in frame
                else np.nan,
                "path_max_prototype_share_mean": float(
                    frame["full_max_prototype_share"].mean()
                )
                if "full_max_prototype_share" in frame
                else np.nan,
                "volatility_regime_nmi": _safe_nmi(frame, "realized_vol"),
                "volatility_regime_ami": _safe_ami(frame, "realized_vol"),
                "return_regime_nmi": _safe_nmi(frame, "terminal_return"),
                "return_regime_ami": _safe_ami(frame, "terminal_return"),
                "drawdown_regime_nmi": _safe_nmi(frame, "max_drawdown"),
                "drawdown_regime_ami": _safe_ami(frame, "max_drawdown"),
                "trade_bound_occupancy": float(frame["trade_bound_occupancy"].mean()),
                "trade_bound_touch_rate": float(frame["path_touches_trade_bound"].mean()),
            }
        )
    summary = pd.DataFrame(rows)
    gradients = _gradient_trace_summary(results, split)
    if not gradients.empty:
        summary = summary.merge(
            gradients, on=["ticker", "seed", "model"], how="left", validate="one_to_one"
        )
    identifiability = run_identifiability_audit(
        results,
        split=split,
        candidates=list(candidates),
    )
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        summary.to_csv(output_root / "mechanism_summary.csv", index=False)
        identifiability.to_csv(output_root / "identifiability_and_action_similarity.csv", index=False)
    return {"summary": summary, "identifiability": identifiability}


def audit_static_failure(
    results,
    diagnostics,
    *,
    ticker="XLF",
    suspect_seed=1234,
    baseline="proto_static",
    split="test",
    n_worst=15,
    output_root=None,
):
    """Audit an observed static-policy failure without fitting or retuning anything."""
    ticker = str(ticker).upper()
    selected = diagnostics[diagnostics["ticker"].eq(ticker)].copy()
    if selected.empty:
        raise ValueError(f"No diagnostics are available for {ticker}")
    selected["start_date"] = pd.to_datetime(selected["start_date"])
    selected["end_date"] = pd.to_datetime(selected["end_date"])

    summary_rows = []
    for (seed, model, split_name), frame in selected.groupby(
        ["seed", "model", "split"], sort=True
    ):
        gains = frame["gains"].to_numpy(float)
        record = {
            "ticker": ticker,
            "seed": int(seed),
            "model": model,
            "split": split_name,
            "n_episodes": int(len(frame)),
            "gain_mean": float(np.mean(gains)),
            "gain_cvar05": _expected_shortfall(gains),
            "gain_min": float(np.min(gains)),
            "premium_adjusted_error_rmse": float(
                np.sqrt(np.mean(np.square(frame["premium_adjusted_hedging_error"])))
            ),
            "cost_mean": float(frame["cost"].mean()),
            "action_abs_mean": float(frame["action_abs_mean"].mean()),
            "delta_abs_mean": float(frame["delta_abs_mean"].mean()),
            "trade_bound_occupancy": float(frame["trade_bound_occupancy"].mean()),
            "prespecified_suspect_context": bool(
                int(seed) == int(suspect_seed)
                and model == baseline
                and split_name == split
            ),
        }
        for column in (
            "full_active_prototypes",
            "full_effective_prototypes",
            "full_max_prototype_share",
            "full_usage_hhi",
        ):
            record[f"{column}_mean"] = (
                float(frame[column].mean()) if column in frame else np.nan
            )
        summary_rows.append(record)
    seed_summary = pd.DataFrame(summary_rows)
    static_test = seed_summary[
        seed_summary["model"].eq(baseline) & seed_summary["split"].eq(split)
    ].copy()
    if static_test.empty:
        raise ValueError(f"No {ticker} {baseline} {split} diagnostics are available")
    median_cvar = float(static_test["gain_cvar05"].median())
    mad_cvar = float(
        np.median(np.abs(static_test["gain_cvar05"].to_numpy(float) - median_cvar))
    )
    static_test["cvar05_deviation_from_seed_median"] = (
        static_test["gain_cvar05"] - median_cvar
    )
    static_test["cvar05_robust_z"] = (
        static_test["cvar05_deviation_from_seed_median"] / (1.4826 * mad_cvar)
        if mad_cvar > 0.0
        else np.nan
    )

    suspect = selected[
        selected["seed"].eq(int(suspect_seed))
        & selected["model"].eq(baseline)
        & selected["split"].eq(split)
    ].nsmallest(int(n_worst), "gains")
    if suspect.empty:
        raise ValueError(
            f"No suspect context for {ticker}, seed={suspect_seed}, {baseline}, {split}"
        )
    base_columns = [
        "episode_index",
        "start_date",
        "end_date",
        "contract_id",
        "terminal_return",
        "realized_vol",
        "max_drawdown",
    ]
    base_columns = [column for column in base_columns if column in suspect]
    worst_episodes = suspect[base_columns].copy()
    model_columns = [
        "gains",
        "cost",
        "action_abs_mean",
        "delta_abs_mean",
        "dominant_prototype",
        "full_active_prototypes",
        "full_max_prototype_share",
    ]
    episode_keys = ["episode_index", "start_date", "end_date"]
    context = selected[
        selected["seed"].eq(int(suspect_seed)) & selected["split"].eq(split)
    ]
    for model, frame in context.groupby("model", sort=True):
        available = episode_keys + [column for column in model_columns if column in frame]
        values = frame[available].rename(
            columns={
                column: f"{model}_{column}"
                for column in available
                if column not in episode_keys
            }
        )
        worst_episodes = worst_episodes.merge(
            values,
            on=episode_keys,
            how="left",
            validate="one_to_one",
        )
    starts = pd.to_datetime(worst_episodes["start_date"]).to_numpy()
    ends = pd.to_datetime(worst_episodes["end_date"]).to_numpy()
    worst_episodes["overlapping_worst_episode_count"] = [
        int(np.sum((starts <= end) & (ends >= start)))
        for start, end in zip(starts, ends)
    ]
    worst_episodes = worst_episodes.sort_values(
        f"{baseline}_gains", ascending=True
    ).reset_index(drop=True)

    trace_rows = []
    result_subset = results[results["ticker"].eq(ticker)].drop_duplicates(
        ["seed", "model", "artifact_dir"]
    )
    for row in result_subset.itertuples(index=False):
        trace_path = Path(row.artifact_dir) / "training_trace.csv"
        if not trace_path.exists():
            continue
        trace = pd.read_csv(trace_path)
        trace_record = {
            "ticker": ticker,
            "seed": int(row.seed),
            "model": row.model,
            "n_epochs": int(len(trace)),
            "selected_epoch": int(row.selected_epoch),
            "selected_score": float(row.selected_score),
            "training_loss_finite_rate": float(
                np.isfinite(pd.to_numeric(trace["losses_training"], errors="coerce")).mean()
            ),
            "validation_loss_finite_rate": float(
                np.isfinite(pd.to_numeric(trace["losses_val"], errors="coerce")).mean()
            ),
            "minimum_validation_loss": float(
                pd.to_numeric(trace["losses_val"], errors="coerce").min()
            ),
            "final_validation_loss": float(
                pd.to_numeric(trace["losses_val"], errors="coerce").iloc[-1]
            ),
            "retuned_after_outcome": False,
        }
        for family in ("prototype", "projection", "base"):
            column = f"optimization_{family}_gradient_norm"
            if column in trace:
                values = pd.to_numeric(trace[column], errors="coerce")
                trace_record[f"{family}_gradient_mean"] = float(values.mean())
                trace_record[f"{family}_gradient_max"] = float(values.max())
                trace_record[f"{family}_gradient_finite_rate"] = float(
                    np.isfinite(values).mean()
                )
        trace_rows.append(trace_record)
    training_trace_summary = pd.DataFrame(trace_rows)
    result = {
        "all_context_metrics": seed_summary,
        "static_test_seed_sensitivity": static_test,
        "worst_suspect_episodes": worst_episodes,
        "training_trace_summary": training_trace_summary,
    }
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        for name, frame in result.items():
            frame.to_csv(output_root / f"{name}.csv", index=False)
        metadata = {
            "ticker": ticker,
            "suspect_seed": int(suspect_seed),
            "baseline": baseline,
            "split": split,
            "retuning_performed": False,
            "purpose": "descriptive failure audit only",
        }
        (output_root / "audit_design.json").write_text(json.dumps(metadata, indent=2))
    return result


def _nonoverlapping_rows(frame):
    if frame.empty:
        return frame.copy()
    ordered = frame.assign(
        _start=pd.to_datetime(frame["start_date"]),
        _end=pd.to_datetime(frame["end_date"]),
    ).sort_values(["_start", "_end"])
    keep = []
    previous_end = None
    for index, row in ordered.iterrows():
        if previous_end is None or row["_start"] > previous_end:
            keep.append(index)
            previous_end = row["_end"]
    return ordered.loc[keep].drop(columns=["_start", "_end"]).reset_index(drop=True)


def _paired_regret(diagnostics, candidate, baseline, split, ticker, seed):
    group = diagnostics[
        diagnostics["split"].eq(split)
        & diagnostics["ticker"].eq(ticker)
        & diagnostics["seed"].eq(seed)
    ].copy()
    keys = ["ticker", "seed", "episode_index", "start_date", "end_date"]
    moving = group[group["model"].eq(candidate)].copy()
    static = group[group["model"].eq(baseline)][keys + ["gains"]].rename(
        columns={"gains": "static_gains"}
    )
    if len(moving) != len(static):
        raise ValueError(
            f"Unbalanced conformal diagnostics for {ticker}, seed={seed}, split={split}: "
            f"{candidate} has {len(moving)} rows and {baseline} has {len(static)}"
        )
    paired = moving.merge(static, on=keys, validate="one_to_one")
    if len(paired) != len(moving):
        raise ValueError(
            f"Conformal episode keys do not match for {ticker}, seed={seed}, split={split}"
        )
    paired["regret"] = paired["static_gains"] - paired["gains"]
    return paired.sort_values("start_date").reset_index(drop=True)


def _available_features(frame, requested=None):
    features = []
    for column in requested or DEFAULT_INITIAL_FEATURES:
        if column in frame and pd.to_numeric(frame[column], errors="coerce").notna().any():
            features.append(column)
    if not features:
        raise ValueError("No episode-start uncertainty features are available")
    return features


def _regret_model(seed):
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=400,
                    min_samples_leaf=10,
                    max_features=0.8,
                    random_state=int(seed),
                    n_jobs=1,
                ),
            ),
        ]
    )


def _feature_matrix(frame, features):
    return frame[list(features)].apply(pd.to_numeric, errors="coerce").to_numpy(float)


def _fixed_conformal_rows(
    calibration,
    test,
    calibration_prediction,
    test_prediction,
    *,
    alpha,
    tolerance,
    method,
    weights=None,
    regimes=None,
):
    calibration_regret = calibration["regret"].to_numpy(float)
    absolute_scores = np.abs(calibration_regret - calibration_prediction)
    signed_scores = calibration_regret - calibration_prediction
    pooled_abs = conformal_quantile(absolute_scores, alpha, weights=weights)
    pooled_signed = conformal_quantile(signed_scores, alpha, weights=weights)
    tail_threshold = float(np.quantile(calibration_regret, 0.90))
    rows = []
    for position, (_, row) in enumerate(test.iterrows()):
        q_abs, q_signed = pooled_abs, pooled_signed
        regime = "all"
        if regimes is not None:
            calibration_regime, test_regime = regimes
            regime = str(test_regime.iloc[position])
            mask = calibration_regime.eq(regime).to_numpy()
            if mask.sum() >= 8:
                q_abs = conformal_quantile(absolute_scores[mask], alpha)
                q_signed = conformal_quantile(signed_scores[mask], alpha)
        prediction = float(test_prediction[position])
        regret = float(row["regret"])
        lower, upper = prediction - q_abs, prediction + q_abs
        regret_upper = prediction + q_signed
        authorized = regret_upper <= float(tolerance)
        unsafe = regret > float(tolerance)
        rows.append(
            {
                "method": method,
                "sequence_index": position,
                "regime": regime,
                "prediction": prediction,
                "regret": regret,
                "lower": lower,
                "upper": upper,
                "interval_width": 2.0 * q_abs,
                "regret_upper": regret_upper,
                "covered": lower <= regret <= upper,
                "upper_covered": regret <= regret_upper,
                "tail_episode": regret >= tail_threshold,
                "authorized": authorized,
                "unsafe": unsafe,
                "false_safe": authorized and unsafe,
                "n_calibration": len(calibration),
            }
        )
    return rows


def _online_conformal_rows(
    calibration,
    test,
    calibration_prediction,
    test_prediction,
    *,
    alpha,
    tolerance,
    method,
    rolling_window=24,
    decay=0.98,
):
    calibration_regret = calibration["regret"].to_numpy(float)
    absolute_history = list(np.abs(calibration_regret - calibration_prediction))
    signed_history = list(calibration_regret - calibration_prediction)
    tail_threshold = float(np.quantile(calibration_regret, 0.90))
    rows = []
    for position, (_, row) in enumerate(test.iterrows()):
        if method == "rolling_nonoverlap":
            absolute = np.asarray(absolute_history[-int(rolling_window) :])
            signed = np.asarray(signed_history[-int(rolling_window) :])
            weights = None
        elif method == "recency_weighted_nonoverlap":
            absolute = np.asarray(absolute_history)
            signed = np.asarray(signed_history)
            ages = np.arange(len(absolute) - 1, -1, -1, dtype=float)
            weights = np.power(float(decay), ages)
        else:
            raise ValueError(f"Unknown online conformal method {method}")
        q_abs = conformal_quantile(absolute, alpha, weights=weights)
        q_signed = conformal_quantile(signed, alpha, weights=weights)
        prediction = float(test_prediction[position])
        regret = float(row["regret"])
        lower, upper = prediction - q_abs, prediction + q_abs
        regret_upper = prediction + q_signed
        authorized = regret_upper <= float(tolerance)
        unsafe = regret > float(tolerance)
        rows.append(
            {
                "method": method,
                "sequence_index": position,
                "regime": "all",
                "prediction": prediction,
                "regret": regret,
                "lower": lower,
                "upper": upper,
                "interval_width": 2.0 * q_abs,
                "regret_upper": regret_upper,
                "covered": lower <= regret <= upper,
                "upper_covered": regret <= regret_upper,
                "tail_episode": regret >= tail_threshold,
                "authorized": authorized,
                "unsafe": unsafe,
                "false_safe": authorized and unsafe,
                "n_calibration": len(absolute),
            }
        )
        absolute_history.append(abs(regret - prediction))
        signed_history.append(regret - prediction)
    return rows


def _volatility_regimes(reference, frame):
    column = "trailing_vol_20"
    reference_values = pd.to_numeric(reference[column], errors="coerce")
    cut = reference_values.quantile([1.0 / 3.0, 2.0 / 3.0]).to_numpy(float)
    values = pd.to_numeric(frame[column], errors="coerce").fillna(reference_values.median())
    return pd.Series(
        np.where(values <= cut[0], "low", np.where(values <= cut[1], "mid", "high")),
        index=frame.index,
    )


def _conformal_summary(detail):
    rows = []
    group_columns = ["ticker", "seed", "candidate", "baseline", "method"]
    for keys, frame in detail.groupby(group_columns, sort=True):
        context = dict(zip(group_columns, keys))
        early = frame[frame["temporal_bin"].eq("early")]
        late = frame[frame["temporal_bin"].eq("late")]
        tail = frame[frame["tail_episode"]]
        authorized = frame[frame["authorized"]]
        rows.append(
            {
                **context,
                "subgroup": "all",
                "n_test": len(frame),
                "marginal_coverage": float(frame["covered"].mean()),
                "upper_coverage": float(frame["upper_covered"].mean()),
                "tail_coverage": float(tail["covered"].mean()) if len(tail) else np.nan,
                "tail_upper_coverage": float(tail["upper_covered"].mean())
                if len(tail)
                else np.nan,
                "mean_interval_width": float(frame["interval_width"].mean()),
                "authorization_rate": float(frame["authorized"].mean()),
                "false_safe_rate": float(frame["false_safe"].mean()),
                "false_safe_given_authorized": float(authorized["unsafe"].mean())
                if len(authorized)
                else np.nan,
                "early_coverage": float(early["covered"].mean()) if len(early) else np.nan,
                "late_coverage": float(late["covered"].mean()) if len(late) else np.nan,
                "late_minus_early_coverage": float(late["covered"].mean() - early["covered"].mean())
                if len(early) and len(late)
                else np.nan,
                "early_upper_coverage": float(early["upper_covered"].mean())
                if len(early)
                else np.nan,
                "late_upper_coverage": float(late["upper_covered"].mean())
                if len(late)
                else np.nan,
                "late_minus_early_upper_coverage": float(
                    late["upper_covered"].mean()
                    - early["upper_covered"].mean()
                )
                if len(early) and len(late)
                else np.nan,
            }
        )
        if frame["method"].iloc[0] == "volatility_regime_nonoverlap":
            for regime, subgroup in frame.groupby("regime"):
                tail_subgroup = subgroup[subgroup["tail_episode"]]
                rows.append(
                    {
                        **context,
                        "subgroup": f"volatility_{regime}",
                        "n_test": len(subgroup),
                        "marginal_coverage": float(subgroup["covered"].mean()),
                        "upper_coverage": float(subgroup["upper_covered"].mean()),
                        "tail_coverage": float(tail_subgroup["covered"].mean())
                        if len(tail_subgroup)
                        else np.nan,
                        "tail_upper_coverage": float(
                            tail_subgroup["upper_covered"].mean()
                        )
                        if len(tail_subgroup)
                        else np.nan,
                        "mean_interval_width": float(subgroup["interval_width"].mean()),
                        "authorization_rate": float(subgroup["authorized"].mean()),
                        "false_safe_rate": float(subgroup["false_safe"].mean()),
                        "false_safe_given_authorized": float(
                            subgroup.loc[subgroup["authorized"], "unsafe"].mean()
                        )
                        if subgroup["authorized"].any()
                        else np.nan,
                        "early_coverage": np.nan,
                        "late_coverage": np.nan,
                        "late_minus_early_coverage": np.nan,
                        "early_upper_coverage": np.nan,
                        "late_upper_coverage": np.nan,
                        "late_minus_early_upper_coverage": np.nan,
                    }
                )
    return pd.DataFrame(rows)


def validate_conformal_uncertainty(
    diagnostics,
    *,
    candidates=("moving_joint", "moving_strong_anchor"),
    baseline="proto_static",
    alpha=0.10,
    underperformance_tolerance=0.001,
    features=None,
    output_root=None,
):
    """Compare conformal methods and report every eligibility decision explicitly."""
    detail_rows = []
    eligibility_rows = []
    contexts = diagnostics[["ticker", "seed"]].drop_duplicates()
    for context in contexts.itertuples(index=False):
        ticker, seed = context.ticker, int(context.seed)
        for candidate in candidates:
            context_models = diagnostics[
                diagnostics["ticker"].eq(ticker)
                & diagnostics["seed"].eq(seed)
                & diagnostics["model"].isin([candidate, baseline])
            ]
            available = set(context_models["model"].unique())
            if not {candidate, baseline}.issubset(available):
                eligibility_rows.append(
                    {
                        "ticker": ticker,
                        "seed": seed,
                        "candidate": candidate,
                        "baseline": baseline,
                        "eligible": False,
                        "reason": "candidate or baseline diagnostics are missing",
                        "n_analysis": 0,
                        "n_calibration_overlapping": 0,
                        "n_test_overlapping": 0,
                        "n_calibration_nonoverlap": 0,
                        "n_test_nonoverlap": 0,
                        "methods_run": "",
                    }
                )
                continue
            analysis = _paired_regret(
                diagnostics, candidate, baseline, "analysis_train", ticker, seed
            )
            calibration_all = _paired_regret(
                diagnostics, candidate, baseline, "calibration", ticker, seed
            )
            test_all = _paired_regret(diagnostics, candidate, baseline, "test", ticker, seed)
            calibration = _nonoverlapping_rows(calibration_all)
            test = _nonoverlapping_rows(test_all)
            counts = {
                "n_analysis": len(analysis),
                "n_calibration_overlapping": len(calibration_all),
                "n_test_overlapping": len(test_all),
                "n_calibration_nonoverlap": len(calibration),
                "n_test_nonoverlap": len(test),
            }
            failures = []
            if len(analysis) < 10:
                failures.append("fewer than 10 analysis episodes")
            if len(calibration_all) < 8:
                failures.append("fewer than 8 overlapping calibration episodes")
            if len(test_all) < 1:
                failures.append("no overlapping test episodes")
            if failures:
                eligibility_rows.append(
                    {
                        "ticker": ticker,
                        "seed": seed,
                        "candidate": candidate,
                        "baseline": baseline,
                        "eligible": False,
                        "reason": "; ".join(failures),
                        **counts,
                        "methods_run": "",
                    }
                )
                continue
            used_features = _available_features(analysis, features)
            model = _regret_model(seed).fit(
                _feature_matrix(analysis, used_features), analysis["regret"].to_numpy(float)
            )

            def predictions(frame):
                return model.predict(_feature_matrix(frame, used_features))

            method_rows = []
            method_rows.extend(
                _fixed_conformal_rows(
                    calibration_all,
                    test_all,
                    predictions(calibration_all),
                    predictions(test_all),
                    alpha=alpha,
                    tolerance=underperformance_tolerance,
                    method="pooled_overlapping",
                )
            )
            nonoverlap_ready = len(calibration) >= 8 and len(test) >= 1
            if nonoverlap_ready:
                calibration_prediction = predictions(calibration)
                test_prediction = predictions(test)
                method_rows.extend(
                    _fixed_conformal_rows(
                        calibration,
                        test,
                        calibration_prediction,
                        test_prediction,
                        alpha=alpha,
                        tolerance=underperformance_tolerance,
                        method="pooled_nonoverlap",
                    )
                )
                calibration_regime = _volatility_regimes(
                    analysis, calibration
                ).reset_index(drop=True)
                test_regime = _volatility_regimes(analysis, test).reset_index(drop=True)
                method_rows.extend(
                    _fixed_conformal_rows(
                        calibration,
                        test,
                        calibration_prediction,
                        test_prediction,
                        alpha=alpha,
                        tolerance=underperformance_tolerance,
                        method="volatility_regime_nonoverlap",
                        regimes=(calibration_regime, test_regime),
                    )
                )
                for method_name in (
                    "rolling_nonoverlap",
                    "recency_weighted_nonoverlap",
                ):
                    method_rows.extend(
                        _online_conformal_rows(
                            calibration,
                            test,
                            calibration_prediction,
                            test_prediction,
                            alpha=alpha,
                            tolerance=underperformance_tolerance,
                            method=method_name,
                        )
                    )
            method_frame = pd.DataFrame(method_rows)
            method_frame["ticker"] = ticker
            method_frame["seed"] = seed
            method_frame["candidate"] = candidate
            method_frame["baseline"] = baseline
            method_frame["alpha"] = float(alpha)
            method_frame["underperformance_tolerance"] = float(
                underperformance_tolerance
            )
            method_frame["features"] = "|".join(used_features)
            method_sizes = method_frame.groupby("method")["method"].transform("size")
            method_frame["low_test_support"] = method_sizes < 10
            method_frame["coverage_resolution"] = 1.0 / method_sizes
            method_frame["temporal_bin"] = pd.cut(
                method_frame.groupby("method").cumcount()
                / method_sizes.clip(lower=1),
                bins=[-np.inf, 1.0 / 3.0, 2.0 / 3.0, np.inf],
                labels=["early", "middle", "late"],
            ).astype(str)
            detail_rows.append(method_frame)
            methods_run = sorted(method_frame["method"].unique())
            reason = "eligible"
            if not nonoverlap_ready:
                reason = (
                    "overlapping diagnostic only; fewer than 8 non-overlapping "
                    "calibration episodes or no non-overlapping test episode"
                )
            eligibility_rows.append(
                {
                    "ticker": ticker,
                    "seed": seed,
                    "candidate": candidate,
                    "baseline": baseline,
                    "eligible": True,
                    "reason": reason,
                    **counts,
                    "methods_run": "|".join(methods_run),
                }
            )
    detail = pd.concat(detail_rows, ignore_index=True) if detail_rows else pd.DataFrame()
    eligibility = pd.DataFrame(eligibility_rows)
    summary = _conformal_summary(detail) if not detail.empty else pd.DataFrame()
    aggregate = pd.DataFrame()
    if not summary.empty:
        summary["nominal_coverage"] = 1.0 - float(alpha)
        summary["low_test_support"] = summary["n_test"] < 10
        summary["coverage_resolution"] = 1.0 / summary["n_test"].clip(lower=1)
        summary["support_warning"] = np.where(
            summary["low_test_support"],
            "fewer than 10 independent test episodes; empirical rates are coarse",
            "",
        )
        summary["formal_fallback_guarantee"] = summary["method"].eq(
            "pooled_nonoverlap"
        )
        summary["guarantee_assumptions"] = np.where(
            summary["formal_fallback_guarantee"],
            "fixed analysis-trained score; calibration/test exchangeability after non-overlap sampling",
            "diagnostic or adaptive method; no unconditional finite-sample guarantee claimed",
        )
        aggregate_metrics = [
            "marginal_coverage",
            "upper_coverage",
            "tail_coverage",
            "tail_upper_coverage",
            "mean_interval_width",
            "authorization_rate",
            "false_safe_rate",
            "false_safe_given_authorized",
            "early_coverage",
            "late_coverage",
            "late_minus_early_coverage",
            "early_upper_coverage",
            "late_upper_coverage",
            "late_minus_early_upper_coverage",
        ]
        aggregate = (
            summary.groupby(
                ["candidate", "baseline", "method", "subgroup"],
                as_index=False,
                dropna=False,
            )
            .agg(
                n_contexts=("ticker", "size"),
                n_test=("n_test", "sum"),
                n_low_support_contexts=("low_test_support", "sum"),
                minimum_context_test_n=("n_test", "min"),
                **{
                    metric: (metric, "mean")
                    for metric in aggregate_metrics
                },
            )
        )
        aggregate["nominal_coverage"] = 1.0 - float(alpha)
        aggregate["formal_fallback_guarantee"] = aggregate["method"].eq(
            "pooled_nonoverlap"
        )
        aggregate["low_test_support_present"] = (
            aggregate["n_low_support_contexts"] > 0
        )
        aggregate["aggregation"] = "equal weight per ticker-seed context"
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        detail.to_csv(output_root / "conformal_uncertainty_detail.csv", index=False)
        summary.to_csv(output_root / "conformal_uncertainty_summary.csv", index=False)
        aggregate.to_csv(
            output_root / "conformal_uncertainty_aggregate.csv", index=False
        )
        eligibility.to_csv(
            output_root / "conformal_uncertainty_eligibility.csv", index=False
        )
    return {
        "detail": detail,
        "summary": summary,
        "aggregate": aggregate,
        "eligibility": eligibility,
    }


def formal_ppi_decision(diagnostics=None):
    """Record whether prediction-powered inference has a valid role in this study."""
    labeled = 0
    if diagnostics is not None and not diagnostics.empty:
        unit_columns = [
            column
            for column in ("ticker", "seed", "split", "episode_index")
            if column in diagnostics
        ]
        labeled = int(len(diagnostics[unit_columns].drop_duplicates()))
    return pd.DataFrame(
        [
            {
                "target_quantity": "paired moving-minus-static CVaR05 and mean-gain effects",
                "inexpensive_proxy": "none currently validated",
                "gold_label": "paired realized fixed-contract hedging gain",
                "labeled_sample_size": labeled,
                "unlabeled_sample_size": 0,
                "decision": "omit_ppi_from_main_paper",
                "reason": (
                    "All current empirical episodes already have gold outcomes, and there is no "
                    "natural large unlabeled population with a cheaper validated proxy. PPI would "
                    "add assumptions without increasing information."
                ),
                "reconsider_only_if": (
                    "a prespecified proxy and a substantially larger target-population sample with "
                    "proxy-only observations become available"
                ),
            }
        ]
    )


def summarize_synthetic_effects(
    diagnostics,
    *,
    candidates=("moving_joint", "moving_strong_anchor"),
    baseline="proto_static",
    split="test",
    output_root=None,
):
    """Return paired per-seed and equal-seed effects for every synthetic condition."""
    required = {
        "scenario",
        "environment",
        "seed",
        "model",
        "split",
        "episode_index",
        "gains",
        "cost",
        "trade_bound_occupancy",
    }
    missing = required.difference(diagnostics.columns)
    if missing:
        raise ValueError(
            f"Synthetic diagnostics are missing effect columns: {sorted(missing)}"
        )
    selected = diagnostics[diagnostics["split"].eq(split)].copy()
    context_rows = []
    keys = ["scenario", "environment", "seed", "episode_index"]
    values = ["gains", "cost", "trade_bound_occupancy"]
    for candidate in candidates:
        moving = selected[selected["model"].eq(candidate)][keys + values].copy()
        static = selected[selected["model"].eq(baseline)][keys + values].copy()
        if moving.empty:
            continue
        if len(moving) != len(static):
            raise ValueError(
                f"Unbalanced synthetic diagnostics for {candidate} versus {baseline}"
            )
        paired = moving.merge(
            static,
            on=keys,
            suffixes=("_candidate", "_baseline"),
            validate="one_to_one",
        )
        if len(paired) != len(moving):
            raise ValueError(
                f"Synthetic episode keys do not match for {candidate} versus {baseline}"
            )
        for (scenario, environment, seed), frame in paired.groupby(
            ["scenario", "environment", "seed"], sort=True
        ):
            candidate_gain = frame["gains_candidate"].to_numpy(float)
            baseline_gain = frame["gains_baseline"].to_numpy(float)
            context_rows.append(
                {
                    "scenario": scenario,
                    "environment": environment,
                    "seed": int(seed),
                    "candidate": candidate,
                    "baseline": baseline,
                    "n_episodes": len(frame),
                    "cvar05_gap": _expected_shortfall(candidate_gain)
                    - _expected_shortfall(baseline_gain),
                    "mean_gain_gap": float(
                        np.mean(candidate_gain - baseline_gain)
                    ),
                    "shortfall_probability_gap": float(
                        np.mean(candidate_gain < 0.0)
                        - np.mean(baseline_gain < 0.0)
                    ),
                    "transaction_cost_gap": float(
                        frame["cost_candidate"].mean()
                        - frame["cost_baseline"].mean()
                    ),
                    "trade_bound_occupancy_gap": float(
                        frame["trade_bound_occupancy_candidate"].mean()
                        - frame["trade_bound_occupancy_baseline"].mean()
                    ),
                }
            )
    contexts = pd.DataFrame(context_rows)
    if contexts.empty:
        aggregate = pd.DataFrame()
    else:
        metrics = [
            "cvar05_gap",
            "mean_gain_gap",
            "shortfall_probability_gap",
            "transaction_cost_gap",
            "trade_bound_occupancy_gap",
        ]
        aggregate = (
            contexts.groupby(
                ["scenario", "environment", "candidate", "baseline"],
                as_index=False,
            )
            .agg(
                n_seeds=("seed", "nunique"),
                **{
                    f"{metric}_mean": (metric, "mean")
                    for metric in metrics
                },
                **{
                    f"{metric}_std": (metric, "std")
                    for metric in metrics
                },
                cvar05_seed_win_rate=(
                    "cvar05_gap",
                    lambda values: float(np.mean(values > 0.0)),
                ),
                mean_gain_seed_win_rate=(
                    "mean_gain_gap",
                    lambda values: float(np.mean(values > 0.0)),
                ),
            )
        )
        aggregate["aggregation"] = "equal weight per optimization seed"
    result = {"contexts": contexts, "aggregate": aggregate}
    if output_root is not None:
        output_root = Path(output_root)
        output_root.mkdir(parents=True, exist_ok=True)
        contexts.to_csv(output_root / "synthetic_paired_effects_by_seed.csv", index=False)
        aggregate.to_csv(output_root / "synthetic_paired_effects_aggregate.csv", index=False)
    return result


def run_frozen_synthetic(*, repo_root=None, output_root=None):
    repo_root = find_repo_root(repo_root)
    output_root = output_root or ".deephedging_real_runs/paper_synthetic_v1"
    return run_phase2_synthetic_study(
        repo_root=repo_root,
        output_root=output_root,
        scenarios=("black_scholes", "stochastic_vol"),
        seeds=CONFIRMATION_SEEDS,
        variants=phase2_variant_specs(),
        epochs=90,
        train_samples=4000,
        val_samples=1200,
        analysis_samples=1500,
        calibration_samples=1500,
        test_samples=5000,
        steps=20,
        batch_size=128,
        n_prototypes=100,
    )


def run_frozen_synthetic_retrained(*, repo_root=None, output_root=None):
    """Run matched retraining across volatility, regime, cost, and bound conditions."""
    repo_root = find_repo_root(repo_root)
    output_root = output_root or ".deephedging_real_runs/paper_synthetic_retrained_v1"
    return run_synthetic_training_condition_study(
        repo_root=repo_root,
        output_root=output_root,
        scenarios=("black_scholes", "stochastic_vol"),
        seeds=CONFIRMATION_SEEDS,
        variants=phase2_variant_specs(),
        epochs=90,
        train_samples=4000,
        val_samples=1200,
        analysis_samples=1500,
        calibration_samples=1500,
        test_samples=5000,
        steps=20,
        batch_size=128,
        n_prototypes=100,
    )


def run_frozen_rolling_origins(*, repo_root=None, output_root=None):
    return run_rolling_origin_study(
        repo_root=repo_root,
        output_root=output_root or ".deephedging_real_runs/paper_rolling_v1",
        endpoint_fractions=(0.70, 0.85, 1.0),
        tickers=CONFIRMATION_TICKERS,
        seeds=CONFIRMATION_SEEDS,
        variants=phase2_variant_specs(),
        epochs=90,
        batch_size=64,
        n_prototypes=100,
    )


def run_frozen_prototype_counts(*, repo_root=None, output_root=None):
    return run_prototype_count_sensitivity(
        repo_root=repo_root,
        output_root=output_root or ".deephedging_real_runs/paper_prototype_counts_v1",
        prototype_counts=(25, 50, 100, 200),
        tickers=CONFIRMATION_TICKERS,
        seeds=CONFIRMATION_SEEDS,
        variants=phase2_variant_specs(),
        epochs=90,
        batch_size=64,
    )


def run_frozen_bound_sensitivity(*, repo_root=None, output_root=None):
    return run_bound_sensitivity_study(
        repo_root=repo_root,
        output_root=output_root or ".deephedging_real_runs/paper_bounds_v1",
        tickers=CONFIRMATION_TICKERS,
        seeds=CONFIRMATION_SEEDS,
        variants=phase2_variant_specs(),
        epochs=90,
        batch_size=64,
        n_prototypes=100,
    )


def run_structural_variant_robustness(*, repo_root=None, output_root=None):
    """Run secondary projection-frozen and convex-hull mechanism controls."""
    repo_root = find_repo_root(repo_root)
    coverage = confirmation_coverage_report(repo_root)
    if not coverage["coverage_ok"].all():
        failed = coverage.loc[~coverage["coverage_ok"], "ticker"].tolist()
        raise ValueError(
            f"Structural robustness requires complete frozen-period data for {failed}"
        )
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root
        or ".deephedging_real_runs/paper_structural_variants_v1",
        tickers=CONFIRMATION_TICKERS,
        seeds=CONFIRMATION_SEEDS,
        variants=structural_control_specs(),
        epochs=110,
        batch_size=64,
        n_prototypes=100,
        n_steps=20,
        include_vanilla=False,
        prototype_source_root=repo_root
        / ".deephedging_real_runs"
        / "paper_confirmation_v2",
        require_static_control=False,
        score_splits=("analysis_train", "calibration", "test"),
        diagnostic_splits=("analysis_train", "calibration", "test"),
    )


def _require_followup_tickers_ready(repo_root, tickers):
    report = empirical_panel_readiness(repo_root, tickers=tickers)
    failed = report.loc[~report["eligible"]]
    if not failed.empty:
        reasons = failed[["ticker", "ineligible_reason"]].to_dict("records")
        raise ValueError(f"Follow-up data are not eligible: {reasons}")
    return report


def run_followup_additional_seeds(
    *,
    repo_root=None,
    tickers=None,
    output_root=None,
):
    """Fit all six comparison models for the two new optimization seeds."""
    repo_root = find_repo_root(repo_root)
    tickers = tuple(tickers or eligible_followup_tickers(repo_root))
    if not tickers:
        raise ValueError("No eligible empirical ticker is available")
    _require_followup_tickers_ready(repo_root, tickers)
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root
        or ".deephedging_real_runs/paper_followup_new_seeds_v1",
        tickers=tickers,
        seeds=FOLLOWUP_NEW_SEEDS,
        variants=followup_variant_specs(),
        epochs=110,
        batch_size=64,
        n_prototypes=100,
        n_steps=20,
        include_vanilla=True,
        score_splits=("analysis_train", "calibration", "test"),
        diagnostic_splits=("analysis_train", "calibration", "test"),
    )


def run_followup_structural_controls(
    *,
    repo_root=None,
    tickers=CONFIRMATION_TICKERS,
    output_root=None,
    prototype_source_root=None,
):
    """Fit only structural controls for the four already-confirmed seeds."""
    repo_root = find_repo_root(repo_root)
    tickers = tuple(tickers)
    _require_followup_tickers_ready(repo_root, tickers)
    prototype_source_root = prototype_source_root or (
        repo_root / ".deephedging_real_runs" / "paper_confirmation_v2"
    )
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root
        or ".deephedging_real_runs/paper_followup_structural_existing_seeds_v1",
        tickers=tickers,
        seeds=CONFIRMATION_SEEDS,
        variants=structural_control_specs(),
        epochs=110,
        batch_size=64,
        n_prototypes=100,
        n_steps=20,
        include_vanilla=False,
        prototype_source_root=prototype_source_root,
        require_static_control=False,
        score_splits=("analysis_train", "calibration", "test"),
        diagnostic_splits=("analysis_train", "calibration", "test"),
    )


def run_followup_new_tickers(
    *,
    repo_root=None,
    tickers,
    output_root=None,
):
    """Run the complete six-seed design for newly eligible panel tickers."""
    repo_root = find_repo_root(repo_root)
    tickers = tuple(str(ticker).upper() for ticker in tickers)
    if not tickers:
        return pd.DataFrame(), pd.DataFrame()
    _require_followup_tickers_ready(repo_root, tickers)
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=output_root
        or ".deephedging_real_runs/paper_followup_new_tickers_v1",
        tickers=tickers,
        seeds=FOLLOWUP_ALL_SEEDS,
        variants=followup_variant_specs(),
        epochs=110,
        batch_size=64,
        n_prototypes=100,
        n_steps=20,
        include_vanilla=True,
        score_splits=("analysis_train", "calibration", "test"),
        diagnostic_splits=("analysis_train", "calibration", "test"),
    )


def run_frozen_ten_ticker_panel(*, repo_root=None, output_root=None):
    repo_root = find_repo_root(repo_root)
    output_root = output_root or ".deephedging_real_runs/paper_ten_ticker_v1"
    resolved_output = Path(output_root)
    if not resolved_output.is_absolute():
        resolved_output = repo_root / resolved_output
    resolved_output.mkdir(parents=True, exist_ok=True)
    raw_coverage = raw_spot_coverage(repo_root, ALL_TICKERS)
    raw_coverage.to_csv(resolved_output / "raw_spot_coverage.csv", index=False)
    if not raw_coverage["coverage_ok"].all():
        failed = raw_coverage.loc[~raw_coverage["coverage_ok"], "ticker"].tolist()
        raise ValueError(
            "The ten-ticker panel requires raw spot data through the frozen 2025 "
            f"endpoint with RET/DlyRet for {failed}."
        )
    _corrected_data_paths(repo_root, ALL_TICKERS)
    corrected_coverage = corrected_coverage_report(repo_root, ALL_TICKERS)
    corrected_coverage.to_csv(resolved_output / "corrected_data_coverage.csv", index=False)
    if not corrected_coverage["coverage_ok"].all():
        failed = corrected_coverage.loc[
            ~corrected_coverage["coverage_ok"], "ticker"
        ].tolist()
        raise ValueError(
            "Rebuild corrected fixed-contract episodes with refreshed data for "
            f"{failed} before running the ten-ticker panel."
        )
    return run_phase2_real_study(
        repo_root=repo_root,
        output_root=resolved_output,
        tickers=ALL_TICKERS,
        seeds=CONFIRMATION_SEEDS,
        variants=phase2_variant_specs(),
        epochs=110,
        batch_size=64,
        n_prototypes=100,
        n_steps=20,
        include_vanilla=True,
        score_splits=("analysis_train", "calibration", "test"),
        diagnostic_splits=("analysis_train", "calibration", "test"),
    )


def publication_checklist(
    *,
    readiness_amendment=None,
    confirmation=None,
    block_bootstrap=None,
    mechanism=None,
    synthetic=None,
    synthetic_retrained=None,
    rolling=None,
    prototype_counts=None,
    bounds=None,
    structural_variants=None,
    ten_ticker=None,
    conformal=None,
):
    def get_frame(value, key=None):
        if isinstance(value, pd.DataFrame):
            return value
        if isinstance(value, dict):
            selected = value.get(key) if key is not None else None
            return selected if isinstance(selected, pd.DataFrame) else pd.DataFrame()
        return pd.DataFrame()

    def complete_grid(frame, columns, expected_rows, filters=None):
        if frame.empty or not set(columns).issubset(frame.columns):
            return False
        selected = frame
        for column, value in (filters or {}).items():
            if column not in selected:
                return False
            selected = selected[selected[column].eq(value)]
        observed = set(
            selected[list(columns)].drop_duplicates().itertuples(index=False, name=None)
        )
        return set(expected_rows).issubset(observed)

    confirmation_complete = bool(
        isinstance(confirmation, dict) and confirmation.get("complete", False)
    )
    amendment_complete = bool(
        isinstance(readiness_amendment, dict)
        and readiness_amendment.get("schema") == READINESS_AMENDMENT_SCHEMA
        and readiness_amendment.get("amendment_sha256")
        == readiness_amendment_sha256(readiness_amendment)
        and readiness_amendment.get("amended_readiness_gate", {}).get(
            "minimum_tail_observations"
        )
        == MIN_PRIMARY_TAIL_OBSERVATIONS
    )

    block_summary = get_frame(block_bootstrap, "summary")
    block_complete = False
    if not block_summary.empty and {
        "candidate",
        "metric",
        "bootstrap_repeats",
        "n_ticker_seed_contexts",
    }.issubset(block_summary.columns):
        primary = block_summary[
            block_summary["candidate"].eq("moving_joint")
            & block_summary["metric"].eq("paired_cvar05_gap")
        ]
        block_complete = bool(
            len(primary) == 1
            and int(primary.iloc[0]["bootstrap_repeats"]) >= 5000
            and int(primary.iloc[0]["n_ticker_seed_contexts"])
            == len(CONFIRMATION_TICKERS) * len(CONFIRMATION_SEEDS)
        )

    mechanism_summary = get_frame(mechanism, "summary")
    mechanism_expected = product(
        CONFIRMATION_TICKERS, CONFIRMATION_SEEDS, CONFIRMATION_MODELS
    )
    mechanism_complete = complete_grid(
        mechanism_summary,
        ("ticker", "seed", "model"),
        mechanism_expected,
    )

    synthetic_results = get_frame(synthetic, "results")
    synthetic_expected = []
    for scenario in ("black_scholes", "stochastic_vol"):
        for environment, seed, model in product(
            synthetic_environment_grid(scenario),
            CONFIRMATION_SEEDS,
            ("proto_static", "moving_joint", "moving_strong_anchor"),
        ):
            synthetic_expected.append((scenario, environment, seed, model))
    synthetic_complete = complete_grid(
        synthetic_results,
        ("scenario", "environment", "seed", "model"),
        synthetic_expected,
        filters={"split": "test"},
    )

    retrained_results = get_frame(synthetic_retrained, "results")
    retrained_expected = []
    for scenario in ("black_scholes", "stochastic_vol"):
        for condition, seed, model in product(
            synthetic_environment_grid(
                scenario,
                include_bound_shifts=True,
            ),
            CONFIRMATION_SEEDS,
            ("proto_static", "moving_joint", "moving_strong_anchor"),
        ):
            retrained_expected.append((scenario, condition, seed, model))
    synthetic_retrained_complete = complete_grid(
        retrained_results,
        ("scenario", "training_condition", "seed", "model"),
        retrained_expected,
        filters={"split": "test"},
    )

    rolling_results = get_frame(rolling, "results")
    rolling_expected = product(
        (0.70, 0.85, 1.0),
        CONFIRMATION_TICKERS,
        CONFIRMATION_SEEDS,
        CONFIRMATION_MODELS,
    )
    rolling_complete = complete_grid(
        rolling_results,
        ("endpoint_fraction", "ticker", "seed", "model"),
        rolling_expected,
        filters={"split": "test"},
    )

    count_results = get_frame(prototype_counts, "results")
    count_expected = product(
        (25, 50, 100, 200),
        CONFIRMATION_TICKERS,
        CONFIRMATION_SEEDS,
        ("proto_static", "moving_joint", "moving_strong_anchor"),
    )
    counts_complete = complete_grid(
        count_results,
        ("n_prototypes_study", "ticker", "seed", "model"),
        count_expected,
        filters={"split": "test"},
    )

    bound_results = get_frame(bounds, "results")
    primary_bound_settings = (
        "tight_trade_1",
        "moderate_trade_2p5",
        "primary_trade_5",
        "wide_trade_10",
    )
    bound_expected = product(
        primary_bound_settings,
        CONFIRMATION_TICKERS,
        CONFIRMATION_SEEDS,
        ("proto_static", "moving_joint", "moving_strong_anchor"),
    )
    bounds_complete = complete_grid(
        bound_results,
        ("bound_setting", "ticker", "seed", "model"),
        bound_expected,
        filters={"split": "test"},
    )

    structural_results = get_frame(structural_variants, "results")
    structural_models = tuple(spec["name"] for spec in structural_variant_specs())
    structural_expected = product(
        CONFIRMATION_TICKERS,
        CONFIRMATION_SEEDS,
        structural_models,
    )
    structural_complete = complete_grid(
        structural_results,
        ("ticker", "seed", "model"),
        structural_expected,
        filters={"split": "test"},
    )

    panel_results = get_frame(ten_ticker, "results")
    panel_expected = product(
        ALL_TICKERS,
        CONFIRMATION_SEEDS,
        CONFIRMATION_MODELS,
    )
    panel_complete = complete_grid(
        panel_results,
        ("ticker", "seed", "model"),
        panel_expected,
        filters={"split": "test"},
    )

    conformal_aggregate = get_frame(conformal, "aggregate")
    conformal_complete = False
    if not conformal_aggregate.empty and {
        "method",
        "subgroup",
        "candidate",
        "n_contexts",
    }.issubset(conformal_aggregate.columns):
        primary = conformal_aggregate[
            conformal_aggregate["method"].eq("pooled_nonoverlap")
            & conformal_aggregate["subgroup"].eq("all")
            & conformal_aggregate["candidate"].isin(
                ["moving_joint", "moving_strong_anchor"]
            )
        ]
        conformal_complete = bool(
            set(primary["candidate"])
            == {"moving_joint", "moving_strong_anchor"}
            and primary["n_contexts"].eq(
                len(CONFIRMATION_TICKERS) * len(CONFIRMATION_SEEDS)
            ).all()
        )

    return pd.DataFrame(
        [
            {
                "component": "prospective_data_readiness_amendment",
                "complete": amendment_complete,
            },
            {"component": "frozen_confirmation", "complete": confirmation_complete},
            {"component": "paired_moving_block_inference", "complete": block_complete},
            {"component": "mechanism_analysis", "complete": mechanism_complete},
            {"component": "synthetic_shift_stress", "complete": synthetic_complete},
            {
                "component": "synthetic_matched_retraining",
                "complete": synthetic_retrained_complete,
            },
            {"component": "three_rolling_origins", "complete": rolling_complete},
            {"component": "prototype_counts_25_50_100_200", "complete": counts_complete},
            {"component": "trading_bound_sensitivity", "complete": bounds_complete},
            {"component": "structural_variant_robustness", "complete": structural_complete},
            {"component": "ten_ticker_panel", "complete": panel_complete},
            {"component": "conformal_fallback_and_validation", "complete": conformal_complete},
            {"component": "theory_review_with_supervisor", "complete": False},
        ]
    )
