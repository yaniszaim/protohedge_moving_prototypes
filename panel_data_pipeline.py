"""Build contract-consistent empirical hedging episodes from WRDS data.

The empirical unit is a short call liability observed over a fixed horizon.  A
single option contract is selected at the beginning of each episode and kept
fixed through the episode.  The primary hedge is the underlying spot; option
quotes are state variables, not a sequence of newly selected tradable options.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


EPISODE_SCHEMA = "protohedge.contract_episode.v3"
DATE_EPOCH = np.datetime64("1970-01-01", "D")


def discover_raw_pairs(raw_dir):
    """Return the CRSP/OptionMetrics file pair available for each ticker."""
    raw_dir = Path(raw_dir)
    rows = {}
    for path in sorted(raw_dir.glob("*.csv")):
        stem = path.stem
        lower = stem.lower()
        if lower.endswith("_options"):
            ticker = stem[: -len("_options")].upper()
            rows.setdefault(ticker, {})["options_path"] = path
        elif lower.endswith(("_crsp", "_srcp")):
            suffix = "_crsp" if lower.endswith("_crsp") else "_srcp"
            ticker = stem[: -len(suffix)].upper()
            rows.setdefault(ticker, {})["spot_path"] = path

    return pd.DataFrame(
        [
            {
                "ticker": ticker,
                "spot_path": str(item.get("spot_path", "")),
                "options_path": str(item.get("options_path", "")),
                "complete_pair": bool(item.get("spot_path"))
                and bool(item.get("options_path")),
            }
            for ticker, item in sorted(rows.items())
        ]
    )


def _pick_existing_column(columns, candidates, required=True):
    lookup = {str(column).lower(): column for column in columns}
    for candidate in candidates:
        if str(candidate).lower() in lookup:
            return lookup[str(candidate).lower()]
    if required:
        raise KeyError(f"Could not find any of {candidates} in columns {list(columns)}")
    return None


def _date_int(values):
    values = np.asarray(values, dtype="datetime64[D]")
    return (values - DATE_EPOCH).astype(np.int64)


def parse_wrds_dates(values):
    """Parse ISO, slash-formatted, or numeric YYYYMMDD WRDS date columns."""
    series = pd.Series(values, copy=False)
    text = series.astype("string").str.strip().str.replace(
        r"\.0$", "", regex=True
    )
    parsed = pd.to_datetime(text, errors="coerce", format="mixed")
    parsed.index = series.index
    return parsed


def date_from_int(values):
    """Convert schema date integers back to NumPy daily timestamps."""
    return DATE_EPOCH + np.asarray(values, dtype=np.int64).astype("timedelta64[D]")


def clean_spot_csv(
    path,
    start_date=None,
    end_date=None,
    require_adjustment_factor=True,
    require_total_return=False,
):
    """Clean CRSP prices and apply the cumulative price adjustment factor.

    ``spot_raw`` is retained for option strike/payoff accounting.  The adjusted
    series is ``spot_raw / adjustment_factor``.  Episodes crossing a factor
    change are excluded later because listed option contracts are also adjusted
    at corporate actions. ``total_return`` supplies distribution-inclusive
    per-share hedge gains; paper builds require CRSP ``RET``/``DlyRet``.
    """
    frame = pd.read_csv(Path(path))
    date_col = _pick_existing_column(frame.columns, ["date", "DlyCalDt"])
    price_col = _pick_existing_column(frame.columns, ["PRC", "DlyPrc"])
    return_col = _pick_existing_column(
        frame.columns, ["RET", "DlyRet"], required=False
    )
    factor_col = _pick_existing_column(
        frame.columns, ["CFACPR", "DlyFacPrc"], required=False
    )
    period_factor_col = _pick_existing_column(
        frame.columns, ["FACPR"], required=False
    )
    if factor_col is None and period_factor_col is None and require_adjustment_factor:
        raise KeyError(
            f"{path} has neither a CRSP cumulative price adjustment factor "
            "(CFACPR or DlyFacPrc) nor the FACPR period events needed to reconstruct it"
        )
    if return_col is None and require_total_return:
        raise KeyError(
            f"{path} has neither RET nor DlyRet. Total returns are required so "
            "spot hedge P&L includes cash distributions."
        )

    adjustment_col = factor_col or period_factor_col
    columns = [date_col, price_col]
    if adjustment_col:
        columns.append(adjustment_col)
    if return_col:
        columns.append(return_col)
    out = frame[columns].copy()
    rename = {date_col: "date", price_col: "spot_raw"}
    if return_col:
        rename[return_col] = "total_return"
    if factor_col:
        rename[factor_col] = "adjustment_factor"
    elif period_factor_col:
        rename[period_factor_col] = "period_adjustment_event"
    out = out.rename(columns=rename)
    out["date"] = parse_wrds_dates(out["date"])
    out["spot_raw"] = pd.to_numeric(out["spot_raw"], errors="coerce").abs()
    if return_col:
        out["total_return"] = pd.to_numeric(
            out["total_return"], errors="coerce"
        )
    if factor_col:
        out["adjustment_factor"] = pd.to_numeric(
            out["adjustment_factor"], errors="coerce"
        ).abs()
    elif period_factor_col:
        out["period_adjustment_event"] = pd.to_numeric(
            out["period_adjustment_event"], errors="coerce"
        ).fillna(0.0)
        out = out.dropna(subset=["date", "spot_raw"])
        out = out.drop_duplicates("date", keep="last").sort_values("date")
        period_multiplier = 1.0 + out["period_adjustment_event"].to_numpy(float)
        if np.any(~np.isfinite(period_multiplier)) or np.any(period_multiplier <= 0.0):
            raise ValueError("FACPR implies a non-positive or non-finite price multiplier")
        cumulative = np.empty(len(out), dtype=float)
        running = 1.0
        # An event dated t adjusts the prior price onto t's post-event basis.
        for index in range(len(out) - 1, -1, -1):
            cumulative[index] = running
            running *= period_multiplier[index]
        out["adjustment_factor"] = cumulative
        out = out.drop(columns="period_adjustment_event")
    else:
        out["adjustment_factor"] = 1.0

    out = out.drop_duplicates("date", keep="last").sort_values("date")
    if return_col is None:
        out["total_return"] = out["spot_raw"].pct_change().fillna(0.0)
        out["return_source"] = "price_only"
    else:
        out["return_source"] = "crsp_total_return"

    if start_date is not None:
        out = out[out["date"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        out = out[out["date"] <= pd.Timestamp(end_date)]
    out = out.replace([np.inf, -np.inf], np.nan).dropna()
    out = out[
        (out["spot_raw"] > 0.0)
        & (out["adjustment_factor"] > 0.0)
        & (out["total_return"] > -1.0)
    ]
    out["spot_adjusted"] = out["spot_raw"] / out["adjustment_factor"]
    return out.reset_index(drop=True)


def clean_option_csv(
    path,
    start_date=None,
    end_date=None,
    cp_flag="C",
    exercise_style="A",
    min_dte=0,
    max_dte=90,
    chunksize=250_000,
):
    """Clean OptionMetrics rows while retaining contract identity and terms."""
    path = Path(path)
    required = [
        "date",
        "exdate",
        "cp_flag",
        "strike_price",
        "best_bid",
        "best_offer",
        "impl_volatility",
        "delta",
        "vega",
    ]
    optional = [
        "optionid",
        "secid",
        "volume",
        "open_interest",
        "exercise_style",
    ]
    probe = pd.read_csv(path, nrows=1)
    selected = []
    for name in required + optional:
        column = _pick_existing_column(probe.columns, [name], required=name in required)
        if column is not None:
            selected.append(column)

    parts = []
    for chunk in pd.read_csv(path, usecols=selected, chunksize=int(chunksize)):
        rename = {}
        canonical = {
            "date": ["date"],
            "exdate": ["exdate"],
            "cp_flag": ["cp_flag"],
            "strike_price": ["strike_price"],
            "best_bid": ["best_bid"],
            "best_offer": ["best_offer"],
            "ivol": ["impl_volatility"],
            "option_delta": ["delta"],
            "option_vega": ["vega"],
        }
        for destination, candidates in canonical.items():
            rename[_pick_existing_column(chunk.columns, candidates)] = destination
        for name in optional:
            column = _pick_existing_column(chunk.columns, [name], required=False)
            if column is not None:
                rename[column] = name
        chunk = chunk.rename(columns=rename)
        chunk["date"] = parse_wrds_dates(chunk["date"])
        chunk["exdate"] = parse_wrds_dates(chunk["exdate"])
        if start_date is not None:
            chunk = chunk[chunk["date"] >= pd.Timestamp(start_date)]
        if end_date is not None:
            chunk = chunk[chunk["date"] <= pd.Timestamp(end_date)]
        chunk = chunk[chunk["cp_flag"].astype(str).str.upper().eq(str(cp_flag).upper())]
        if exercise_style is not None and "exercise_style" in chunk:
            chunk = chunk[
                chunk["exercise_style"].astype(str).str.upper().eq(
                    str(exercise_style).upper()
                )
            ]
        numeric = [
            "strike_price",
            "best_bid",
            "best_offer",
            "ivol",
            "option_delta",
            "option_vega",
        ]
        for column in numeric:
            chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
        for column in ("volume", "open_interest"):
            if column in chunk:
                chunk[column] = pd.to_numeric(chunk[column], errors="coerce")
        chunk["option_price"] = 0.5 * (chunk["best_bid"] + chunk["best_offer"])
        chunk["option_spread"] = chunk["best_offer"] - chunk["best_bid"]
        chunk["ttm_days"] = (chunk["exdate"] - chunk["date"]).dt.days
        chunk = chunk[
            chunk["ttm_days"].between(int(min_dte), int(max_dte), inclusive="both")
        ]
        chunk = chunk.replace([np.inf, -np.inf], np.nan).dropna(
            subset=[
                "date",
                "exdate",
                "strike_price",
                "best_bid",
                "best_offer",
                "option_price",
                "ivol",
                "option_delta",
                "option_vega",
            ]
        )
        chunk = chunk[
            (chunk["best_bid"] >= 0.0)
            & (chunk["best_offer"] >= chunk["best_bid"])
            & (chunk["option_price"] > 0.0)
            & (chunk["ivol"] > 0.0)
        ]
        parts.append(chunk)

    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    if "optionid" in out:
        numeric_id = pd.to_numeric(out["optionid"], errors="coerce").astype("Int64")
        out["contract_id"] = numeric_id.astype(str)
    else:
        out["contract_id"] = (
            out["exdate"].dt.strftime("%Y%m%d")
            + "_"
            + out["strike_price"].astype(str)
            + "_"
            + out["cp_flag"].astype(str)
        )
    out = out[out["contract_id"].ne("<NA>")]
    out = out.sort_values(
        ["contract_id", "date", "option_spread", "open_interest"]
        if "open_interest" in out
        else ["contract_id", "date", "option_spread"],
        ascending=[True, True, True, False]
        if "open_interest" in out
        else [True, True, True],
    )
    out = out.drop_duplicates(["contract_id", "date"], keep="first")
    return out.reset_index(drop=True)


def infer_strike_scale(option_rows, spot_rows):
    """Infer the standard OptionMetrics strike multiplier."""
    spot = spot_rows.set_index("date")["spot_raw"]
    joined = option_rows[["date", "strike_price"]].join(spot, on="date", how="inner")
    ratio = np.nanmedian(joined["strike_price"] / joined["spot_raw"])
    if not np.isfinite(ratio):
        raise ValueError("Cannot infer strike scale from non-overlapping option and spot rows")
    candidates = np.asarray([1.0, 10.0, 100.0, 1000.0, 10000.0])
    return float(candidates[np.argmin(np.abs(np.log(np.maximum(ratio / candidates, 1e-12))))])


def _contract_path(indexed_options, contract_id, dates):
    requested = pd.MultiIndex.from_product(
        [[str(contract_id)], pd.DatetimeIndex(dates)], names=["contract_id", "date"]
    )
    return indexed_options.reindex(requested).reset_index(level=0, drop=True)


def build_contract_episodes(
    spot_df,
    option_df,
    *,
    ticker="UNKNOWN",
    n_steps=20,
    target_dte=30,
    min_start_dte=20,
    max_start_dte=45,
    max_gap_days=4,
    max_relative_spread=1.0,
):
    """Create rolling episodes with one fixed call contract per episode.

    There are ``n_steps`` decisions and therefore ``n_steps + 1`` observations.
    The option liability is sold at the initial mid and bought back at the
    terminal mid, or settled at intrinsic value when the terminal date is its
    expiry.  No episode is allowed to cross a CRSP adjustment-factor change.
    """
    n_steps = int(n_steps)
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    spot = spot_df.sort_values("date").reset_index(drop=True).copy()
    options = option_df.copy()
    if spot.empty or options.empty:
        raise ValueError("Spot and option data must both be non-empty")
    strike_scale = infer_strike_scale(options, spot)
    options["strike"] = options["strike_price"] / strike_scale
    options["relative_spread"] = options["option_spread"] / options["option_price"]
    options = options[
        options["relative_spread"].between(0.0, float(max_relative_spread), inclusive="both")
    ].copy()
    options["contract_id"] = options["contract_id"].astype(str)
    options = options.drop_duplicates(["contract_id", "date"], keep="first")
    indexed = options.set_index(["contract_id", "date"]).sort_index()
    start_groups = {date: group for date, group in options.groupby("date", sort=False)}

    arrays = {
        "spot": [],
        "spot_adjusted": [],
        "hedge_gain": [],
        "option_price": [],
        "option_delta": [],
        "option_vega": [],
        "ivol": [],
        "option_spread": [],
        "dates": [],
        "strike": [],
        "premium": [],
        "terminal_liability": [],
        "expiry_date": [],
        "contract_id": [],
        "adjustment_factor": [],
        "source_start_row": [],
        "source_end_row": [],
    }

    if "total_return" not in spot:
        spot["total_return"] = spot["spot_raw"].pct_change()
        spot["return_source"] = "price_only"
    if "return_source" not in spot:
        spot["return_source"] = "provided_total_return"

    for start in range(0, len(spot) - n_steps):
        stop = start + n_steps
        spot_path = spot.iloc[start : stop + 1]
        gaps = spot_path["date"].diff().dt.days.dropna()
        if len(gaps) and int(gaps.max()) > int(max_gap_days):
            continue
        factors = spot_path["adjustment_factor"].to_numpy(dtype=float)
        if not np.allclose(factors, factors[0], rtol=0.0, atol=1e-10):
            continue
        start_date = pd.Timestamp(spot_path.iloc[0]["date"])
        terminal_date = pd.Timestamp(spot_path.iloc[-1]["date"])
        candidates = start_groups.get(start_date)
        if candidates is None:
            continue
        candidates = candidates[
            candidates["ttm_days"].between(
                int(min_start_dte), int(max_start_dte), inclusive="both"
            )
            & candidates["exdate"].ge(terminal_date)
        ].copy()
        if candidates.empty:
            continue
        start_spot = float(spot_path.iloc[0]["spot_raw"])
        candidates["atm_distance"] = (candidates["strike"] - start_spot).abs() / start_spot
        candidates["dte_distance"] = (
            candidates["ttm_days"] - int(target_dte)
        ).abs()
        candidates = candidates.sort_values(
            ["atm_distance", "dte_distance", "relative_spread", "open_interest"]
            if "open_interest" in candidates
            else ["atm_distance", "dte_distance", "relative_spread"],
            ascending=[True, True, True, False]
            if "open_interest" in candidates
            else [True, True, True],
        ).head(1)

        path_dates = pd.DatetimeIndex(spot_path["date"])
        # Contract choice is made from inception data only. Do not search for a
        # lower-ranked contract based on which one happens to have future quotes.
        candidate = next(candidates.itertuples(index=False))
        contract_path = _contract_path(indexed, candidate.contract_id, path_dates)
        decision_path = contract_path.iloc[:n_steps]
        required = ["option_price", "option_delta", "option_vega", "ivol", "option_spread"]
        if decision_path[required].isna().any().any():
            continue
        expires_at_terminal = pd.Timestamp(candidate.exdate) == terminal_date
        if not expires_at_terminal and pd.isna(contract_path.iloc[-1]["option_price"]):
            continue
        strike = float(candidate.strike)
        terminal_spot = float(spot_path.iloc[-1]["spot_raw"])
        terminal_liability = (
            max(terminal_spot - strike, 0.0)
            if expires_at_terminal
            else float(contract_path.iloc[-1]["option_price"])
        )
        decision_path = contract_path.iloc[:n_steps]
        arrays["spot"].append(spot_path["spot_raw"].to_numpy(dtype=np.float32))
        arrays["spot_adjusted"].append(
            spot_path["spot_adjusted"].to_numpy(dtype=np.float32)
        )
        interval_returns = spot_path["total_return"].iloc[1:].to_numpy(dtype=float)
        interval_prices = spot_path["spot_raw"].iloc[:-1].to_numpy(dtype=float)
        arrays["hedge_gain"].append(
            (interval_prices * interval_returns).astype(np.float32)
        )
        for key in ("option_price", "option_delta", "option_vega", "ivol", "option_spread"):
            arrays[key].append(decision_path[key].to_numpy(dtype=np.float32))
        arrays["dates"].append(_date_int(path_dates.to_numpy()))
        arrays["strike"].append(strike)
        arrays["premium"].append(float(candidate.option_price))
        arrays["terminal_liability"].append(terminal_liability)
        arrays["expiry_date"].append(_date_int([candidate.exdate])[0])
        arrays["contract_id"].append(str(candidate.contract_id))
        arrays["adjustment_factor"].append(float(factors[0]))
        arrays["source_start_row"].append(start)
        arrays["source_end_row"].append(stop)

    if not arrays["spot"]:
        raise ValueError("No complete fixed-contract episodes passed the data-quality checks")
    result = {
        "schema_version": np.asarray(EPISODE_SCHEMA),
        "ticker": np.asarray(str(ticker).upper()),
        "n_steps": np.asarray(n_steps, dtype=np.int64),
        "strike_scale": np.asarray(strike_scale, dtype=np.float64),
        "hedge_return_source": np.asarray(str(spot["return_source"].iloc[0])),
    }
    matrix_keys = {
        "spot",
        "spot_adjusted",
        "hedge_gain",
        "option_price",
        "option_delta",
        "option_vega",
        "ivol",
        "option_spread",
        "option_spread",
        "dates",
    }
    for key, values in arrays.items():
        if key in matrix_keys:
            result[key] = np.asarray(values)
        elif key == "contract_id":
            result[key] = np.asarray(values, dtype=str)
        elif key in {"expiry_date", "source_start_row", "source_end_row"}:
            result[key] = np.asarray(values, dtype=np.int64)
        else:
            result[key] = np.asarray(values, dtype=np.float32)
    validate_episode_dataset(result)
    return result


def validate_episode_dataset(dataset):
    """Fail fast when an empirical dataset violates the v3 episode contract."""
    required = {
        "schema_version",
        "ticker",
        "n_steps",
        "hedge_return_source",
        "spot",
        "spot_adjusted",
        "hedge_gain",
        "option_price",
        "option_delta",
        "option_vega",
        "ivol",
        "option_spread",
        "dates",
        "strike",
        "premium",
        "terminal_liability",
        "expiry_date",
        "contract_id",
        "adjustment_factor",
        "source_start_row",
        "source_end_row",
    }
    missing = required.difference(dataset)
    if missing:
        raise ValueError(f"Episode dataset is missing fields: {sorted(missing)}")
    schema = str(np.asarray(dataset["schema_version"]).item())
    if schema != EPISODE_SCHEMA:
        raise ValueError(f"Expected schema {EPISODE_SCHEMA}, found {schema}")
    hedge_return_source = str(np.asarray(dataset["hedge_return_source"]).item())
    if hedge_return_source not in {
        "crsp_total_return",
        "price_only",
        "provided_total_return",
    }:
        raise ValueError(f"Unknown hedge_return_source {hedge_return_source!r}")
    spot = np.asarray(dataset["spot"])
    n_steps = int(np.asarray(dataset["n_steps"]).item())
    if n_steps < 1:
        raise ValueError("n_steps must be positive")
    if spot.ndim != 2 or spot.shape[1] != n_steps + 1:
        raise ValueError("spot must have shape [n_episodes, n_steps + 1]")
    n_episodes = spot.shape[0]
    if n_episodes < 1:
        raise ValueError("Episode dataset must contain at least one episode")
    for key in ("spot_adjusted", "dates"):
        if np.asarray(dataset[key]).shape != (n_episodes, n_steps + 1):
            raise ValueError(f"{key} must have shape [n_episodes, n_steps + 1]")
    if np.asarray(dataset["hedge_gain"]).shape != (n_episodes, n_steps):
        raise ValueError("hedge_gain must have shape [n_episodes, n_steps]")
    for key in ("option_price", "option_delta", "option_vega", "ivol", "option_spread"):
        if key in dataset and np.asarray(dataset[key]).shape != (n_episodes, n_steps):
            raise ValueError(f"{key} must have shape [n_episodes, n_steps]")
    for key in required - {"schema_version", "ticker", "n_steps", "hedge_return_source", "spot", "spot_adjusted", "hedge_gain", "dates", "option_price", "option_delta", "option_vega", "ivol"}:
        if key == "option_spread" or key not in dataset:
            continue
        if np.asarray(dataset[key]).shape != (n_episodes,):
            raise ValueError(f"{key} must have shape [n_episodes]")
    numeric_keys = [
        "spot",
        "spot_adjusted",
        "hedge_gain",
        "option_price",
        "option_delta",
        "option_vega",
        "ivol",
        "option_spread",
        "strike",
        "premium",
        "terminal_liability",
        "adjustment_factor",
    ]
    if any(not np.isfinite(np.asarray(dataset[key], dtype=float)).all() for key in numeric_keys):
        raise ValueError("Episode dataset contains NaN or infinite numeric values")
    if (
        (spot <= 0.0).any()
        or (np.asarray(dataset["spot_adjusted"]) <= 0.0).any()
        or (np.asarray(dataset["premium"]) <= 0.0).any()
        or (np.asarray(dataset["option_price"]) <= 0.0).any()
        or (np.asarray(dataset["ivol"]) <= 0.0).any()
        or (np.asarray(dataset["adjustment_factor"]) <= 0.0).any()
    ):
        raise ValueError(
            "Spot, adjusted spot, option prices, implied volatility, premium, "
            "and adjustment factors must be positive"
        )
    if (np.asarray(dataset["strike"]) <= 0.0).any():
        raise ValueError("Option strikes must be positive")
    if (np.asarray(dataset["terminal_liability"]) < 0.0).any():
        raise ValueError("Call terminal liabilities cannot be negative")
    if (np.asarray(dataset["option_spread"]) < 0.0).any():
        raise ValueError("Option spreads cannot be negative")
    if (np.asarray(dataset["option_vega"]) < 0.0).any():
        raise ValueError("Call option vegas cannot be negative")
    if not np.allclose(
        np.asarray(dataset["premium"], dtype=float),
        np.asarray(dataset["option_price"], dtype=float)[:, 0],
        rtol=1e-6,
        atol=1e-8,
    ):
        raise ValueError("Episode premium must equal the selected contract's inception mid")
    dates = np.asarray(dataset["dates"], dtype=np.int64)
    if (np.diff(dates, axis=1) <= 0).any():
        raise ValueError("Episode dates must be strictly increasing")
    if n_episodes > 1 and (np.diff(dates[:, 0]) <= 0).any():
        raise ValueError("Episodes must be stored in strictly chronological start-date order")
    source_start_rows = np.asarray(dataset["source_start_row"], dtype=np.int64)
    if n_episodes > 1 and (np.diff(source_start_rows) <= 0).any():
        raise ValueError("Episode source rows must be stored in strictly increasing order")
    if (np.asarray(dataset["expiry_date"]) < dates[:, -1]).any():
        raise ValueError("A liability contract expires before its episode ends")
    if (
        np.asarray(dataset["source_end_row"])
        - np.asarray(dataset["source_start_row"])
        != n_steps
    ).any():
        raise ValueError("Source-row span does not match n_steps")
    return True


def save_episode_dataset(dataset, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validate_episode_dataset(dataset)
    np.savez_compressed(path, **dataset)
    return path


def load_episode_dataset(path, mmap_mode=None):
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError(
            f"Legacy empirical tensor '{path}' is not supported; rebuild it with panel_data_pipeline.py"
        )
    with np.load(path, allow_pickle=False, mmap_mode=mmap_mode) as handle:
        dataset = {key: handle[key] for key in handle.files}
    validate_episode_dataset(dataset)
    return dataset


def episode_metadata(path_or_dataset):
    dataset = (
        load_episode_dataset(path_or_dataset)
        if isinstance(path_or_dataset, (str, Path))
        else path_or_dataset
    )
    validate_episode_dataset(dataset)
    dates = np.asarray(dataset["dates"], dtype=np.int64)
    return pd.DataFrame(
        {
            "episode_index": np.arange(len(dates), dtype=np.int64),
            "start_date": pd.to_datetime(date_from_int(dates[:, 0])),
            "end_date": pd.to_datetime(date_from_int(dates[:, -1])),
            "expiry_date": pd.to_datetime(
                date_from_int(np.asarray(dataset["expiry_date"], dtype=np.int64))
            ),
            "contract_id": np.asarray(dataset["contract_id"]).astype(str),
            "source_start_row": np.asarray(dataset["source_start_row"], dtype=np.int64),
            "source_end_row": np.asarray(dataset["source_end_row"], dtype=np.int64),
        }
    )


def process_panel_dataset(
    raw_dir,
    output_dir,
    tickers=None,
    start_date=None,
    end_date=None,
    *,
    n_steps=20,
    target_dte=30,
    min_start_dte=20,
    max_start_dte=45,
    max_gap_days=4,
    require_total_return=True,
):
    """Build corrected v3 episode files and a reproducible panel manifest."""
    raw_dir = Path(raw_dir)
    output_dir = Path(output_dir)
    episode_dir = output_dir / "episodes"
    clean_spot_dir = output_dir / "clean_spot"
    episode_dir.mkdir(parents=True, exist_ok=True)
    clean_spot_dir.mkdir(parents=True, exist_ok=True)
    discovered = discover_raw_pairs(raw_dir)
    if tickers is not None:
        wanted = {str(ticker).upper() for ticker in tickers}
        discovered = discovered[discovered["ticker"].isin(wanted)]

    rows = []
    for item in discovered.to_dict("records"):
        ticker = str(item["ticker"]).upper()
        if not item["complete_pair"]:
            rows.append({"ticker": ticker, "status": "missing_pair", **item})
            continue
        spot = clean_spot_csv(
            item["spot_path"],
            start_date,
            end_date,
            require_total_return=bool(require_total_return),
        )
        options = clean_option_csv(
            item["options_path"],
            start_date,
            end_date,
            min_dte=0,
            max_dte=max(90, int(max_start_dte)),
        )
        dataset = build_contract_episodes(
            spot,
            options,
            ticker=ticker,
            n_steps=n_steps,
            target_dte=target_dte,
            min_start_dte=min_start_dte,
            max_start_dte=max_start_dte,
            max_gap_days=max_gap_days,
        )
        episode_path = episode_dir / f"{ticker}_contract_episodes_v3.npz"
        clean_spot_path = clean_spot_dir / f"{ticker}_clean_spot_v3.csv"
        save_episode_dataset(dataset, episode_path)
        spot.to_csv(clean_spot_path, index=False)
        metadata = episode_metadata(dataset)
        rows.append(
            {
                "ticker": ticker,
                "status": "ok",
                "schema_version": EPISODE_SCHEMA,
                "hedge_return_source": str(dataset["hedge_return_source"].item()),
                "spot_path": str(Path(item["spot_path"]).resolve()),
                "options_path": str(Path(item["options_path"]).resolve()),
                "clean_spot_path": str(clean_spot_path.resolve()),
                "episode_path": str(episode_path.resolve()),
                "n_spot_rows": len(spot),
                "n_option_rows": len(options),
                "n_episodes": len(metadata),
                "episode_start_date": str(metadata["start_date"].min().date()),
                "episode_end_date": str(metadata["end_date"].max().date()),
                "n_steps": int(n_steps),
                "target_dte": int(target_dte),
                "strike_scale": float(np.asarray(dataset["strike_scale"]).item()),
            }
        )
    manifest = pd.DataFrame(rows)
    manifest_path = output_dir / "panel_manifest_v3.csv"
    if tickers is not None and manifest_path.exists():
        existing = pd.read_csv(manifest_path)
        requested = {str(ticker).upper() for ticker in tickers}
        if "ticker" in existing:
            existing = existing[
                ~existing["ticker"].astype(str).str.upper().isin(requested)
            ]
            manifest = pd.concat([existing, manifest], ignore_index=True, sort=False)
    if not manifest.empty and "ticker" in manifest:
        manifest = manifest.sort_values("ticker").reset_index(drop=True)
    manifest.to_csv(manifest_path, index=False)
    return manifest
