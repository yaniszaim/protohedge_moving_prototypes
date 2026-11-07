import numpy as np
import pandas as pd
import pytest

from deephedging.panel_data_pipeline import (
    EPISODE_SCHEMA,
    build_contract_episodes,
    clean_spot_csv,
    episode_metadata,
    load_episode_dataset,
    parse_wrds_dates,
    save_episode_dataset,
)


def _spot_frame(periods=18, factor_change=None):
    dates = pd.bdate_range("2022-01-03", periods=periods)
    factors = np.ones(periods)
    if factor_change is not None:
        factors[int(factor_change) :] = 0.5
    raw = 100.0 + np.arange(periods, dtype=float)
    return pd.DataFrame(
        {
            "date": dates,
            "spot_raw": raw,
            "adjustment_factor": factors,
            "spot_adjusted": raw / factors,
        }
    )


def _option_frame(spot, include_ephemeral=False):
    expiry = spot["date"].max() + pd.Timedelta(days=30)
    rows = []
    for row in spot.itertuples(index=False):
        rows.append(
            {
                "date": row.date,
                "exdate": expiry,
                "cp_flag": "C",
                "strike_price": 100000.0,
                "best_bid": 4.9,
                "best_offer": 5.1,
                "option_price": 5.0,
                "option_spread": 0.2,
                "ivol": 0.2,
                "option_delta": 0.55,
                "option_vega": 10.0,
                "ttm_days": (expiry - row.date).days,
                "contract_id": "fixed-contract",
                "open_interest": 100.0,
            }
        )
        if include_ephemeral:
            rows.append(
                {
                    "date": row.date,
                    "exdate": expiry,
                    "cp_flag": "C",
                    "strike_price": row.spot_raw * 1000.0,
                    "best_bid": 4.95,
                    "best_offer": 5.05,
                    "option_price": 5.0,
                    "option_spread": 0.1,
                    "ivol": 0.2,
                    "option_delta": 0.5,
                    "option_vega": 10.0,
                    "ttm_days": (expiry - row.date).days,
                    "contract_id": f"daily-{row.date:%Y%m%d}",
                    "open_interest": 1000.0,
                }
            )
    return pd.DataFrame(rows)


def test_wrds_numeric_yyyymmdd_dates_are_not_parsed_as_epoch_nanoseconds():
    parsed = parse_wrds_dates(pd.Series([20250102, 20250103.0, "2025-01-06"]))
    expected = pd.to_datetime(["2025-01-02", "2025-01-03", "2025-01-06"])
    pd.testing.assert_series_equal(
        parsed.reset_index(drop=True),
        pd.Series(expected),
        check_names=False,
    )


def test_crsp_adjustment_is_price_divided_by_cumulative_factor(tmp_path):
    path = tmp_path / "aapl.csv"
    pd.DataFrame(
        {
            "date": ["2020-08-28", "2020-08-31"],
            "PRC": [-500.0, -125.0],
            "CFACPR": [4.0, 1.0],
        }
    ).to_csv(path, index=False)
    cleaned = clean_spot_csv(path)
    np.testing.assert_allclose(cleaned["spot_raw"], [500.0, 125.0])
    np.testing.assert_allclose(cleaned["spot_adjusted"], [125.0, 125.0])


def test_crsp_cumulative_factor_is_reconstructed_backward_from_facpr(tmp_path):
    path = tmp_path / "qqq.csv"
    pd.DataFrame(
        {
            "date": ["2000-03-17", "2000-03-20", "2000-03-21"],
            "PRC": [100.0, 50.0, 51.0],
            # A value of one is a two-for-one split multiplier (1 + FACPR).
            "FACPR": [np.nan, 1.0, np.nan],
        }
    ).to_csv(path, index=False)
    cleaned = clean_spot_csv(path)
    np.testing.assert_allclose(cleaned["adjustment_factor"], [2.0, 1.0, 1.0])
    np.testing.assert_allclose(cleaned["spot_adjusted"], [50.0, 50.0, 51.0])


def test_crsp_total_return_is_required_for_paper_hedge_accounting(tmp_path):
    missing_path = tmp_path / "missing_return.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "PRC": [100.0, 101.0],
            "CFACPR": [1.0, 1.0],
        }
    ).to_csv(missing_path, index=False)
    with pytest.raises(KeyError, match="RET nor DlyRet"):
        clean_spot_csv(missing_path, require_total_return=True)

    path = tmp_path / "with_return.csv"
    pd.DataFrame(
        {
            "date": ["2024-01-02", "2024-01-03"],
            "PRC": [100.0, 101.0],
            "CFACPR": [1.0, 1.0],
            "RET": [0.0, 0.02],
        }
    ).to_csv(path, index=False)
    cleaned = clean_spot_csv(path, require_total_return=True)
    np.testing.assert_allclose(cleaned["total_return"], [0.0, 0.02])
    assert cleaned["return_source"].eq("crsp_total_return").all()


def test_fixed_contract_episode_has_t_plus_one_spots_and_t_decisions(tmp_path):
    spot = _spot_frame()
    dataset = build_contract_episodes(
        spot,
        _option_frame(spot),
        ticker="TEST",
        n_steps=4,
        target_dte=30,
        min_start_dte=0,
        max_start_dte=90,
    )
    assert str(dataset["schema_version"].item()) == EPISODE_SCHEMA
    assert dataset["spot"].shape[1] == 5
    np.testing.assert_allclose(dataset["hedge_gain"], np.diff(dataset["spot"], axis=1))
    assert dataset["option_price"].shape[1] == 4
    assert set(dataset["contract_id"]) == {"fixed-contract"}
    assert np.all(dataset["expiry_date"] >= dataset["dates"][:, -1])
    path = save_episode_dataset(dataset, tmp_path / "episodes.npz")
    loaded = load_episode_dataset(path)
    assert len(episode_metadata(loaded)) == len(dataset["spot"])


def test_episode_hedge_gain_uses_total_return_not_price_change():
    spot = _spot_frame()
    spot["total_return"] = 0.02
    spot["return_source"] = "crsp_total_return"
    dataset = build_contract_episodes(
        spot,
        _option_frame(spot),
        n_steps=4,
        target_dte=30,
        min_start_dte=0,
        max_start_dte=90,
    )
    expected = dataset["spot"][:, :-1] * 0.02
    np.testing.assert_allclose(dataset["hedge_gain"], expected, rtol=1e-6)
    assert dataset["hedge_return_source"].item() == "crsp_total_return"


def test_episodes_never_cross_adjustment_factor_change():
    spot = _spot_frame(factor_change=9)
    dataset = build_contract_episodes(
        spot,
        _option_frame(spot),
        n_steps=4,
        target_dte=30,
        min_start_dte=0,
        max_start_dte=90,
    )
    starts = dataset["source_start_row"]
    ends = dataset["source_end_row"]
    assert not np.any((starts < 9) & (ends >= 9))


def test_contract_selection_never_falls_back_using_future_quote_availability():
    spot = _spot_frame()
    with pytest.raises(ValueError, match="No complete fixed-contract episodes"):
        build_contract_episodes(
            spot,
            _option_frame(spot, include_ephemeral=True),
            n_steps=4,
            target_dte=30,
            min_start_dte=0,
            max_start_dte=90,
        )


def test_reordered_episode_dataset_is_rejected(tmp_path):
    spot = _spot_frame()
    dataset = build_contract_episodes(
        spot,
        _option_frame(spot),
        n_steps=4,
        target_dte=30,
        min_start_dte=0,
        max_start_dte=90,
    )
    reordered = dict(dataset)
    reordered["dates"] = dataset["dates"][::-1].copy()
    with pytest.raises(ValueError, match="chronological start-date order"):
        save_episode_dataset(reordered, tmp_path / "reordered.npz")


def test_episode_schema_requires_option_spread(tmp_path):
    spot = _spot_frame()
    dataset = build_contract_episodes(
        spot,
        _option_frame(spot),
        n_steps=4,
        target_dte=30,
        min_start_dte=0,
        max_start_dte=90,
    )
    malformed = dict(dataset)
    malformed.pop("option_spread")
    with pytest.raises(ValueError, match="option_spread"):
        save_episode_dataset(malformed, tmp_path / "missing_spread.npz")


def test_legacy_npy_is_rejected(tmp_path):
    path = tmp_path / "legacy.npy"
    np.save(path, np.zeros((2, 20, 5), dtype=np.float32))
    with pytest.raises(ValueError, match="Legacy empirical tensor"):
        load_episode_dataset(path)
