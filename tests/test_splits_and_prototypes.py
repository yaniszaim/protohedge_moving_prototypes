import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from deephedging.conformal_protohedge_utils import (
    chronological_embargo_splits,
    chronological_date_splits,
    conformal_quantile,
    nonoverlapping_episode_indices,
)
from deephedging.prototype_extraction_torch import (
    build_prototype_payload,
    build_payload_from_feature_matrix,
    extract_agent_feature_matrix,
    validate_prototype_payload,
)
from deephedging.world_torch import SimpleWorld_Spot_ATM


def _rolling_metadata(n=120, horizon=5):
    dates = pd.bdate_range("2010-01-04", periods=n + horizon)
    return pd.DataFrame(
        {
            "episode_index": np.arange(n),
            "start_date": dates[:n],
            "end_date": dates[horizon : horizon + n],
            "source_start_row": np.arange(n),
            "source_end_row": np.arange(n) + horizon,
        }
    )


def test_chronological_splits_have_no_underlying_date_overlap():
    metadata = _rolling_metadata()
    splits = chronological_embargo_splits(metadata, embargo=5)
    prior_end = None
    indexed = metadata.set_index("episode_index")
    for name in ("train", "val", "analysis_train", "calibration", "test"):
        rows = indexed.loc[splits[name]]
        if prior_end is not None:
            assert pd.Timestamp(rows["start_date"].min()) > prior_end
        prior_end = pd.Timestamp(rows["end_date"].max())


def test_nonoverlapping_sampler_removes_shared_dates():
    metadata = _rolling_metadata(n=30, horizon=5)
    selected = nonoverlapping_episode_indices(metadata, metadata["episode_index"])
    rows = metadata.set_index("episode_index").loc[selected]
    assert np.all(
        pd.to_datetime(rows["start_date"].iloc[1:]).to_numpy()
        > pd.to_datetime(rows["end_date"].iloc[:-1]).to_numpy()
    )


def test_calendar_splits_purge_boundary_crossing_episodes():
    metadata = _rolling_metadata(n=120, horizon=5)
    starts = pd.to_datetime(metadata["start_date"])
    boundaries = {
        "val": starts.iloc[25],
        "analysis_train": starts.iloc[50],
        "calibration": starts.iloc[75],
        "test": starts.iloc[100],
    }
    splits = chronological_date_splits(metadata, boundaries)
    indexed = metadata.set_index("episode_index")
    assert pd.Timestamp(indexed.loc[splits["train"], "end_date"].max()) < boundaries["val"]
    assert pd.Timestamp(indexed.loc[splits["test"], "start_date"].min()) >= boundaries["test"]


def test_split_conformal_uses_finite_sample_rank():
    scores = np.arange(1.0, 10.0)
    # ceil((9 + 1) * .8) = eighth order statistic.
    assert conformal_quantile(scores, alpha=0.2) == 8.0


def test_prototypes_are_observed_standardized_states():
    rng = np.random.default_rng(4)
    matrix = rng.normal(size=(100, 3)).astype(np.float32)
    payload = build_payload_from_feature_matrix(matrix, n_prototypes=8, random_state=4)
    for prototype in payload["prototypes"]:
        assert np.min(np.linalg.norm(payload["feature_bank"] - prototype, axis=1)) < 1e-7
    assert validate_prototype_payload(payload)


def test_prototype_payload_rejects_an_off_data_medoid():
    matrix = np.arange(90, dtype=np.float32).reshape(30, 3)
    payload = build_payload_from_feature_matrix(matrix, n_prototypes=4, random_state=2)
    payload["prototypes"] = payload["prototypes"].copy()
    payload["prototypes"][0] += 0.1
    with pytest.raises(ValueError, match="observed standardized state"):
        validate_prototype_payload(payload)


def test_logical_feature_names_can_expand_to_multiple_instrument_columns():
    rng = np.random.default_rng(8)
    matrix = rng.normal(size=(80, 5)).astype(np.float32)
    payload = build_payload_from_feature_matrix(matrix, n_prototypes=6, random_state=8)
    payload.update(
        {
            "feature_names": ["delta", "price", "time_left"],
            "input_dim": 5,
        }
    )
    assert validate_prototype_payload(payload)


def test_synthetic_vector_features_build_a_valid_payload():
    n_paths, n_steps, n_instruments = 5, 4, 2
    rng = np.random.default_rng(19)
    market = SimpleNamespace(
        hedges=rng.normal(
            size=(n_paths, n_steps, n_instruments)
        ).astype(np.float32),
        cost=np.zeros((n_paths, n_steps, n_instruments), dtype=np.float32),
        self_financing=np.asarray(0.0, dtype=np.float32),
    )
    world = SimpleNamespace(
        data=SimpleNamespace(
            market=market,
            features=SimpleNamespace(
                per_step={
                    "price": np.ones(
                        (n_paths, n_steps, n_instruments), dtype=np.float32
                    )
                    + rng.normal(
                        scale=0.1,
                        size=(n_paths, n_steps, n_instruments),
                    ).astype(np.float32),
                    "time_left": np.broadcast_to(
                        np.arange(n_steps, 0, -1, dtype=np.float32),
                        (n_paths, n_steps),
                    ),
                }
            ),
        )
    )
    result = {
        "actions": rng.normal(
            scale=0.05,
            size=(n_paths, n_steps, n_instruments),
        ).astype(np.float32)
    }
    payload = build_prototype_payload(
        world,
        n_prototypes=4,
        result=result,
        feature_names=["price", "delta", "time_left"],
        random_state=4,
    )
    assert payload["feature_names"] == ["delta", "price", "time_left"]
    assert payload["input_dim"] == 5
    assert validate_prototype_payload(payload)


def test_prototype_extraction_never_silently_reduces_requested_k():
    matrix = np.zeros((30, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="occupied clusters"):
        build_payload_from_feature_matrix(matrix, n_prototypes=4, random_state=2)


def test_original_synthetic_world_uses_terminal_gain_feature_reconstruction():
    world = SimpleWorld_Spot_ATM(
        {"black_scholes": True, "samples": 20, "steps": 4, "seed": 13}
    )
    result = {
        "actions": np.zeros(
            (world.nSamples, world.nSteps, world.nInst), dtype=np.float32
        )
    }
    payload = build_prototype_payload(
        world,
        n_prototypes=4,
        result=result,
        feature_names=["price", "delta", "time_left"],
        random_state=13,
    )
    assert payload["input_dim"] == 2 * world.nInst + 1
    assert validate_prototype_payload(payload)


def test_prototype_extraction_reconstructs_only_pretrade_live_state():
    market = SimpleNamespace(
        hedges=np.asarray([[[1.0], [2.0], [3.0]]], dtype=np.float32),
        cost=np.asarray([[[0.1], [0.2], [0.3]]], dtype=np.float32),
        self_financing=np.asarray(1.0, dtype=np.float32),
    )
    world = SimpleNamespace(
        data=SimpleNamespace(
            market=market,
            features=SimpleNamespace(per_step={}),
        )
    )
    result = {
        "actions": np.asarray([[[1.0], [2.0], [-1.0]]], dtype=np.float32)
    }
    matrix, names = extract_agent_feature_matrix(
        world,
        result,
        feature_names=["pnl", "delta", "action", "cost"],
    )
    assert names == ["action", "cost", "delta", "pnl"]
    np.testing.assert_allclose(
        matrix,
        np.asarray(
            [
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 0.1, 1.0, 1.0],
                [2.0, 0.5, 3.0, 7.0],
            ],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
