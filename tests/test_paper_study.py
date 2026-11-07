import copy

import numpy as np
import pandas as pd
import pytest
import deephedging.paper_study_torch as paper_module

from deephedging.paper_study_torch import (
    FROZEN_READINESS_AMENDMENT,
    FROZEN_PAPER_PROTOCOL,
    confirmation_completeness,
    empirical_tail_observations,
    freeze_paper_protocol,
    freeze_readiness_amendment,
    minimum_episodes_for_tail_observations,
    moving_block_positions,
    paired_moving_block_bootstrap,
    seed_aware_paired_block_bootstrap,
    publication_checklist,
    summarize_synthetic_effects,
)
from deephedging.world_torch import SimpleWorld_Spot_ATM
from deephedging.moving_prototypes_phase2_utils import synthetic_environment_grid
from deephedging.moving_prototypes_v7_utils import (
    V7_DEVELOPMENT_PROTOCOL,
    freeze_v7_protocol,
    summarize_v7,
    v7_matched_specs,
)
from deephedging.moving_prototypes_v8_utils import (
    V8_DEVELOPMENT_PROTOCOL,
    freeze_v8_protocol,
    summarize_v8,
    v8_k50_specs,
    v8_k100_specs,
    v8_matched_specs,
)
from deephedging.moving_prototypes_v9_utils import (
    freeze_v9_protocol,
    v9_confirmation_model_specs,
    v9_development_grid,
    v9_evaluation_grid,
    v9_profile,
    v9_protocol,
    v9_scenario_config,
)


def test_frozen_protocol_cannot_be_changed_in_place(tmp_path):
    frozen, path = freeze_paper_protocol(tmp_path)
    assert path.exists()
    assert frozen["primary_outcome"]["name"] == "paired_cvar05_gap"
    changed = dict(FROZEN_PAPER_PROTOCOL)
    changed["confirmation"] = {
        **FROZEN_PAPER_PROTOCOL["confirmation"],
        "epochs": 111,
    }
    with pytest.raises(ValueError, match="protocol changed"):
        freeze_paper_protocol(tmp_path, changed)


def test_v7_development_protocol_is_immutable_and_keeps_outcomes_closed(tmp_path):
    frozen, path = freeze_v7_protocol(tmp_path)
    assert path.exists()
    assert frozen["outcome_firewall"]["calibration"] == "not scored"
    assert frozen["outcome_firewall"]["test"] == "not scored"

    changed = copy.deepcopy(V7_DEVELOPMENT_PROTOCOL)
    changed["convergence"]["max_epochs"] = 251
    with pytest.raises(ValueError, match="protocol changed"):
        freeze_v7_protocol(tmp_path, changed)


def test_v8_protocol_is_immutable_and_keeps_empirical_outcomes_closed(tmp_path):
    frozen, path = freeze_v8_protocol(tmp_path)
    assert path.exists()
    assert frozen["outcome_firewall"]["empirical_calibration"] == "not scored"
    assert frozen["outcome_firewall"]["empirical_test"] == "not scored"

    changed = copy.deepcopy(V8_DEVELOPMENT_PROTOCOL)
    changed["real_data"]["maximum_epochs"] = 321
    with pytest.raises(ValueError, match="protocol changed"):
        freeze_v8_protocol(tmp_path, changed)


def test_v9_protocol_is_immutable_and_matches_published_simulation_settings(tmp_path):
    frozen, path = freeze_v9_protocol(tmp_path, profile="smoke")
    assert path.exists()
    published = frozen["published_protocol"]
    assert published["epochs"] == 800
    assert published["batch_size"] == 32
    assert published["training_samples"] == 10000
    assert published["black_scholes_prototypes"] == 100
    assert published["stochastic_volatility_prototypes"] == 500
    changed = v9_protocol("smoke")
    changed["primary_outcome"] = "changed"
    with pytest.raises(ValueError, match="protocol changed"):
        from deephedging.moving_prototypes_v9_utils import _guard_json

        _guard_json(changed, path, "V9 protocol")


def test_v9_grid_and_confirmation_controls_are_architecture_matched():
    assert len(v9_development_grid()) == 27
    profile = v9_profile("large")
    selection = {
        "anchor_weight": 1e-3,
        "prototype_lr_scale": 0.1,
        "unfreeze_epoch": 50,
    }
    specs = {
        spec["name"]: spec
        for spec in v9_confirmation_model_specs(
            selection, profile["confirmation"]
        )
    }
    assert specs["moving_free_selected"]["baseline"] == "proto_static_schedule"
    assert specs["moving_projected_selected"]["baseline"] == "proto_static_schedule"
    assert specs["moving_convex_hull_selected"]["baseline"] == "proto_static_schedule"
    assert specs["moving_paper_encoder"]["baseline"] == "proto_static_paper_encoder"
    assert specs["moving_projection_frozen"]["baseline"] == "proto_static_projection_frozen"
    assert specs["moving_projected_selected"]["training"][
        "prototype_projection_epoch"
    ] == 650


def test_v9_worlds_match_published_base_settings_and_shift_tests_keep_train_bounds():
    black_scholes = v9_scenario_config("black_scholes")
    stochastic = v9_scenario_config("stochastic_volatility")

    assert black_scholes["black_scholes"] is True
    assert black_scholes["drift"] == 0.0
    assert black_scholes["rvol"] == black_scholes["ivol"] == 0.2
    assert black_scholes["steps"] == 20
    assert black_scholes["dt"] == 0.02
    assert black_scholes["cost_s"] == 0.0002

    assert stochastic["black_scholes"] is False
    assert stochastic["drift"] == 0.1
    assert stochastic["meanrev_rvol"] == 2.0
    assert stochastic["meanrev_ivol"] == 0.1
    assert stochastic["volvol_rvol"] == stochastic["volvol_ivol"] == 0.5
    assert stochastic["cost_v"] == 0.02
    assert stochastic["cost_p"] == 0.0005

    for scenario in ("black_scholes", "stochastic_volatility"):
        for shift in v9_evaluation_grid(scenario).values():
            assert "lbnd_as" not in shift
            assert "ubnd_as" not in shift
            assert "lbnd_av" not in shift
            assert "ubnd_av" not in shift


def test_v8_variants_use_architecture_matched_static_baselines():
    specs = {spec["name"]: spec for spec in v8_k100_specs()}
    assert specs["moving_strong_anchor"]["baseline"] == "proto_static"
    assert (
        specs["moving_anchor_identity_usage_1e2"]["baseline"]
        == "proto_static_identity"
    )
    assert (
        specs["moving_anchor_identity_temp2"]["baseline"]
        == "proto_static_identity_temp2"
    )
    assert (
        specs["moving_anchor_linear_identity"]["baseline"]
        == "proto_static_linear_identity"
    )


def test_v8_matched_controls_initialize_from_corresponding_static_checkpoint():
    specs = {spec["name"]: spec for spec in v8_matched_specs()}
    assert specs["matched_moving_learned_adaptive"]["initialize_from"] == "proto_static"
    assert specs["matched_moving_learned_frozen"]["initialize_from"] == "proto_static"
    assert (
        specs["matched_moving_identity"]["initialize_from"]
        == "proto_static_identity"
    )
    assert specs["matched_moving_learned_frozen"]["training"][
        "projection_freeze_epoch"
    ] == 0


def test_v8_summary_combines_counts_matched_controls_and_usage_audit(tmp_path):
    def result_frame(specs, count, stage):
        rows = []
        for ticker in ("SPY", "IWM"):
            for seed in (1, 2):
                for model_index, spec in enumerate(specs):
                    rows.append(
                        {
                            "run_key": f"{stage}|{ticker}|{seed}|{spec['name']}",
                            "ticker": ticker,
                            "seed": seed,
                            "model": spec["name"],
                            "split": "analysis_train",
                            "artifact_dir": str(tmp_path / stage / ticker / str(seed) / spec["name"]),
                            "gains_cvar05": -0.1 + 0.001 * model_index,
                            "gains_mean": 0.01 + 0.0001 * model_index,
                            "premium_adjusted_hedging_error_rmse": 0.2,
                            "cost_mean": 0.01,
                            "shortfall_prob": 0.4,
                            "selected_epoch": 100,
                            "requested_epochs": 320 if count in (50, 100) else 140,
                            "completed_epochs": 140,
                            "stopped_early": True,
                        }
                    )
        return pd.DataFrame(rows)

    def diagnostic_frame(specs):
        rows = []
        for ticker in ("SPY", "IWM"):
            for seed in (1, 2):
                for spec in specs:
                    rows.append(
                        {
                            "ticker": ticker,
                            "seed": seed,
                            "model": spec["name"],
                            "split": "analysis_train",
                            "episode_index": 0,
                            "full_active_prototypes": 8.0,
                            "full_effective_prototypes": 6.0,
                            "full_max_prototype_share": 0.3,
                            "global_soft_effective_prototypes": 7.0,
                            "global_soft_max_prototype_share": 0.25,
                            "global_hard_effective_prototypes": 6.0,
                            "global_hard_active_prototypes": 8.0,
                            "global_hard_max_prototype_share": 0.3,
                            "global_episode_dominant_active_prototypes": 6.0,
                            "prototype_action_std": 0.2,
                            "prototype_action_pair_distance_mean": 0.3,
                            "prototype_drift_mean": 0.01,
                            "prototype_bank_distance_mean": 0.02,
                            "similarity_temperature": 1.0,
                        }
                    )
        return pd.DataFrame(rows)

    k100_specs = v8_k100_specs()
    k50_specs = v8_k50_specs()
    matched_specs = v8_matched_specs()
    tables = summarize_v8(
        result_frame(k100_specs, 100, "k100"),
        diagnostic_frame(k100_specs),
        result_frame(k50_specs, 50, "k50"),
        diagnostic_frame(k50_specs),
        result_frame(matched_specs, 100, "matched"),
        diagnostic_frame(matched_specs),
        output_root=tmp_path / "summary",
    )
    assert not tables["effect_summary"].empty
    assert not tables["count_summary"].empty
    assert "usage_repaired" in tables["decision_audit"]
    assert (tmp_path / "summary" / "decision_audit.csv").exists()


def test_v7_matched_controls_share_static_checkpoint_and_isolate_projection():
    specs = {spec["name"]: spec for spec in v7_matched_specs()}
    assert all(spec["initialize_from"] == "proto_static" for spec in specs.values())
    assert specs["matched_static_adaptive_projection"]["training"].get(
        "projection_freeze_epoch"
    ) is None
    assert specs["matched_moving_adaptive_projection"]["training"].get(
        "projection_freeze_epoch"
    ) is None
    assert specs["matched_static_frozen_projection"]["training"][
        "projection_freeze_epoch"
    ] == 0
    assert specs["matched_moving_frozen_projection"]["training"][
        "projection_freeze_epoch"
    ] == 0


def test_v7_count_summary_uses_the_same_contexts_for_k100(tmp_path):
    core_models = (
        "proto_static",
        "moving_joint",
        "moving_strong_anchor",
        "moving_manifold",
        "moving_strong_usage_1e4",
        "moving_strong_usage_1e3",
    )
    core_rows = []
    core_diagnostic_rows = []
    for ticker in ("SPY", "IWM", "QQQ"):
        for seed in (1, 2):
            for model_index, model in enumerate(core_models):
                core_rows.append(
                    {
                        "run_key": f"{ticker}|{seed}|{model}|analysis_train",
                        "ticker": ticker,
                        "seed": seed,
                        "model": model,
                        "split": "analysis_train",
                        "artifact_dir": f"{ticker}/{seed}/{model}",
                        "gains_cvar05": -0.1 + 0.001 * model_index,
                        "gains_mean": 0.01,
                        "premium_adjusted_hedging_error_rmse": 0.2,
                        "selected_epoch": 100,
                        "requested_epochs": 250,
                        "completed_epochs": 140,
                        "stopped_early": True,
                    }
                )
                core_diagnostic_rows.append(
                    {
                        "ticker": ticker,
                        "seed": seed,
                        "model": model,
                        "full_active_prototypes": 20 + model_index,
                        "full_effective_prototypes": 10 + model_index,
                        "full_max_prototype_share": 0.2,
                        "full_usage_hhi": 0.1,
                        "prototype_drift_mean": 0.01 * model_index,
                        "prototype_bank_distance_mean": 0.05,
                    }
                )

    count_rows = []
    count_diagnostic_rows = []
    for ticker in ("SPY", "IWM"):
        for seed in (1, 2):
            for model in (
                "proto_static",
                "moving_strong_anchor",
                "moving_strong_usage_1e3",
            ):
                count_rows.append(
                    {
                        "run_key": f"{ticker}|{seed}|{model}|analysis_train",
                        "ticker": ticker,
                        "seed": seed,
                        "model": model,
                        "split": "analysis_train",
                        "n_prototypes_study": 25,
                        "gains_cvar05": -0.1,
                        "gains_mean": 0.01,
                        "premium_adjusted_hedging_error_rmse": 0.2,
                    }
                )
                count_diagnostic_rows.append(
                    {
                        "ticker": ticker,
                        "seed": seed,
                        "model": model,
                        "n_prototypes_study": 25,
                        "full_effective_prototypes": 9.0,
                        "full_max_prototype_share": 0.2,
                        "full_active_prototypes": 18.0,
                    }
                )

    matched_models = (
        "matched_static_adaptive_projection",
        "matched_moving_adaptive_projection",
        "matched_static_frozen_projection",
        "matched_moving_frozen_projection",
    )
    matched_rows = []
    for ticker in ("SPY", "IWM"):
        for seed in (1, 2):
            for model_index, model in enumerate(matched_models):
                matched_rows.append(
                    {
                        "ticker": ticker,
                        "seed": seed,
                        "model": model,
                        "split": "analysis_train",
                        "gains_cvar05": -0.1 + 0.001 * model_index,
                    }
                )

    tables = summarize_v7(
        pd.DataFrame(core_rows),
        pd.DataFrame(core_diagnostic_rows),
        pd.DataFrame(count_rows),
        pd.DataFrame(count_diagnostic_rows),
        pd.DataFrame(matched_rows),
        pd.DataFrame(),
        output_root=tmp_path,
    )
    k100_static = tables["count_summary"].query(
        "n_prototypes_study == 100 and model == 'proto_static'"
    ).iloc[0]
    assert k100_static["n_contexts"] == 4
    assert (tmp_path / "matched_summary.csv").exists()


def test_tail_based_readiness_requires_five_cvar_observations():
    assert minimum_episodes_for_tail_observations(0.05, 5) == 81
    assert empirical_tail_observations(80, 0.05) == 4
    assert empirical_tail_observations(81, 0.05) == 5
    assert empirical_tail_observations(94, 0.05) == 5
    assert empirical_tail_observations(100, 0.05) == 5


def test_readiness_amendment_is_immutable_and_prospective(tmp_path):
    frozen, path = freeze_readiness_amendment(tmp_path)
    assert path.exists()
    assert frozen["amended_readiness_gate"]["implied_minimum_test_episodes"] == 81

    changed = {
        **FROZEN_READINESS_AMENDMENT,
        "amended_readiness_gate": {
            **FROZEN_READINESS_AMENDMENT["amended_readiness_gate"],
            "minimum_tail_observations": 4,
        },
    }
    with pytest.raises(ValueError, match="amendment changed"):
        freeze_readiness_amendment(tmp_path, changed)

    late_root = tmp_path / "late"
    late_root.mkdir()
    (late_root / "test_partition_opened.json").write_text("{}")
    with pytest.raises(ValueError, match="after held-out evaluation"):
        freeze_readiness_amendment(late_root)


def test_moving_block_positions_are_valid_and_reproducible():
    first = moving_block_positions(57, 10, np.random.default_rng(8))
    second = moving_block_positions(57, 10, np.random.default_rng(8))
    np.testing.assert_array_equal(first, second)
    assert len(first) == 57
    assert first.min() >= 0
    assert first.max() < 57


def _paired_diagnostics():
    rows = []
    dates = pd.bdate_range("2025-01-02", periods=70)
    for ticker in ("SPY", "QQQ"):
        for seed in (1, 2):
            for episode, date in enumerate(dates):
                baseline_gain = -0.2 + 0.002 * episode
                for model, improvement in (("proto_static", 0.0), ("moving_joint", 0.05)):
                    rows.append(
                        {
                            "ticker": ticker,
                            "seed": seed,
                            "model": model,
                            "split": "test",
                            "episode_index": episode,
                            "start_date": date,
                            "end_date": date + pd.Timedelta(days=28),
                            "gains": baseline_gain + improvement,
                            "premium_adjusted_hedging_error": (
                                baseline_gain + improvement
                            ),
                            "cost": 0.02 - 0.005 * bool(improvement),
                            "trade_bound_occupancy": 0.10,
                            "path_touches_trade_bound": False,
                        }
                    )
    return pd.DataFrame(rows)


def test_paired_block_bootstrap_recomputes_cvar_with_shared_dates():
    result = paired_moving_block_bootstrap(
        _paired_diagnostics(),
        candidates=("moving_joint",),
        block_length=10,
        repeats=100,
        random_state=3,
    )
    primary = result["summary"].query("metric == 'paired_cvar05_gap'").iloc[0]
    assert primary["estimate"] == pytest.approx(0.05)
    assert primary["ci_low"] == pytest.approx(0.05)
    assert primary["ci_high"] == pytest.approx(0.05)
    assert primary["n_ticker_seed_contexts"] == 4


def test_seed_aware_bootstrap_and_leave_one_out_are_reproducible():
    result = seed_aware_paired_block_bootstrap(
        _paired_diagnostics(),
        candidates=("moving_joint",),
        block_length=10,
        repeats=100,
        random_state=9,
    )
    primary = result["summary"].query("metric == 'paired_cvar05_gap'").iloc[0]
    assert primary["estimate"] == pytest.approx(0.05)
    assert primary["ci_low"] == pytest.approx(0.05)
    assert primary["ci_high"] == pytest.approx(0.05)
    assert primary["n_seeds"] == 2
    assert set(result["leave_one_out"]["omission_level"]) == {
        "context",
        "seed",
        "ticker",
    }


def test_paired_block_bootstrap_rejects_missing_candidate_episode():
    diagnostics = _paired_diagnostics()
    drop_index = diagnostics[
        diagnostics["model"].eq("moving_joint")
        & diagnostics["ticker"].eq("SPY")
        & diagnostics["seed"].eq(1)
    ].index[0]
    diagnostics = diagnostics.drop(drop_index)
    with pytest.raises(ValueError, match="Unbalanced diagnostics"):
        paired_moving_block_bootstrap(
            diagnostics,
            candidates=("moving_joint",),
            block_length=10,
            repeats=10,
        )


def test_synthetic_effect_summary_preserves_paired_cvar_difference():
    diagnostics = _paired_diagnostics().query("ticker == 'SPY'").copy()
    diagnostics["scenario"] = "black_scholes"
    diagnostics["environment"] = "matched"
    effects = summarize_synthetic_effects(
        diagnostics,
        candidates=("moving_joint",),
    )
    aggregate = effects["aggregate"].iloc[0]
    assert aggregate["n_seeds"] == 2
    assert aggregate["cvar05_gap_mean"] == pytest.approx(0.05)
    assert aggregate["mean_gain_gap_mean"] == pytest.approx(0.05)


def test_confirmation_completeness_rejects_duplicate_episode_rows():
    rows = []
    result_rows = []
    for ticker in ("SPY", "QQQ", "IWM", "XLF"):
        for seed in (1234, 2025, 31415, 27182):
            for model in ("vanilla", "proto_static", "moving_joint", "moving_strong_anchor"):
                for split in ("analysis_train", "calibration", "test"):
                    result_rows.append(
                        {"ticker": ticker, "seed": seed, "model": model, "split": split}
                    )
                    rows.append(
                        {
                            "ticker": ticker,
                            "seed": seed,
                            "model": model,
                            "split": split,
                            "episode_index": 0,
                        }
                    )
    diagnostics = pd.DataFrame(rows)
    diagnostics = pd.concat([diagnostics, diagnostics.iloc[[0]]], ignore_index=True)
    status = confirmation_completeness(pd.DataFrame(result_rows), diagnostics)
    assert not status["complete"]
    assert status["duplicate_diagnostic_rows"] == 2


def test_synthetic_regime_shift_changes_visible_volatility_state():
    world = SimpleWorld_Spot_ATM(
        {
            "black_scholes": True,
            "samples": 32,
            "steps": 6,
            "seed": 7,
            "rvol": 0.2,
            "ivol": 0.2,
            "regime_shift_step": 3,
            "regime_shift_rvol": 0.4,
            "regime_shift_ivol": 0.4,
        }
    )
    assert np.allclose(world.details.rvol[:, :3], 0.2)
    assert np.allclose(world.details.rvol[:, 3:], 0.4)
    assert np.allclose(world.details.ivol[:, 3:], 0.4)


def test_synthetic_bound_changes_are_reserved_for_matched_retraining():
    shifted = synthetic_environment_grid("black_scholes")
    retrained = synthetic_environment_grid(
        "black_scholes", include_bound_shifts=True
    )
    assert "tight_trade_bounds" not in shifted
    assert {"tight_trade_bounds", "wide_trade_bounds"}.issubset(retrained)


def test_conformal_validation_returns_equal_context_aggregate(monkeypatch):
    class ZeroRegressor:
        def fit(self, features, outcomes):
            return self

        def predict(self, features):
            return np.zeros(len(features), dtype=float)

    monkeypatch.setattr(paper_module, "_regret_model", lambda seed: ZeroRegressor())
    rows = []
    split_starts = {
        "analysis_train": "2019-01-02",
        "calibration": "2022-01-03",
        "test": "2025-01-02",
    }
    for split, start in split_starts.items():
        dates = pd.bdate_range(start, periods=30)
        for episode, date in enumerate(dates):
            regret = 0.01 * np.sin(episode)
            for model, gains in (
                ("proto_static", 0.0),
                ("moving_joint", -regret),
            ):
                rows.append(
                    {
                        "ticker": "SPY",
                        "seed": 1,
                        "model": model,
                        "split": split,
                        "episode_index": episode,
                        "start_date": date,
                        "end_date": date,
                        "gains": gains,
                        "start_ivol": 0.2 + 0.001 * episode,
                        "trailing_vol_20": 0.1 + 0.002 * episode,
                    }
                )
    result = paper_module.validate_conformal_uncertainty(
        pd.DataFrame(rows),
        candidates=("moving_joint",),
        features=("start_ivol", "trailing_vol_20"),
    )
    aggregate = result["aggregate"]
    assert set(aggregate["method"]) == {
        "pooled_overlapping",
        "pooled_nonoverlap",
        "volatility_regime_nonoverlap",
        "rolling_nonoverlap",
        "recency_weighted_nonoverlap",
    }
    formal = aggregate[aggregate["formal_fallback_guarantee"]]
    assert set(formal["method"]) == {"pooled_nonoverlap"}
    assert {"upper_coverage", "tail_upper_coverage"}.issubset(aggregate.columns)
    assert aggregate["aggregation"].eq("equal weight per ticker-seed context").all()
    assert result["eligibility"]["eligible"].all()


def test_conformal_validation_reports_small_nonoverlap_test_support(monkeypatch):
    class ZeroRegressor:
        def fit(self, features, outcomes):
            return self

        def predict(self, features):
            return np.zeros(len(features), dtype=float)

    monkeypatch.setattr(paper_module, "_regret_model", lambda seed: ZeroRegressor())
    rows = []
    split_starts = {
        "analysis_train": "2019-01-02",
        "calibration": "2022-01-03",
        "test": "2025-01-02",
    }
    for split, start in split_starts.items():
        periods = 360 if split == "calibration" else 120
        dates = pd.bdate_range(start, periods=periods)
        for episode, date in enumerate(dates):
            regret = 0.01 * np.sin(episode)
            for model, gains in (("proto_static", 0.0), ("moving_joint", -regret)):
                rows.append(
                    {
                        "ticker": "SPY",
                        "seed": 1,
                        "model": model,
                        "split": split,
                        "episode_index": episode,
                        "start_date": date,
                        "end_date": date + pd.Timedelta(days=27),
                        "gains": gains,
                        "start_ivol": 0.2 + 0.001 * episode,
                        "trailing_vol_20": 0.1 + 0.002 * episode,
                    }
                )
    result = paper_module.validate_conformal_uncertainty(
        pd.DataFrame(rows),
        candidates=("moving_joint",),
        features=("start_ivol", "trailing_vol_20"),
    )
    eligibility = result["eligibility"].iloc[0]
    assert eligibility["eligible"]
    assert 1 <= eligibility["n_test_nonoverlap"] < 10
    formal = result["summary"].query("method == 'pooled_nonoverlap'")
    assert not formal.empty
    assert formal["low_test_support"].all()


def test_adjusted_regime_information_corrects_many_label_bias():
    frame = pd.DataFrame(
        {
            "realized_vol": np.tile([0.1, 0.2, 0.3], 30),
            "dominant_prototype": np.arange(90),
        }
    )
    assert paper_module._safe_nmi(frame, "realized_vol") > 0.0
    assert paper_module._safe_ami(frame, "realized_vol") == pytest.approx(0.0)


def test_publication_checklist_rejects_partial_robustness_outputs():
    partial = pd.DataFrame(
        [
            {
                "scenario": "black_scholes",
                "environment": "matched",
                "seed": 1234,
                "model": "proto_static",
                "split": "test",
            }
        ]
    )
    checklist = publication_checklist(
        confirmation={"complete": False},
        synthetic={"results": partial},
    ).set_index("component")
    assert not bool(checklist.loc["synthetic_shift_stress", "complete"])
    assert not bool(checklist.loc["synthetic_matched_retraining", "complete"])
    assert not bool(checklist.loc["frozen_confirmation", "complete"])
