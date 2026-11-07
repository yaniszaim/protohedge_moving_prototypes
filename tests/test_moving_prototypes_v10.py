import copy

import pandas as pd
import pytest

from deephedging.moving_prototypes_v10_utils import (
    V10_SCENARIOS,
    _guard_json,
    freeze_v10_protocol,
    rank_v10_development,
    v10_continuation_pair_spec,
    v10_development_grid,
    v10_profile,
    v10_protocol,
)


def test_v10_profile_has_a_strict_development_confirmation_firewall():
    for name in ("smoke", "large", "publication"):
        profile = v10_profile(name)
        development = profile["development"]
        development_seeds = set(development["screen_seeds"]) | set(
            development["promotion_seeds"]
        )
        confirmation_seeds = set(profile["confirmation"]["seeds"])
        assert development_seeds.isdisjoint(confirmation_seeds)
        assert set(development["screen_seeds"]).isdisjoint(
            development["promotion_seeds"]
        )


def test_v10_protocol_is_immutable_and_prespecifies_both_worlds(tmp_path):
    frozen, path = freeze_v10_protocol(tmp_path, profile="smoke")
    assert path.exists()
    assert frozen["prototype_counts"] == {
        "black_scholes": 100,
        "stochastic_volatility": 500,
    }
    assert frozen["development"]["one_rule_for_both_worlds"] is True
    assert frozen["causal_pair"]["projection_frozen_from_continuation_epoch_zero"]

    changed = copy.deepcopy(v10_protocol("smoke"))
    changed["primary_estimand"] = "changed after freezing"
    with pytest.raises(ValueError, match="changed"):
        _guard_json(changed, path, "V10 protocol")


def test_v10_continuations_freeze_projection_and_only_add_active_movement_terms():
    free = v10_development_grid(limit=1)[0]
    free_pair = v10_continuation_pair_spec(7, 20, 32, free)
    assert free_pair["static_training"]["projection_freeze_epoch"] == 0
    assert free_pair["moving_training"]["projection_freeze_epoch"] == 0
    assert free_pair["moving_training"]["prototype_unfreeze_epoch"] == 0
    assert free_pair["training_differences"] == [
        "proto_anchor_weight",
        "prototype_lr_scale",
    ]

    projected = {**free, "geometry": "projected", "config_id": "candidate__projected"}
    projected_pair = v10_continuation_pair_spec(7, 20, 32, projected)
    assert projected_pair["moving_training"]["prototype_projection_epoch"] == 15
    assert projected_pair["static_training"]["prototype_projection_epoch"] is None
    assert projected_pair["static_training"]["selection_min_epoch"] == 15
    assert projected_pair["moving_training"]["selection_min_epoch"] == 15


def test_v10_selection_uses_the_worse_world_not_the_best_single_world():
    rows = []
    effects = {
        "one_world_only": {"black_scholes": 0.10, "stochastic_volatility": -0.02},
        "balanced": {"black_scholes": 0.01, "stochastic_volatility": 0.02},
    }
    for config_id, by_world in effects.items():
        for scenario in V10_SCENARIOS:
            for seed in (1, 2):
                rows.append(
                    {
                        "model": "moving_projection_stabilized_free",
                        "config_id": f"{config_id}__free",
                        "base_config_id": config_id,
                        "anchor_weight": 1e-3,
                        "prototype_lr_scale": 0.05,
                        "geometry": "free",
                        "scenario": scenario,
                        "seed": seed,
                        "paired_cvar50_gap": by_world[scenario],
                        "paired_cvar05_gap": by_world[scenario] / 2.0,
                        "prototype_drift_mean": 0.1,
                        "projection_state_distance_from_start": 0.0,
                    }
                )
    ranking = rank_v10_development(
        pd.DataFrame(rows), expected_seeds=(1, 2)
    )["cross_world"]
    assert ranking.iloc[0]["base_config_id"] == "balanced"
    assert bool(ranking.iloc[0]["both_worlds_positive"])
