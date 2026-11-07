import copy

import pandas as pd
import pytest
import torch

from deephedging.agents_torch import ProtoHedgeAgent
from deephedging.gym_torch import DeepHedgingGymTorch
from deephedging.moving_prototypes_v11_utils import (
    V11_FAMILIES,
    V11_SCENARIOS,
    _guard_json,
    freeze_v11_protocol,
    rank_v11_development,
    v11_continuation_pair_spec,
    v11_development_grid,
    v11_profile,
    v11_protocol,
)
from deephedging.objectives_torch import HedgingObjective
from deephedging.trainer_torch import TrainerTorch


def test_v11_seed_firewall_and_family_coverage():
    for name in ("smoke", "large", "publication"):
        profile = v11_profile(name)
        development = profile["development"]
        screen = set(development["screen_seeds"])
        promotion = set(development["promotion_seeds"])
        confirmation = set(profile["confirmation"]["seeds"])
        assert screen.isdisjoint(promotion)
        assert (screen | promotion).isdisjoint(confirmation)

    grid = v11_development_grid()
    assert {row["family"] for row in grid} == set(V11_FAMILIES)
    assert len(grid) == 12
    assert {row["family"] for row in v11_development_grid(limit=4)} == set(
        V11_FAMILIES
    )


def test_v11_protocol_is_immutable(tmp_path):
    frozen, path = freeze_v11_protocol(tmp_path, profile="smoke")
    assert path.exists()
    assert frozen["prototype_counts"] == {
        "black_scholes": 100,
        "stochastic_volatility": 500,
    }
    assert frozen["causal_controls"][
        "alternating_static_control_idles_on_prototype_only_epochs"
    ]

    changed = copy.deepcopy(v11_protocol("smoke"))
    changed["primary_estimand"] = "changed"
    with pytest.raises(ValueError, match="changed"):
        _guard_json(changed, path, "V11 protocol")


def test_trust_region_projects_each_prototype_to_its_own_ball():
    initial = torch.zeros(3, 2)
    agent = ProtoHedgeAgent(
        input_dim=2,
        num_prototypes=3,
        prototype_init=initial,
        learn_prototypes=True,
        projection_mode="identity",
        prototype_trust_radius=0.25,
    )
    with torch.no_grad():
        agent.prototypes.copy_(
            torch.tensor([[1.0, 0.0], [0.0, -2.0], [0.1, 0.1]])
        )
    agent.project_prototype_parameters()
    drift = torch.linalg.vector_norm(agent.prototypes - initial, dim=1)
    assert torch.all(drift <= 0.250001)
    assert drift[0].item() == pytest.approx(0.25, abs=1e-6)
    assert drift[1].item() == pytest.approx(0.25, abs=1e-6)
    assert torch.allclose(agent.prototypes[2], torch.tensor([0.1, 0.1]))


def test_alternating_static_control_matches_action_update_schedule():
    agent = ProtoHedgeAgent(
        input_dim=3,
        num_prototypes=4,
        prototype_init=torch.zeros(4, 3),
        learn_prototypes=False,
        projection_mode="identity",
    )
    gym = DeepHedgingGymTorch(
        agent=agent,
        objective=HedgingObjective("cvar", 1.0),
        feature_names=["delta", "price", "time_left"],
    )
    trainer = TrainerTorch(
        gym,
        alternating_prototype_epochs=1,
        alternating_base_epochs=1,
        alternating_start_epoch=0,
        alternating_static_control=True,
    )
    assert trainer._set_optimization_phase(0) == "idle_control"
    assert not any(parameter.requires_grad for parameter in gym.parameters())
    assert trainer._set_optimization_phase(1) == "base_only"
    assert any(parameter.requires_grad for parameter in gym.parameters())


def test_v11_pair_uses_equal_permutations_and_matched_alternation():
    spec = next(
        row
        for row in v11_development_grid()
        if row["family"] == "trust_alternating"
    )
    pair = v11_continuation_pair_spec(17, 20, 32, spec)
    static = pair["static_training"]
    moving = pair["moving_training"]
    assert static["permutation_seed"] == moving["permutation_seed"]
    assert static["alternating_static_control"] is True
    assert moving.get("alternating_static_control", False) is False
    assert static["projection_freeze_epoch"] == 0
    assert moving["projection_freeze_epoch"] == 0
    assert moving["proto_diversity_weight"] == 0.0
    assert moving["proto_l2_weight"] == 0.0


def test_v11_ranking_rejects_a_tiny_fragile_effect():
    specs = v11_development_grid(limit=2)
    rows = []
    effects = {
        specs[0]["config_id"]: {
            "black_scholes": [1e-6, -1e-6, 1e-6, -1e-6, 1e-6],
            "stochastic_volatility": [1e-6] * 5,
        },
        specs[1]["config_id"]: {
            "black_scholes": [1e-4] * 5,
            "stochastic_volatility": [8e-5] * 5,
        },
    }
    for spec in specs:
        for scenario in V11_SCENARIOS:
            for seed, effect in enumerate(effects[spec["config_id"]][scenario]):
                rows.append(
                    {
                        "config_id": spec["config_id"],
                        "scenario": scenario,
                        "seed": seed,
                        "paired_cvar50_gap": effect,
                        "paired_cvar05_gap": effect,
                        "prototype_drift_mean": 0.001,
                        "projection_state_distance_from_start": 0.0,
                        "initial_train_loss_absolute_gap": 0.0,
                    }
                )
    ranking = rank_v11_development(
        pd.DataFrame(rows),
        specs=specs,
        expected_seeds=range(5),
        minimum_effect=5e-5,
        minimum_win_rate=0.6,
        minimum_movement_rate=0.6,
    )["cross_world"]
    assert ranking.iloc[0]["config_id"] == specs[1]["config_id"]
    assert bool(ranking.iloc[0]["development_viable"])
    fragile = ranking[ranking["config_id"].eq(specs[0]["config_id"])].iloc[0]
    assert not bool(fragile["development_viable"])
