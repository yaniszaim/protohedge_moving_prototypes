import json

import numpy as np
import pandas as pd
import pytest
import torch

from deephedging.agents_torch import ProtoHedgeAgent
from deephedging import moving_prototypes_v10_utils as v10
from deephedging import moving_prototypes_v9_utils as v9
from deephedging import moving_prototypes_v12_utils as v12
from deephedging.objectives_torch import HedgingObjective
from deephedging.run_train_torch import run_experiment


def test_tail_mixture_is_inactive_by_default():
    payoff = torch.tensor([-2.0, -1.0, 1.0, 3.0])
    zeros = torch.zeros_like(payoff)
    objective = HedgingObjective(risk_measure="mean", risk_aversion=0.0)
    result = objective(payoff=payoff, pnl=zeros, cost=zeros)
    expected = -result["utility"] - result["utility0"]
    assert torch.equal(result["loss_path"], expected)
    assert torch.count_nonzero(result["tail_loss_path"]) == 0


def test_tail_mixture_matches_empirical_lower_tail_loss():
    payoff = torch.tensor([-4.0, -2.0, 1.0, 3.0])
    zeros = torch.zeros_like(payoff)
    objective = HedgingObjective(
        risk_measure="mean",
        risk_aversion=0.0,
        tail_mixture_weight=0.25,
        tail_alpha=0.50,
    )
    result = objective(payoff=payoff, pnl=zeros, cost=zeros)
    primary = float((-2.0 * payoff).mean())
    tail = float(-payoff[:2].mean())
    expected = 0.75 * primary + 0.25 * tail
    assert np.isclose(float(result["loss"]), expected)


def test_sparse_mask_and_local_trust_radii_are_enforced():
    agent = ProtoHedgeAgent(
        input_dim=2,
        num_prototypes=2,
        output_dim=1,
        prototype_init=torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
        learn_prototypes=True,
        projection_mode="identity",
        prototype_trust_radii=[0.10, 0.20],
        prototype_movement_mask=[1.0, 0.0],
    )
    with torch.no_grad():
        agent.prototypes.add_(1.0)
    agent.project_prototype_parameters()
    drift = torch.linalg.vector_norm(
        agent.prototypes - agent.initial_prototypes, dim=1
    )
    assert torch.isclose(drift[0], torch.tensor(0.10), atol=1e-6)
    assert torch.isclose(drift[1], torch.tensor(0.0), atol=1e-8)

    loss = agent(torch.tensor([[0.25, 0.25]])).sum()
    loss.backward()
    assert torch.count_nonzero(agent.prototypes.grad[1]) == 0


def test_separate_consensus_optimizer_runs_end_to_end():
    world = {
        **v9.v9_scenario_config("black_scholes"),
        "samples": 96,
        "seed": 456,
        "val_world": {"samples": 48, "seed": 1457},
    }
    result = run_experiment(
        override_world=world,
        override_model={
            "agent_type": "protopnet",
            "proto_variant": "standard",
            "num_prototypes": 8,
            "prototype_path": None,
            "learn_prototypes": True,
            "feature_list": list(v9.V9_FEATURES),
            "prototype_trust_radius": 0.01,
            "projection_mode": "learned",
            "projection_trainable": False,
        },
        override_training={
            "epochs": 2,
            "batch_size": 32,
            "seed": 456,
            "selection_min_epoch": 0,
            "projection_freeze_epoch": 0,
            "prototype_lr_scale": 0.01,
            "separate_prototype_optimizer": True,
            "prototype_clipnorm": 0.5,
            "prototype_gradient_accumulation_steps": 2,
            "prototype_gradient_consensus_threshold": -1.0,
            "prototype_remove_outward_momentum": True,
        },
        override_objective={
            "risk_measure": "cvar",
            "risk_aversion": 1.0,
            "tail_mixture_weight": 0.10,
            "tail_alpha": 0.05,
        },
    )
    history = result["history"]
    agreement = history["optimization"]["prototype_gradient_agreement_rate"]
    assert len(agreement) == 2
    assert np.isfinite(agreement).all()
    assert history["separate_prototype_optimizer"] is True


def test_separate_optimizer_allows_clipped_prototype_only_epoch():
    world = {
        **v9.v9_scenario_config("black_scholes"),
        "samples": 48,
        "seed": 457,
        "val_world": {"samples": 24, "seed": 1458},
    }
    result = run_experiment(
        override_world=world,
        override_model={
            "agent_type": "protopnet",
            "proto_variant": "standard",
            "num_prototypes": 4,
            "prototype_path": None,
            "learn_prototypes": True,
            "feature_list": list(v9.V9_FEATURES),
            "prototype_trust_radius": 0.01,
            "projection_mode": "learned",
            "projection_trainable": False,
        },
        override_training={
            "epochs": 1,
            "batch_size": 24,
            "seed": 457,
            "selection_min_epoch": 0,
            "projection_freeze_epoch": 0,
            "prototype_lr_scale": 0.01,
            "separate_prototype_optimizer": True,
            "clipvalue": 1.0,
            "global_clipnorm": 1.0,
            "prototype_clipnorm": 0.5,
            "prototype_gradient_accumulation_steps": 1,
            "alternating_prototype_epochs": 1,
            "alternating_base_epochs": 1,
            "alternating_start_epoch": 0,
        },
        override_objective={
            "risk_measure": "cvar",
            "risk_aversion": 1.0,
            "tail_mixture_weight": 0.10,
            "tail_alpha": 0.05,
        },
    )
    history = result["history"]
    assert history["optimization"]["phase"] == ["prototype_only"]
    assert history["optimization"]["base_gradient_norm"] == [0.0]
    assert history["completed_epochs"] == 1


def test_empty_gradient_fix_accepts_only_compatible_cached_artifacts(tmp_path):
    old_v10_code = next(iter(v10.V10_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256))
    expected_contract = {"scenario": "black_scholes", "code_sha256": "current"}
    stored_contract = {**expected_contract, "code_sha256": old_v10_code}
    payload = {
        "v10_extraction_contract": stored_contract,
        "v10_extraction_contract_sha256": v10._json_hash(stored_contract),
    }
    assert v10._prototype_extraction_contract_compatible(
        payload, expected_contract
    )
    assert not v10._prototype_extraction_contract_compatible(
        payload, {**expected_contract, "scenario": "stochastic_volatility"}
    )

    artifact = tmp_path / "artifact"
    artifact.mkdir()
    state_path = artifact / "gym_state.pt"
    state_path.write_bytes(b"completed-state")
    old_v12_code = next(iter(v12.V12_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256))
    stored_request = {
        "scenario": "black_scholes",
        "v12_code_sha256": old_v12_code,
    }
    metadata = {
        "schema": v12.V12_ARTIFACT_SCHEMA,
        "request": stored_request,
        "request_sha256": v12._json_hash(stored_request),
        "state_sha256": v12.sha256_file(state_path),
        "code_sha256": old_v12_code,
    }
    (artifact / "metadata.json").write_text(json.dumps(metadata))
    current_request = {
        **stored_request,
        "v12_code_sha256": v12.v12_code_fingerprint(),
    }
    assert v12._artifact_ready(artifact, current_request, v12.find_repo_root())
    assert not v12._artifact_ready(
        artifact,
        {**current_request, "scenario": "stochastic_volatility"},
        v12.find_repo_root(),
    )


def test_v12_contract_guard_migrates_only_the_compatible_code_hash(tmp_path):
    path = tmp_path / "development_contract.json"
    old_code = next(iter(v12.V12_EMPTY_GRAD_CLIP_COMPATIBLE_SHA256))
    previous = {
        "schema": "moving_protohedge.v12.development_contract.v1",
        "profile": "large",
        "code_sha256": old_code,
    }
    path.write_text(json.dumps(previous))
    current = {
        **previous,
        "code_sha256": v12.v12_code_fingerprint(),
    }
    assert v12._guard_json(current, path, "V12 development contract") == path
    assert json.loads(path.read_text()) == current

    path.write_text(json.dumps(previous))
    with pytest.raises(ValueError, match="new V12 output root"):
        v12._guard_json(
            {**current, "profile": "publication"},
            path,
            "V12 development contract",
        )


def test_v12_protocol_has_disjoint_partitions_and_all_method_families():
    assert v12.v12_preflight("large")["status"] == "passed"
    profile = v12.v12_profile("large")
    development = profile["development"]
    confirmation = profile["confirmation"]
    screen = set(development["screen_seeds"])
    promotion = set(development["promotion_seeds"])
    test = set(confirmation["seeds"])
    assert not screen & promotion
    assert not screen & test
    assert not promotion & test
    assert set(v12.V12_FAMILIES).issubset(
        {spec["family"] for spec in v12.v12_development_grid()}
    )


def test_development_gate_requires_improvement_over_original_static_too():
    spec = v12.v12_development_grid()[0]
    rows = []
    for scenario in v12.V12_SCENARIOS:
        for seed in (1, 2):
            rows.append(
                {
                    "config_id": spec["config_id"],
                    "scenario": scenario,
                    "seed": seed,
                    "paired_cvar50_gap": 0.01,
                    "paired_cvar05_gap": -0.01,
                    "original_cvar50_gap": -0.01,
                    "original_cvar05_gap": -0.01,
                    "prototype_drift_mean": 0.001,
                    "gradient_agreement_rate": 1.0,
                    "projection_state_distance_from_start": 0.0,
                    "initial_train_loss_absolute_gap": 0.0,
                }
            )
    ranking = v12.rank_v12_development(
        pd.DataFrame(rows),
        specs=[spec],
        expected_seeds=(1, 2),
        minimum_cvar50_effect=0.001,
        minimum_cvar05_effect=0.001,
        minimum_win_rate=0.5,
        minimum_movement_rate=0.5,
    )["cross_world"].iloc[0]
    assert bool(ranking["utility_viable"]) is False
    assert bool(ranking["development_viable"]) is False
