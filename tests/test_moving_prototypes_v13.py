import copy
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from deephedging.agents_torch import ProtoHedgeAgent
from deephedging import moving_prototypes_v13_utils as v13
from deephedging.moving_prototypes_v13_training import (
    V13Training, cvar, limit_behavior, load_torch, regret_loss, seed_for,
)
from deephedging.moving_prototypes_v13_selector import (
    FEATURES, conformal_upper_residual, inception_features,
)
from deephedging.run_train_torch import build_experiment_components
from deephedging.world_torch import SimpleWorld_Spot_ATM


def test_full_profile_and_fit_count():
    cfg = v13.v13_profile()
    assert cfg["seeds"] == [131003, 131009, 131017]
    assert cfg["train_samples"] == 20000
    assert cfg["base_epochs"] == 800 and cfg["continuation_epochs"] == 400
    assert int(v13.v13_workload().fits.sum()) == 45
    streams = [seed_for(seed, split, i) for seed in cfg["seeds"] for split in range(1, 50) for i in range(100)]
    assert len(streams) == len(set(streams))


def test_regret_detaches_reference_and_has_correct_gradient():
    moving = torch.tensor([1., -2., 4.], requires_grad=True)
    reference = torch.tensor([2., -3., 4.], requires_grad=True)
    penalty = regret_loss(moving, reference)
    assert float(penalty) == pytest.approx(1/3)
    penalty.backward()
    assert torch.allclose(moving.grad, torch.tensor([-1/3, 0., 0.]))
    assert reference.grad is None


def test_behavior_backtracking_only_changes_positions():
    torch.manual_seed(3)
    agent = ProtoHedgeAgent(2, 3, 1, learn_prototypes=True, projection_mode="identity",
                           prototype_init=torch.tensor([[-1., 0.], [0., 1.], [1., 0.]]))
    x = torch.randn(100, 2)
    before = agent.prototypes.detach().clone()
    actions = agent.prototype_actions_unbounded.detach().clone()
    with torch.no_grad():
        agent.prototypes[0].add_(0.8)
    fraction, change, full = limit_behavior(agent, before, x, cap=1e-5)
    assert fraction < 1 and change <= 1e-5
    assert full > 1e-5
    assert torch.equal(actions, agent.prototype_actions_unbounded)


def test_objective_and_training_match(tmp_path):
    study = v13.create_v13_study("smoke", tmp_path)
    static = v13.method("static", moving=False, regret=0.1)
    moving = v13.method("moving", behavior=.25, regret=.1)
    model = v13.v9._vanilla_model_config()
    s = v13._config(study, 13, model, static)
    m = v13._config(study, 13, model, moving)
    assert s["objective"] == m["objective"]
    assert s["objective"]["risk_aversion"] == 1
    for key in ("epochs", "batch_size", "lr", "permutation_seed", "projection_freeze_epoch"):
        assert s["training"][key] == m["training"][key]
    assert v13._options(study, s, static)["regret_weight"] == v13._options(study, m, moving)["regret_weight"]


@pytest.mark.parametrize("moving", [False, True])
def test_interrupted_fit_is_exactly_resumable(tmp_path, moving):
    study = v13.create_v13_study("smoke", tmp_path/"study")
    cfg = study["config"]
    model = dict(agent_type="protopnet", feature_list=list(v13.v9.V9_FEATURES), proto_variant="standard",
                 prototype_init=np.random.default_rng(1).normal(size=(4, 5)).astype(np.float32),
                 learn_prototypes=moving, projection_trainable=False, prototype_trust_radius=.0025)
    spec = v13.method("resume", moving=moving, behavior=.25 if moving else None, trial=moving)
    config = v13._config(study, cfg["seeds"][0], model, spec)
    opts = v13._options(study, config, spec)
    active = np.array([True, True, False, False]) if moving else None
    bank = torch.zeros(64, 5) if moving else None

    def runner(path):
        fitted = build_experiment_components(config)
        return V13Training(fitted, opts, path, "same-request", initial_active=active, state_bank=bank)

    full = runner(tmp_path/"full")
    full.fit()
    partial = runner(tmp_path/"resumed")
    partial.fit(stop_after=1)
    resumed = runner(tmp_path/"resumed")
    resumed.fit()
    a, b = load_torch(tmp_path/"full/resume.pt"), load_torch(tmp_path/"resumed/resume.pt")
    assert a["next_epoch"] == b["next_epoch"] == 2
    for key in a["state"]:
        assert torch.equal(a["state"][key], b["state"][key]), key
    assert a["best_score"] == b["best_score"]
    assert torch.equal(a["generator"], b["generator"])
    if moving:
        assert torch.equal(a["active"], b["active"])
        assert a["trials"] == b["trials"]
        assert a["cap"] == b["cap"]


def test_calibration_quantile_and_no_silent_small_sample_guarantee():
    assert conformal_upper_residual(np.arange(19), .1) == 17
    assert np.isinf(conformal_upper_residual(np.arange(3), .05))


def test_cvar_gap_is_not_cvar_of_differences():
    a, b = np.array([-10., -1., 5., 6.]), np.array([-1., -10., 5., 6.])
    assert cvar(a)-cvar(b) == 0
    assert cvar(a-b) < 0
    low, high = v13.paired_interval(a, a, .5, 10, np.random.default_rng(1))
    assert low == high == 0


def test_context_features_do_not_read_future_outcomes(tmp_path):
    study = v13.create_v13_study("smoke", tmp_path)
    model = dict(agent_type="protopnet", feature_list=list(v13.v9.V9_FEATURES),
                 prototype_init=np.zeros((4, 5), np.float32))
    gym = build_experiment_components(v13._config(study, 5, model))["gym"]
    shifts = dict(cost_s=.0002, cost_p=.0005, cost_v=.02)
    world = SimpleWorld_Spot_ATM(v13.v9._evaluation_world("stochastic_volatility", 42, 32))
    before = inception_features(gym, gym, world, shifts)
    world.data.market.payoff[:] = 1e20
    world.data.market.hedges[:] = -1e20
    world.details.rvol[:] = 999
    for value in world.data.features.per_step.values():
        value[:, 1:] = 777
    after = inception_features(gym, gym, world, shifts)
    assert before == after
    assert set(FEATURES) == set(before)


def test_clean_notebook_is_valid_and_large_by_default():
    import nbformat
    path = v13.ROOT/"notebooks/moving-prototypes-v13-targeted-movement-study.ipynb"
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "'MOVING_PROTOHEDGE_V13_PROFILE', 'large'" in code
    assert "RUN_A = RUN_B = RUN_C = RUN_D = RUN_E = True" in code
    for cell in nb.cells:
        if cell.cell_type == "code":
            compile(cell.source, path.name, "exec")
            assert cell.execution_count is None and cell.outputs == []


def test_protocol_rejects_changed_configuration(tmp_path):
    v13.create_v13_study("smoke", tmp_path)
    cfg = v13.v13_profile("smoke")
    cfg["continuation_epochs"] += 1
    with pytest.raises(ValueError):
        v13.create_v13_study(cfg, tmp_path)
