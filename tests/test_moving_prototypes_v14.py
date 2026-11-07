import copy
import json

import numpy as np
import pandas as pd
import pytest
import torch

from deephedging import moving_prototypes_v14_utils as v14
from deephedging.agents_torch import ProtoHedgeAgent
from deephedging.moving_prototypes_v14_training import (
    V14Training, accept_transaction, behavior_change, limit_joint_behavior,
    load_torch, seed_for, state_hash, transaction_snapshot,
)
from deephedging.moving_prototypes_v14_selector import (
    FEATURES, context_labels, fit_predictors, select_risk_threshold, split_fold,
)
from deephedging.run_train_torch import build_experiment_components


def assert_nested_equal(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_nested_equal(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for left, right in zip(a, b):
            assert_nested_equal(left, right)
    else:
        assert a == b


def runner_fixture(tmp_path, spec):
    study = v14.create_v14_study("smoke", tmp_path/"study")
    model = dict(agent_type="protopnet", feature_list=list(v14.v9.V9_FEATURES), proto_variant="standard",
                 prototype_init=np.random.default_rng(1).normal(size=(6, 5)).astype(np.float32),
                 learn_prototypes=spec["moving"], projection_trainable=False, prototype_trust_radius=.0025)
    config = v14._config(study, study["config"]["seeds"][0], model, spec)
    opts = v14._options(study, config, spec)
    active = np.array([True, True, False, False, False, False]) if spec["moving"] else None
    bank = torch.zeros(32, 5) if spec["moving"] else None
    def make(path):
        components = build_experiment_components(config)
        return V14Training(components, opts, path, "same-request", initial_active=active, state_bank=bank)
    return make


def test_profile_and_matched_objective(tmp_path):
    cfg = v14.v14_profile()
    assert cfg["seeds"] == [141003, 141009, 141017, 141029]
    assert cfg["prototype_counts"] == [50, 100, 150, 250, 350, 500]
    assert cfg["train_samples"] == 20000 and cfg["base_epochs"] == 800
    assert cfg["continuation_epochs"] == 400 and cfg["selector_paths"] == 50000
    workload = v14.v14_workload()
    assert workload.minimum_fits.sum() == 120 and workload.maximum_fits.sum() == 140
    streams = [seed_for(seed, split, i) for seed in cfg["seeds"] for split in range(1, 80) for i in range(20)]
    assert len(streams) == len(set(streams))
    study = v14.create_v14_study("smoke", tmp_path)
    s = v14._config(study, 42, v14.v9._vanilla_model_config(), v14.method("s", moving=False, accept=True))
    m = v14._config(study, 42, v14.v9._vanilla_model_config(), v14.method("m", accept=True, joint=.25))
    assert s["objective"] == m["objective"]
    assert s["objective"]["risk_aversion"] == 1 and s["objective"]["tail_mixture_weight"] == 0
    for key in ("epochs", "batch_size", "lr", "permutation_seed", "projection_freeze_epoch"):
        assert s["training"][key] == m["training"][key]


def test_js_and_action_backtracking():
    torch.manual_seed(7)
    agent = ProtoHedgeAgent(2, 3, 1, learn_prototypes=True, projection_mode="identity",
                           prototype_init=torch.tensor([[-1., 0.], [0., 1.], [1., 0.]]))
    bank = torch.randn(60, 2)
    before = agent.prototypes.detach().clone()
    actions = agent.prototype_actions_unbounded.detach().clone()
    assert behavior_change(agent, before, bank) == (0., 0.)
    with torch.no_grad():
        agent.prototypes[0].add_(1.)
    fraction, js, rms, full = limit_joint_behavior(agent, before, bank, 1e-6, 1e-5)
    assert fraction < 1 and js <= 1e-6 and rms <= 1e-5
    assert full[0] > 1e-6
    assert torch.equal(actions, agent.prototype_actions_unbounded)


def test_dry_run_restores_parameters_and_moments(tmp_path):
    run = runner_fixture(tmp_path, v14.method("joint", joint=.25))(tmp_path/"dry")
    run.trainer._set_optimization_phase(0)
    opts = [run.trainer.optimizer, run.trainer.prototype_optimizer]
    before = transaction_snapshot(run.gym, opts)
    run._calibrate_budgets()
    assert_nested_equal(before, transaction_snapshot(run.gym, opts))
    assert len(run.calibration_proposals) == 3
    assert run.budgets["routing_js"] > 0 and run.budgets["action_rms"] > 0


@pytest.mark.parametrize("favorable", [True, False])
def test_exact_transaction_acceptance_and_rollback(favorable):
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=.1)
    before = transaction_snapshot(model, [optimizer])
    (-model.weight.sum()).backward()
    optimizer.step()
    proposal_hash = state_hash(model.state_dict())
    def evaluate():
        value = float(model.weight.detach().item())
        return [np.full(16, value), np.full(16, value if favorable else -value)]
    attempts, result = accept_transaction(model, [optimizer], before, evaluate)
    assert result["accepted"] is favorable
    if favorable:
        assert len(attempts) == 1
        assert result["accepted_sha"] == proposal_hash == state_hash(model.state_dict())
    else:
        assert len(attempts) == 2
        assert_nested_equal(before, transaction_snapshot(model, [optimizer]))


def test_half_candidate_is_checked_and_committed_exactly():
    model = torch.nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.zero_()
    optimizer = torch.optim.Adam(model.parameters(), lr=.1)
    before = transaction_snapshot(model, [optimizer])
    (-model.weight.sum()).backward()
    optimizer.step()
    full = float(model.weight.detach().item())
    def evaluate():
        value = float(model.weight.detach().item())
        return [np.full(16, value), np.full(16, value)]
    attempts, decision = accept_transaction(model, [optimizer], before, evaluate,
                                           feasible=lambda: float(model.weight.detach().item()) < full*.75)
    assert len(attempts) == 2 and not attempts[0]["feasible"]
    assert decision["accepted"] and decision["fraction"] == .5
    assert float(model.weight.detach().item()) == pytest.approx(full*.5)
    assert decision["accepted_sha"] == attempts[1]["evaluated_sha"] == state_hash(model.state_dict())


@pytest.mark.parametrize("name,moving,joint,accept", [
    ("joint", True, .25, False), ("accepted_moving", True, .25, True),
    ("accepted_static", False, None, True), ("legacy", True, None, False)])
def test_exact_resume(tmp_path, name, moving, joint, accept):
    make = runner_fixture(tmp_path, v14.method(name, moving=moving, joint=joint, accept=accept,
                                              behavior=.25 if name == "legacy" else None))
    full = make(tmp_path/"full")
    full.fit()
    partial = make(tmp_path/"resumed")
    partial.fit(stop_after=1)
    resumed = make(tmp_path/"resumed")
    resumed.fit()
    a, b = load_torch(tmp_path/"full/resume.pt"), load_torch(tmp_path/"resumed/resume.pt")
    for key in ("state", "optimizer", "prototype_optimizer", "generator", "best", "best_score",
                "best_epoch", "budgets", "updates", "accepted_movement_steps", "best_train_metrics"):
        assert_nested_equal(a[key], b[key])
    assert a["next_epoch"] == b["next_epoch"] == 2
    assert "training_cvar50" in a["trace"][0]
    assert "training_hedged_threshold_loss" in a["trace"][0]


def test_context_labels_recompute_pooled_cvar():
    moving = [np.array([-10., -9., -8., -7.]), np.array([1., 2., 3., 4.])]
    static = [np.zeros(4), np.zeros(4)]
    labels = context_labels(moving, static, repeats=5, seed=12, precision=2)
    assert labels["moving_cvar50_b2"] == -8.5
    assert labels["moving_cvar50_b2"] != np.mean([-9.5, 1.5])


def selector_table():
    rows = []
    rng = np.random.default_rng(14)
    for seed in range(4):
        for split in ("train", "calibration", "test"):
            for index in range(8):
                rows.append(dict(seed=seed, split=split, context_id=f"{seed}:{split}:{index}",
                                 disadvantage_b1=rng.normal(), **dict(zip(FEATURES, rng.normal(size=len(FEATURES))))))
    return pd.DataFrame(rows)


def test_selector_pair_isolation_and_no_test_label_fitting():
    table = selector_table()
    train, cal, test = split_fold(table, 3)
    assert set(train.seed) == {0, 1, 2} and set(cal.seed) == set(test.seed) == {3}
    first = fit_predictors(train, cal, test, 1)
    changed = test.copy()
    changed.disadvantage_b1 = 1e20
    second = fit_predictors(train, cal, changed, 1)
    for name in first:
        for a, b in zip(first[name], second[name]):
            np.testing.assert_array_equal(a, b)


def test_risk_gate_handles_too_few_contexts_and_harm():
    cutoff, grid = select_risk_threshold(np.zeros(8), np.zeros(8, bool), [0., 1.], .1, .005)
    assert np.isneginf(cutoff)
    cutoff, grid = select_risk_threshold(np.zeros(200), np.ones(200, bool), [0., 1.], .1, .005)
    assert np.isneginf(cutoff)
    cutoff, grid = select_risk_threshold(np.zeros(200), np.zeros(200, bool), [0., 1.], .1, .005)
    assert np.isfinite(cutoff)


def test_protocol_refuses_changes_and_v13_root(tmp_path):
    v14.create_v14_study("smoke", tmp_path/"study")
    changed = v14.v14_profile("smoke")
    changed["continuation_epochs"] += 1
    with pytest.raises(ValueError):
        v14.create_v14_study(changed, tmp_path/"study")
    with pytest.raises(ValueError):
        v14.create_v14_study("smoke", tmp_path/"moving_prototypes_v13"/"wrong")


@pytest.mark.parametrize("accepted", [False, True])
def test_size_sweep_keeps_selected_methods_matched(tmp_path, monkeypatch, accepted):
    study = v14.create_v14_study("smoke", tmp_path/"study")
    joint = v14.method("joint_tight", joint=.25)
    moving = v14.method("accepted_moving", joint=.25, accept=True) if accepted else joint
    static = v14.method("accepted_static", moving=False, accept=True) if accepted else v14.method("static", moving=False)
    choices = {"behavior_choice": {"moving": joint},
               "movement_choice": {"moving": moving, "static": static}}
    monkeypatch.setattr(v14, "read_choice", lambda _, name: choices[name])
    specs = v14.size_methods(study)
    assert len(specs) == (4 if accepted else 3)
    assert {s["name"] for s in specs} >= {"static", "moving_reference", moving["name"], static["name"]}
    pairs = v14.comparison_pairs(study)
    keys = {(k, m["name"], s["name"]) for k, m, s in pairs}
    assert len(keys) == len(pairs)
    for k in study["config"]["prototype_counts"]:
        assert (k, moving["name"], static["name"]) in keys
        if accepted:
            assert (k, "accepted_moving", "static") in keys
            assert (k, "accepted_static", "static") in keys


def test_notebook_is_valid_and_large_by_default():
    import nbformat
    path = v14.ROOT/"notebooks/moving-prototypes-v14-controlled-movement-deployment.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
    assert "'MOVING_PROTOHEDGE_V14_PROFILE', 'large'" in source
    assert "RUN_A = RUN_B = RUN_C = RUN_D = RUN_E = True" in source
    for cell in notebook.cells:
        if cell.cell_type == "code":
            compile(cell.source, path.name, "exec")
    # Saved completed outputs are legitimate history; never require clearing them.
