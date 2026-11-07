import numpy as np
import torch
import torch.nn as nn

from deephedging.agents_torch import (
    LocalAffineProtoHedgeAgent,
    OnManifoldProtoHedgeAgent,
    ProtoHedgeAgent,
)
from deephedging.gym_torch import DeepHedgingGymTorch
from deephedging.objectives_torch import HedgingObjective, MonetaryUtilityTorch
from deephedging.prototype_loss_torch import prototype_diversity_loss
from deephedging.real_data_sweep_torch import empirical_expected_shortfall
from deephedging.softclip_torch import soft_clip_to_bounds
from deephedging.trainer_torch import TrainerTorch


class UnitTradeAgent(nn.Module):
    internally_bounded_actions = True

    def forward(self, features, return_weights=False):
        action = torch.ones((features.shape[0], 1), dtype=features.dtype)
        return (action, None) if return_weights else action


def _gym_data(self_financing, terminal_cost=None):
    data = {
        "market": {
            "hedges": torch.tensor([[[1.0], [2.0]]]),
            "cost": torch.zeros(1, 2, 1),
            "ubnd_a": torch.full((1, 2, 1), 10.0),
            "lbnd_a": torch.full((1, 2, 1), -10.0),
            "payoff": torch.zeros(1),
            "self_financing": torch.tensor(float(self_financing)),
        },
        "features": {
            "per_step": {"price": torch.ones(1, 2)},
            "per_path": {},
        },
    }
    if terminal_cost is not None:
        data["market"]["terminal_cost"] = torch.tensor([[float(terminal_cost)]])
    return data


def test_self_financing_pnl_uses_post_trade_held_position():
    gym = DeepHedgingGymTorch(
        UnitTradeAgent(), HedgingObjective("mean", 1.0), feature_names=["price"]
    )
    result = gym(_gym_data(True), return_paths=True)
    # Held positions are 1 and 2, so PnL is 1*1 + 2*2.
    assert torch.isclose(result["pnl"], torch.tensor([5.0])).all()
    torch.testing.assert_close(result["deltas"], torch.tensor([[[1.0], [2.0]]]))


def test_synthetic_terminal_gain_accounting_is_preserved():
    gym = DeepHedgingGymTorch(
        UnitTradeAgent(), HedgingObjective("mean", 1.0), feature_names=["price"]
    )
    result = gym(_gym_data(False), return_paths=True)
    assert torch.isclose(result["pnl"], torch.tensor([3.0])).all()


def test_empirical_cost_includes_terminal_position_liquidation():
    gym = DeepHedgingGymTorch(
        UnitTradeAgent(), HedgingObjective("mean", 1.0), feature_names=["price"]
    )
    result = gym(_gym_data(True, terminal_cost=0.5), return_paths=True)
    # The final held position is two shares, closed at a per-share cost of 0.5.
    torch.testing.assert_close(result["cost"], torch.tensor([1.0]))


def test_mean_utility_has_no_trainable_cash_intercept():
    utility = MonetaryUtilityTorch("mean", 1.0)
    assert "y" not in dict(utility.named_parameters())
    torch.testing.assert_close(utility(torch.tensor([1.0, -2.0])), torch.tensor([1.0, -2.0]))


def test_diversity_regularizer_is_normalized_by_pair_count():
    assert torch.isclose(prototype_diversity_loss(torch.zeros(2, 3)), torch.tensor(1.0))
    assert torch.isclose(prototype_diversity_loss(torch.zeros(8, 3)), torch.tensor(1.0))


def test_expected_shortfall_uses_exact_worst_k_not_quantile_ties():
    values = np.asarray([-10.0, -10.0, -10.0] + [1.0] * 37)
    # ceil(.05 * 40) = 2, irrespective of a third tied observation.
    assert empirical_expected_shortfall(values, 0.05) == -10.0


def test_soft_clip_matches_protohedge_normalized_tfp_reference_values():
    actions = torch.tensor([-15.0, -7.0, 1.0, 9.0, 20.0], dtype=torch.float64)
    actual = soft_clip_to_bounds(
        actions,
        torch.tensor(-10.0, dtype=torch.float64),
        torch.tensor(10.0, dtype=torch.float64),
    )
    expected = torch.tensor(
        [-4.1249755, -2.3998433, -0.5143509, 1.4072481, 3.8669142],
        dtype=torch.float64,
    )
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    assert torch.all(actual > -10.0)
    assert torch.all(actual < 10.0)


def _proto_kwargs():
    return dict(
        input_dim=3,
        num_prototypes=4,
        output_dim=1,
        prototype_init=torch.tensor(
            [[-1.0, 0.0, 1.0], [0.0, 1.0, -1.0], [1.0, -1.0, 0.0], [0.5, 0.5, 0.5]]
        ),
        feature_mean=torch.zeros(3),
        feature_std=torch.ones(3),
        action_low=torch.tensor([-5.0]),
        action_high=torch.tensor([5.0]),
    )


def test_moving_prototypes_receive_gradients_and_static_prototypes_do_not():
    moving = ProtoHedgeAgent(**_proto_kwargs(), learn_prototypes=True)
    moving(torch.randn(12, 3)).sum().backward()
    assert moving.prototypes.grad is not None
    assert torch.isfinite(moving.prototypes.grad).all()
    static = ProtoHedgeAgent(**_proto_kwargs(), learn_prototypes=False)
    assert not isinstance(static.prototypes, nn.Parameter)


def test_static_and_moving_controls_have_identical_initial_policies():
    torch.manual_seed(41)
    static = ProtoHedgeAgent(**_proto_kwargs(), learn_prototypes=False)
    torch.manual_seed(41)
    moving = ProtoHedgeAgent(**_proto_kwargs(), learn_prototypes=True)
    features = torch.randn(25, 3)
    torch.testing.assert_close(static(features), moving(features))
    torch.testing.assert_close(
        static.prototype_actions,
        moving.prototype_actions,
    )


def test_static_checkpoint_strictly_initializes_moving_control():
    torch.manual_seed(73)
    static = ProtoHedgeAgent(**_proto_kwargs(), learn_prototypes=False)
    torch.manual_seed(91)
    moving = ProtoHedgeAgent(**_proto_kwargs(), learn_prototypes=True)
    moving.load_state_dict(static.state_dict(), strict=True)
    features = torch.randn(16, 3)
    torch.testing.assert_close(moving(features), static(features))


def test_similarity_temperature_flattens_prototype_responsibilities():
    kwargs = _proto_kwargs()
    low_temperature = ProtoHedgeAgent(
        **kwargs,
        projection_mode="identity",
        similarity_temperature=0.5,
    )
    high_temperature = ProtoHedgeAgent(
        **kwargs,
        projection_mode="identity",
        similarity_temperature=2.0,
    )
    features = torch.tensor([[0.8, -0.6, 0.1]])
    low_weights = low_temperature.compute_similarity(features)
    high_weights = high_temperature.compute_similarity(features)
    low_entropy = -torch.sum(low_weights * torch.log(low_weights))
    high_entropy = -torch.sum(high_weights * torch.log(high_weights))
    assert high_entropy > low_entropy


def test_linear_identity_projection_penalty_is_zero_at_initialization():
    agent = ProtoHedgeAgent(**_proto_kwargs(), projection_mode="linear_identity")
    torch.testing.assert_close(agent.projection_identity_loss(), torch.tensor(0.0))
    with torch.no_grad():
        agent.pre_mlp.weight[0, 0] += 0.5
    assert agent.projection_identity_loss() > 0.0


def test_paper_encoder_control_is_one_affine_layer_followed_by_relu():
    agent = ProtoHedgeAgent(**_proto_kwargs(), projection_mode="paper_single")
    assert isinstance(agent.pre_mlp, nn.Sequential)
    assert len(agent.pre_mlp) == 2
    assert isinstance(agent.pre_mlp[0], nn.Linear)
    assert isinstance(agent.pre_mlp[1], nn.ReLU)
    assert agent.pre_mlp[0].in_features == 3
    assert agent.pre_mlp[0].out_features == 3


def test_projected_prototypes_snap_to_training_states_exactly():
    kwargs = _proto_kwargs()
    bank = torch.tensor(
        [
            [-1.0, 0.0, 1.0],
            [0.0, 1.0, -1.0],
            [1.0, -1.0, 0.0],
            [0.5, 0.5, 0.5],
            [2.0, 2.0, 2.0],
        ]
    )
    agent = ProtoHedgeAgent(
        **kwargs,
        learn_prototypes=True,
        prototype_projection_bank=bank,
        prototype_projection_chunk_size=2,
    )
    with torch.no_grad():
        agent.prototypes.add_(0.13)
    diagnostics = agent.snap_prototypes_to_bank()
    expected = bank[agent.prototype_projection_indices]
    torch.testing.assert_close(agent.prototypes, expected)
    assert bool(agent.prototype_was_projected)
    assert diagnostics["unique_training_states"] == 4
    assert torch.all(agent.prototype_projection_distances > 0.0)


class _ProjectedPrototypeGym(nn.Module):
    def __init__(self):
        super().__init__()
        kwargs = _proto_kwargs()
        bank = torch.cat(
            [kwargs["prototype_init"], kwargs["prototype_init"] + 0.2], dim=0
        )
        self.agent = ProtoHedgeAgent(
            **kwargs,
            learn_prototypes=True,
            prototype_projection_bank=bank,
            prototype_projection_chunk_size=3,
        )

    def forward(self, data, training=False, return_paths=False):
        prediction = self.agent(data["x"])
        loss_path = torch.square(prediction.squeeze(-1) - data["target"])
        action = prediction[:, None, :]
        return {
            "loss": loss_path.mean(),
            "loss_path": loss_path,
            "utility": -loss_path,
            "utility0": torch.zeros_like(loss_path),
            "actions": action,
            "deltas": action,
        }


def test_trainer_projects_then_permanently_freezes_prototypes():
    gym = _ProjectedPrototypeGym()
    data = {
        "x": torch.randn(12, 3),
        "target": torch.zeros(12),
        "market": {},
    }
    trainer = TrainerTorch(
        gym,
        lr=1e-3,
        prototype_unfreeze_epoch=0,
        prototype_projection_epoch=1,
        selection_min_epoch=1,
    )
    history = trainer.train(
        train_data=data,
        val_data=data,
        train_weights=np.full(12, 1.0 / 12.0),
        val_weights=np.full(12, 1.0 / 12.0),
        n_epochs=3,
        epoch_refresh=100,
        batch_size=4,
        selection_metric="val_loss",
    )
    assert history["prototype_projection_event"]["epoch"] == 1
    assert history["optimization"]["phase"][1:] == [
        "projected_finetune",
        "projected_finetune",
    ]
    assert not gym.agent.prototypes.requires_grad
    projected = gym.agent.prototype_projection_bank[
        gym.agent.prototype_projection_indices
    ]
    torch.testing.assert_close(gym.agent.prototypes, projected)


class _PlateauGym(nn.Module):
    def __init__(self):
        super().__init__()
        self.agent = nn.Linear(1, 1, bias=False)

    def forward(self, data, training=False, return_paths=False):
        prediction = self.agent(data["x"]).squeeze(-1)
        loss_path = (prediction - data["target"]) ** 2
        zero_path = torch.zeros_like(loss_path)
        action = prediction[:, None, None]
        return {
            "loss": loss_path.mean(),
            "loss_path": loss_path,
            "utility": -loss_path,
            "utility0": zero_path,
            "actions": action,
            "deltas": action,
        }


def test_early_stopping_terminates_a_validation_plateau():
    data = {
        "x": torch.ones(8, 1),
        "target": torch.zeros(8),
        "market": {},
    }
    trainer = TrainerTorch(
        _PlateauGym(),
        lr=0.0,
        early_stopping_patience=2,
        early_stopping_min_epoch=0,
    )
    history = trainer.train(
        train_data=data,
        val_data=data,
        train_weights=np.full(8, 1.0 / 8.0),
        val_weights=np.full(8, 1.0 / 8.0),
        n_epochs=10,
        epoch_refresh=100,
        batch_size=4,
        selection_metric="val_loss",
    )
    assert history["stopped_early"]
    assert history["completed_epochs"] == 3
    assert history["stop_epoch"] == 2


def test_early_stopping_remembers_improvements_before_minimum_stop_epoch():
    data = {
        "x": torch.ones(8, 1),
        "target": torch.zeros(8),
        "market": {},
    }
    trainer = TrainerTorch(
        _PlateauGym(),
        lr=0.0,
        early_stopping_patience=2,
        early_stopping_min_epoch=5,
    )
    history = trainer.train(
        train_data=data,
        val_data=data,
        train_weights=np.full(8, 1.0 / 8.0),
        val_weights=np.full(8, 1.0 / 8.0),
        n_epochs=10,
        epoch_refresh=100,
        batch_size=4,
        selection_metric="val_loss",
    )
    assert history["stopped_early"]
    assert history["stop_epoch"] == 5
    assert history["completed_epochs"] == 6


def test_affine_variant_is_nested_at_zero_slopes():
    torch.manual_seed(7)
    standard = ProtoHedgeAgent(**_proto_kwargs(), learn_prototypes=False)
    torch.manual_seed(7)
    affine = LocalAffineProtoHedgeAgent(**_proto_kwargs(), learn_prototypes=False)
    affine.load_state_dict(
        {key: value for key, value in standard.state_dict().items() if key in affine.state_dict()},
        strict=False,
    )
    x = torch.randn(20, 3)
    torch.testing.assert_close(affine(x), standard(x))


def test_manifold_prototypes_start_static_and_stay_in_local_convex_hulls():
    initial = torch.tensor([[0.0, 0.0], [2.0, 2.0]])
    bank = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [2.0, 2.0], [1.0, 2.0], [2.0, 1.0]]
    )
    agent = OnManifoldProtoHedgeAgent(
        input_dim=2,
        num_prototypes=2,
        prototype_init=initial,
        anchor_bank=bank,
        anchor_neighbor_count=3,
        action_low=torch.tensor([-5.0]),
        action_high=torch.tensor([5.0]),
    )
    torch.testing.assert_close(agent.prototypes, initial)

    with torch.no_grad():
        agent.prototype_movement_gate.fill_(0.4)
        agent.prototype_anchor_logits.copy_(
            torch.tensor([[0.2, -0.4, 0.7], [-0.3, 0.6, 0.1]])
        )
    local = agent.anchor_bank[agent.prototype_anchor_indices]
    local_weights = torch.softmax(
        agent.prototype_anchor_logits / agent.anchor_temperature, dim=-1
    )
    gate = torch.clamp(agent.prototype_movement_gate, 0.0, 1.0)
    expected = (1.0 - gate[:, None]) * initial + gate[:, None] * torch.sum(
        local_weights[:, :, None] * local, dim=1
    )
    torch.testing.assert_close(agent.prototypes, expected)
    # Explicit barycentric coefficients are non-negative and sum to one.
    coefficients = torch.cat(
        [(1.0 - gate)[:, None], gate[:, None] * local_weights], dim=1
    )
    assert torch.all(coefficients >= 0.0)
    torch.testing.assert_close(coefficients.sum(dim=1), torch.ones(2))


def test_manifold_variant_exactly_nests_static_policy_at_zero_gate():
    kwargs = _proto_kwargs()
    bank = torch.cat(
        [
            kwargs["prototype_init"],
            kwargs["prototype_init"] + 0.25,
        ],
        dim=0,
    )
    torch.manual_seed(29)
    static = ProtoHedgeAgent(**kwargs, learn_prototypes=False)
    torch.manual_seed(29)
    manifold = OnManifoldProtoHedgeAgent(
        **kwargs,
        anchor_bank=bank,
        anchor_neighbor_count=4,
        learn_prototypes=True,
    )
    features = torch.randn(18, 3)
    torch.testing.assert_close(manifold.prototypes, static.prototypes)
    torch.testing.assert_close(manifold(features), static(features))


def test_manifold_movement_gate_has_gradient_at_static_initialization():
    agent = OnManifoldProtoHedgeAgent(
        input_dim=2,
        num_prototypes=1,
        prototype_init=torch.tensor([[0.0, 0.0]]),
        anchor_bank=torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
        anchor_neighbor_count=2,
        anchor_initial_logit_gap=0.0,
        action_low=torch.tensor([-5.0]),
        action_high=torch.tensor([5.0]),
    )
    agent.prototypes.sum().backward()
    assert agent.prototype_movement_gate.grad is not None
    assert torch.abs(agent.prototype_movement_gate.grad).sum() > 0.0


def test_manifold_movement_gate_is_projected_to_feasible_interval():
    agent = OnManifoldProtoHedgeAgent(
        input_dim=2,
        num_prototypes=2,
        prototype_init=torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
        anchor_bank=torch.tensor([[0.0, 0.0], [1.0, 1.0]]),
        anchor_neighbor_count=2,
        action_low=torch.tensor([-5.0]),
        action_high=torch.tensor([5.0]),
    )
    with torch.no_grad():
        agent.prototype_movement_gate.copy_(torch.tensor([-0.3, 1.4]))
    agent.project_prototype_parameters()
    torch.testing.assert_close(
        agent.prototype_movement_gate,
        torch.tensor([0.0, 1.0]),
    )
