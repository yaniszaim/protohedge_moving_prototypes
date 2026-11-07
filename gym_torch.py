"""
PyTorch version of the Deep Hedging gym.
"""

import torch
import torch.nn as nn

from deephedging.prototype_loss_torch import (
    prototype_anchor_loss,
    prototype_batch_proximity_loss,
    prototype_diversity_loss,
    prototype_l2_loss,
)
from deephedging.softclip_torch import soft_clip_to_bounds


class DeepHedgingGymTorch(nn.Module):
    def __init__(
        self,
        agent,
        objective,
        feature_names=None,
        proto_diversity_weight=0.0,
        proto_l2_weight=0.0,
        proto_anchor_weight=0.0,
        proto_proximity_weight=0.0,
        similarity_entropy_weight=0.0,
        similarity_usage_balance_weight=0.0,
        similarity_margin_weight=0.0,
        similarity_margin_target=0.10,
        projection_identity_weight=0.0,
        action_penalty_weight=0.0,
        delta_penalty_weight=0.0,
        device="cpu",
    ):
        super().__init__()
        self.agent = agent.to(device)
        self.objective = objective.to(device)
        self.feature_names = list(feature_names or ["price", "delta", "time_left"])
        self.proto_diversity_weight = float(proto_diversity_weight)
        self.proto_l2_weight = float(proto_l2_weight)
        self.proto_anchor_weight = float(proto_anchor_weight)
        self.proto_proximity_weight = float(proto_proximity_weight)
        self.similarity_entropy_weight = float(similarity_entropy_weight)
        self.similarity_usage_balance_weight = float(similarity_usage_balance_weight)
        self.similarity_margin_weight = float(similarity_margin_weight)
        self.similarity_margin_target = float(similarity_margin_target)
        self.projection_identity_weight = float(projection_identity_weight)
        self.action_penalty_weight = float(action_penalty_weight)
        self.delta_penalty_weight = float(delta_penalty_weight)
        self.device = device
        self.clip_actions = not bool(getattr(self.agent, "internally_bounded_actions", False))

    def _feature_tensor(self, data, t, action, delta, pnl, cost):
        live_features = {
            "action": action,
            "delta": delta,
            "pnl": pnl[:, None],
            "cost": cost[:, None],
        }

        per_step = data["features"]["per_step"]
        for name in per_step:
            value = per_step[name]
            if value.ndim == 2:
                live_features[name] = value[:, t].to(self.device)[:, None]
            else:
                live_features[name] = value[:, t, :].to(self.device)

        cols = []
        for name in self.feature_names:
            value = live_features[name]
            if value.ndim == 1:
                value = value[:, None]
            cols.append(value)
        return torch.cat(cols, dim=-1)

    def forward(self, data, training=True, return_paths=False):
        market = data["market"]
        hedges = market["hedges"].to(self.device)
        trading_cost = market["cost"].to(self.device)
        ubnd_a = market["ubnd_a"].to(self.device)
        lbnd_a = market["lbnd_a"].to(self.device)
        ubnd_delta = market["ubnd_delta"].to(self.device) if "ubnd_delta" in market else None
        lbnd_delta = market["lbnd_delta"].to(self.device) if "lbnd_delta" in market else None
        payoff = market["payoff"].to(self.device)
        self_financing = bool(
            market.get("self_financing", torch.tensor(0.0)).detach().cpu().item()
        )

        if payoff.ndim > 1:
            payoff = payoff.squeeze(-1)

        n_batch, n_steps, n_inst = hedges.shape
        pnl = torch.zeros(n_batch, device=self.device)
        cost = torch.zeros(n_batch, device=self.device)
        delta = torch.zeros(n_batch, n_inst, device=self.device)
        action_prev = torch.zeros(n_batch, n_inst, device=self.device)
        actions = []
        deltas = []
        prototype_weights = []
        feature_sequence = []
        collect_feature_sequence = bool(
            return_paths
            or self.proto_proximity_weight
            or self.similarity_entropy_weight
            or self.similarity_usage_balance_weight
            or self.similarity_margin_weight
            or bool(getattr(self.agent, "requires_feature_sequence_regularization", False))
        )

        for t in range(n_steps):
            x_t = self._feature_tensor(data, t, action_prev, delta, pnl, cost)
            if collect_feature_sequence:
                feature_sequence.append(x_t[:, None, :])

            if return_paths:
                action, weights = self.agent(x_t, return_weights=True)
                if weights is not None:
                    prototype_weights.append(weights[:, None, :])
            else:
                action = self.agent(x_t)

            if self.clip_actions:
                action = soft_clip_to_bounds(action, lbnd_a[:, t, :], ubnd_a[:, t, :])

            if ubnd_delta is not None and lbnd_delta is not None:
                bounded_delta = torch.maximum(
                    torch.minimum(delta + action, ubnd_delta[:, t, :]),
                    lbnd_delta[:, t, :],
                )
                action = bounded_delta - delta

            cost = cost + torch.sum(torch.abs(action) * trading_cost[:, t, :], dim=1)
            delta = delta + action
            if self_financing:
                pnl = pnl + torch.sum(delta * hedges[:, t, :], dim=1)
            else:
                # Synthetic ProtoHedge stores each trade's gain to maturity.
                pnl = pnl + torch.sum(action * hedges[:, t, :], dim=1)
            action_prev = action
            actions.append(action[:, None, :])
            deltas.append(delta[:, None, :])

        actions = torch.cat(actions, dim=1)
        deltas = torch.cat(deltas, dim=1)

        if "terminal_cost" in market:
            terminal_cost = market["terminal_cost"].to(self.device)
            cost = cost + torch.sum(torch.abs(delta) * terminal_cost, dim=1)

        objective_out = self.objective(payoff=payoff, pnl=pnl, cost=cost)
        feature_sequence_tensor = torch.cat(feature_sequence, dim=1) if feature_sequence else None

        reg = torch.tensor(0.0, device=self.device)
        if self.proto_diversity_weight and hasattr(self.agent, "prototypes"):
            reg = reg + self.proto_diversity_weight * prototype_diversity_loss(self.agent.prototypes)
        if self.proto_l2_weight and hasattr(self.agent, "prototypes"):
            reg = reg + self.proto_l2_weight * prototype_l2_loss(self.agent.prototypes)
        anchor_penalty = torch.tensor(0.0, device=self.device)
        if (
            self.proto_anchor_weight
            and hasattr(self.agent, "prototypes")
            and hasattr(self.agent, "initial_prototypes")
        ):
            anchor_penalty = self.proto_anchor_weight * prototype_anchor_loss(
                self.agent.prototypes,
                self.agent.initial_prototypes,
            )
            reg = reg + anchor_penalty
        proximity_penalty = torch.tensor(0.0, device=self.device)
        if (
            self.proto_proximity_weight
            and hasattr(self.agent, "prototypes")
            and feature_sequence_tensor is not None
        ):
            batch_features = feature_sequence_tensor.reshape(-1, feature_sequence_tensor.shape[-1])
            normalized_features = self.agent._normalize(batch_features).detach()
            proximity_penalty = self.proto_proximity_weight * prototype_batch_proximity_loss(
                self.agent.prototypes,
                normalized_features,
            )
            reg = reg + proximity_penalty
        similarity_entropy_penalty = torch.tensor(0.0, device=self.device)
        similarity_usage_balance_penalty = torch.tensor(0.0, device=self.device)
        similarity_margin_penalty = torch.tensor(0.0, device=self.device)
        if (
            feature_sequence_tensor is not None
            and hasattr(self.agent, "compute_similarity")
            and (
                self.similarity_entropy_weight
                or self.similarity_usage_balance_weight
                or self.similarity_margin_weight
            )
        ):
            similarities = self.agent.compute_similarity(feature_sequence_tensor)
            flat_similarity = similarities.reshape(-1, similarities.shape[-1])
            safe_similarity = torch.clamp(flat_similarity, min=1e-8)
            if self.similarity_entropy_weight:
                entropy = -torch.sum(
                    safe_similarity * torch.log(safe_similarity), dim=-1
                ).mean()
                similarity_entropy_penalty = self.similarity_entropy_weight * entropy
                reg = reg + similarity_entropy_penalty
            if self.similarity_usage_balance_weight:
                usage = torch.clamp(flat_similarity.mean(dim=0), min=1e-8)
                usage_kl = torch.sum(usage * torch.log(usage * usage.numel()))
                similarity_usage_balance_penalty = (
                    self.similarity_usage_balance_weight * usage_kl
                )
                reg = reg + similarity_usage_balance_penalty
            if self.similarity_margin_weight and flat_similarity.shape[-1] >= 2:
                top_two = torch.topk(flat_similarity, k=2, dim=-1).values
                margin = top_two[:, 0] - top_two[:, 1]
                similarity_margin_penalty = self.similarity_margin_weight * torch.relu(
                    self.similarity_margin_target - margin
                ).mean()
                reg = reg + similarity_margin_penalty
        extra_penalties = {}
        if bool(getattr(self.agent, "has_extra_regularization", False)):
            extra_penalties = self.agent.extra_regularization(
                feature_sequence=feature_sequence_tensor,
                loss_path=objective_out["loss_path"],
            )
            for penalty in extra_penalties.values():
                reg = reg + penalty
        projection_identity_penalty = torch.tensor(0.0, device=self.device)
        if self.projection_identity_weight:
            if not hasattr(self.agent, "projection_identity_loss"):
                raise ValueError(
                    "projection_identity_weight requires a prototype agent with "
                    "projection_identity_loss"
                )
            projection_identity_penalty = (
                self.projection_identity_weight
                * self.agent.projection_identity_loss()
            )
            reg = reg + projection_identity_penalty
        action_penalty = torch.tensor(0.0, device=self.device)
        delta_penalty = torch.tensor(0.0, device=self.device)
        if self.action_penalty_weight:
            action_penalty = self.action_penalty_weight * torch.mean(torch.abs(actions))
            reg = reg + action_penalty
        if self.delta_penalty_weight:
            delta_penalty = self.delta_penalty_weight * torch.mean(torch.abs(deltas))
            reg = reg + delta_penalty

        result = {
            "loss": objective_out["loss"] + reg,
            "loss_path": objective_out["loss_path"],
            "loss_no_reg": objective_out["loss"],
            "reg": reg,
            "anchor_penalty": anchor_penalty,
            "proximity_penalty": proximity_penalty,
            "similarity_entropy_penalty": similarity_entropy_penalty,
            "similarity_usage_balance_penalty": similarity_usage_balance_penalty,
            "similarity_margin_penalty": similarity_margin_penalty,
            "projection_identity_penalty": projection_identity_penalty,
            "action_penalty": action_penalty,
            "delta_penalty": delta_penalty,
            "utility": objective_out["utility"],
            "utility0": objective_out["utility0"],
            "gains": objective_out["gains"],
            "payoff": payoff,
            "pnl": pnl,
            "cost": cost,
            "actions": actions,
            "deltas": deltas,
        }
        result.update(extra_penalties)

        if return_paths and prototype_weights:
            result["prototype_weights"] = torch.cat(prototype_weights, dim=1)
        if return_paths and feature_sequence_tensor is not None:
            result["agent_features"] = feature_sequence_tensor

        return result
