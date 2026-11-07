"""
PyTorch monetary-utility objectives matching the TensorFlow Deep Hedging setup.
"""

import torch
import torch.nn as nn


class MonetaryUtilityTorch(nn.Module):
    def __init__(self, utility="exp2", lmbda=1.0, init_y=0.0):
        super().__init__()
        self.utility = str(utility)
        self.lmbda = float(lmbda)
        initial = torch.tensor(float(init_y), dtype=torch.float32)
        if self.utility in ["mean", "expectation"] or self.lmbda < 1e-12:
            self.register_buffer("y", initial)
        else:
            self.y = nn.Parameter(initial)

    def _utility_values(self, x):
        lmbda = self.lmbda
        gains = x + self.y

        if lmbda < 1e-12:
            return gains

        if self.utility in ["mean", "expectation"]:
            return gains

        if self.utility == "cvar":
            return (1.0 + lmbda) * torch.minimum(
                gains, torch.zeros_like(gains)
            ) - self.y

        if self.utility in ["exp", "entropy"]:
            inf = torch.min(x).detach()
            return (1.0 - torch.exp(-lmbda * (gains - inf))) / lmbda - self.y + inf

        if self.utility == "exp2":
            g1 = torch.maximum(gains, torch.zeros_like(gains))
            g2 = torch.minimum(gains, torch.zeros_like(gains))
            u1 = (1.0 - torch.exp(-lmbda * g1)) / lmbda - self.y
            u2 = g2 - 0.5 * lmbda * g2 * g2 - self.y
            return torch.where(gains > 0.0, u1, u2)

        if self.utility == "quad":
            x0 = 1.0 / lmbda
            xx = torch.minimum(gains - x0, torch.zeros_like(gains))
            return -0.5 * lmbda * (xx ** 2) + 0.5 * lmbda * (x0 ** 2) - self.y

        if self.utility == "vicky":
            return (
                1.0
                + lmbda * gains
                - torch.sqrt(1.0 + (lmbda * gains) ** 2)
            ) / lmbda - self.y

        raise ValueError(f"unknown utility {self.utility}")

    def forward(self, x):
        return self._utility_values(x)


class HedgingObjective(nn.Module):
    """
    Wrapper that mirrors the original TensorFlow gym setup:
    one utility for hedged gains and one baseline utility for the unhedged payoff.
    """

    def __init__(
        self,
        risk_measure="exp2",
        risk_aversion=1.0,
        tail_mixture_weight=0.0,
        tail_alpha=0.05,
    ):
        super().__init__()
        self.utility = MonetaryUtilityTorch(risk_measure, risk_aversion)
        self.utility0 = MonetaryUtilityTorch(risk_measure, risk_aversion)
        self.tail_mixture_weight = float(tail_mixture_weight)
        self.tail_alpha = float(tail_alpha)
        if not 0.0 <= self.tail_mixture_weight <= 1.0:
            raise ValueError("tail_mixture_weight must lie in [0, 1]")
        if not 0.0 < self.tail_alpha <= 1.0:
            raise ValueError("tail_alpha must lie in (0, 1]")

    def _empirical_tail_loss_path(self, gains):
        """Return path contributions whose mean is negative lower-tail CVaR.

        Ranking is intentionally detached. Gradients flow through the selected
        gains, while a batch-order statistic cannot inject unstable gradients
        through the identity of the selected paths.
        """
        n_paths = int(gains.numel())
        n_tail = max(1, int(torch.ceil(gains.new_tensor(self.tail_alpha * n_paths)).item()))
        tail_indices = torch.topk(
            gains.detach().reshape(-1),
            k=min(n_tail, n_paths),
            largest=False,
        ).indices
        weights = torch.zeros_like(gains).reshape(-1)
        weights[tail_indices] = float(n_paths) / float(tail_indices.numel())
        return (-gains.reshape(-1) * weights).reshape_as(gains)

    def forward(self, payoff, pnl, cost):
        gains = payoff + pnl - cost
        utility = self.utility(gains)
        utility0 = self.utility0(payoff)
        primary_loss_path = -utility - utility0
        if self.tail_mixture_weight > 0.0:
            tail_loss_path = self._empirical_tail_loss_path(gains)
            loss_path = (
                (1.0 - self.tail_mixture_weight) * primary_loss_path
                + self.tail_mixture_weight * tail_loss_path
            )
        else:
            tail_loss_path = torch.zeros_like(primary_loss_path)
            loss_path = primary_loss_path

        return {
            "loss": torch.mean(loss_path),
            "loss_path": loss_path,
            "primary_loss_path": primary_loss_path,
            "tail_loss_path": tail_loss_path,
            "utility": utility,
            "utility0": utility0,
            "gains": gains,
        }
