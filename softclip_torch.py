"""Differentiable action bounds matching Deep Hedging's normalized soft clip."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def soft_clip_to_bounds(
    actions,
    lower,
    upper,
    *,
    hinge_softness=1.0,
    outer_clip_cutoff=10.0,
    hard_clip=False,
):
    """Apply the exact TFP ``SoftClip(0, 1)`` map used by ProtoHedge."""
    lower = torch.as_tensor(lower, dtype=actions.dtype, device=actions.device)
    upper = torch.as_tensor(upper, dtype=actions.dtype, device=actions.device)
    if torch.any(upper < lower):
        raise ValueError("Upper action bounds must not be below lower bounds")
    if torch.any(upper < 0.0) or torch.any(lower > 0.0):
        raise ValueError("Action bounds must contain zero")
    if hard_clip:
        return torch.maximum(torch.minimum(actions, upper), lower)
    actions = torch.maximum(
        torch.minimum(actions, upper * float(outer_clip_cutoff)),
        lower * float(outer_clip_cutoff),
    )
    width = upper - lower
    safe_width = torch.where(width > 0.0, width, torch.ones_like(width))
    relative = (actions - lower) / safe_width
    softness = torch.as_tensor(
        hinge_softness, dtype=actions.dtype, device=actions.device
    )
    if torch.any(softness <= 0.0):
        raise ValueError("hinge_softness must be positive")

    # TFP first applies a soft lower bound, then a soft upper bound, and
    # rescales the result so both endpoints remain valid after composition.
    softplus = lambda value: softness * F.softplus(value / softness)
    soft_lower = softplus(relative)
    relative = 1.0 - softplus(1.0 - soft_lower) / softplus(
        torch.ones_like(relative)
    )
    bounded = relative * width + lower
    return torch.where(width > 0.0, bounded, torch.zeros_like(bounded))


class SoftClip(nn.Module):
    def __init__(self, lower=-1.0, upper=1.0, hinge_softness=1.0):
        super().__init__()
        self.lower = lower
        self.upper = upper
        self.hinge_softness = float(hinge_softness)

    def forward(self, x):
        return soft_clip_to_bounds(
            x,
            self.lower,
            self.upper,
            hinge_softness=self.hinge_softness,
        )
