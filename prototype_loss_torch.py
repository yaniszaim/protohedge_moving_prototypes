import torch


def prototype_diversity_loss(prototypes):

    """
    encourage prototypes to be different
    """

    if prototypes.shape[0] < 2:
        return prototypes.new_zeros(())
    squared_distances = torch.cdist(prototypes, prototypes, p=2.0).pow(2)
    pair_indices = torch.triu_indices(
        prototypes.shape[0], prototypes.shape[0], offset=1, device=prototypes.device
    )
    return torch.exp(-squared_distances[pair_indices[0], pair_indices[1]]).mean()


def prototype_l2_loss(prototypes):

    """
    prevent exploding prototype values
    """

    return torch.mean(
        prototypes**2
    )


def prototype_anchor_loss(prototypes, initial_prototypes):

    """
    keep learned prototypes close to their initialization anchors
    """

    return torch.sum((prototypes - initial_prototypes) ** 2, dim=-1).mean()


def prototype_batch_proximity_loss(prototypes, normalized_features):

    """
    keep prototypes close to states observed in the current batch

    ``normalized_features`` should already be in the same standardized
    feature space as ``prototypes``.
    """

    if normalized_features.ndim == 3:
        normalized_features = normalized_features.reshape(-1, normalized_features.shape[-1])
    elif normalized_features.ndim != 2:
        raise ValueError(
            f"Expected normalized_features with shape [N, D] or [B, T, D], got {normalized_features.shape}"
        )

    if normalized_features.shape[0] == 0:
        raise ValueError("prototype_batch_proximity_loss received an empty feature batch")

    distances = torch.cdist(prototypes, normalized_features, p=2.0) ** 2
    nearest = torch.min(distances, dim=1).values
    return torch.mean(nearest)
