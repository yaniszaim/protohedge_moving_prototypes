import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from deephedging.softclip_torch import soft_clip_to_bounds


def _activation_module(name):
    name = str(name).lower()
    if name == "relu":
        return nn.ReLU()
    if name == "softplus":
        return nn.Softplus()
    if name == "tanh":
        return nn.Tanh()
    if name == "elu":
        return nn.ELU()
    if name == "sigmoid":
        return nn.Sigmoid()
    raise ValueError(f"Unsupported activation '{name}'")


def _inverse_softplus(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    return torch.log(torch.expm1(torch.clamp(x, min=1e-6)))


def _projection_module(input_dim, mode="learned", hidden_width=32):
    mode = str(mode).lower()
    if mode in {"learned", "mlp"}:
        return nn.Sequential(
            nn.Linear(int(input_dim), int(hidden_width)),
            nn.ReLU(),
            nn.Linear(int(hidden_width), int(input_dim)),
        )
    if mode in {"paper", "paper_single", "single_relu"}:
        # The paper describes one shared affine map followed by ReLU.  The
        # released implementation uses the deeper ``learned`` projection above.
        return nn.Sequential(
            nn.Linear(int(input_dim), int(input_dim)),
            nn.ReLU(),
        )
    if mode == "identity":
        return nn.Identity()
    if mode in {"linear", "linear_identity"}:
        layer = nn.Linear(int(input_dim), int(input_dim))
        with torch.no_grad():
            layer.weight.copy_(torch.eye(int(input_dim), dtype=layer.weight.dtype))
            layer.bias.zero_()
        return layer
    raise ValueError(
        f"Unsupported projection_mode '{mode}'. Expected learned, paper_single, "
        "identity, or linear_identity."
    )


class VanillaHedgeAgent(nn.Module):
    """
    Simple feed-forward agent for the vanilla Deep Hedging notebook cells.
    """

    def __init__(
        self,
        input_dim,
        output_dim=1,
        hidden_width=20,
        hidden_depth=3,
        activation="softplus",
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.internally_bounded_actions = False

        layers = []
        prev_dim = self.input_dim
        for _ in range(int(hidden_depth)):
            layers.append(nn.Linear(prev_dim, int(hidden_width)))
            layers.append(_activation_module(activation))
            prev_dim = int(hidden_width)
        layers.append(nn.Linear(prev_dim, self.output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, features, return_weights=False):
        if features.ndim == 3:
            batch, n_steps, d = features.shape
            x = features.reshape(batch * n_steps, d)
        else:
            batch = features.shape[0]
            n_steps = None
            x = features

        actions = self.network(x)

        if n_steps is not None:
            actions = actions.reshape(batch, n_steps, self.output_dim)

        if return_weights:
            return actions, None
        return actions


class _ProtoAgentBase(nn.Module):
    has_extra_regularization = False
    requires_feature_sequence_regularization = False

    def _normalize(self, x):
        return (x - self.feature_mean) / self.feature_std

    @property
    def feature_weights(self):
        if hasattr(self, "distance_feature_weights_unconstrained"):
            return F.softplus(self.distance_feature_weights_unconstrained) + 1e-6
        return self.distance_feature_weights_fixed

    def _prepare_inputs(self, features):
        if features.ndim == 3:
            batch, n_steps, d = features.shape
            x = features.reshape(batch * n_steps, d)
        else:
            batch = features.shape[0]
            n_steps = None
            x = features
        return x, batch, n_steps

    def _reshape_sequence(self, tensor, batch, n_steps):
        if n_steps is None:
            return tensor
        return tensor.reshape(batch, n_steps, *tensor.shape[1:])

    def _bounded_action_tensor(self, actions_unbounded):
        return soft_clip_to_bounds(actions_unbounded, self.action_low, self.action_high)

    def _bounded_prototype_actions(self):
        return self._bounded_action_tensor(self.prototype_actions_unbounded)

    def _distance_logits(self, distances):
        temperature = torch.clamp(self.similarity_temperature, min=1e-4)
        return -distances / temperature

    def _flat_similarity_details(self, features):
        x, batch, n_steps = self._prepare_inputs(features)
        x_norm = self._normalize(x)
        weights = self.feature_weights.reshape(1, -1)
        x_latent = self.pre_mlp(x_norm * weights)
        prototypes = self.prototypes
        proto_latent = self.pre_mlp(prototypes * weights)
        distances = torch.sum((x_latent[:, None, :] - proto_latent[None, :, :]) ** 2, dim=-1)
        similarities = torch.softmax(self._distance_logits(distances), dim=-1)
        return {
            "x_raw": x,
            "x_norm": x_norm,
            "x_latent": x_latent,
            "prototypes": prototypes,
            "proto_latent": proto_latent,
            "distances": distances,
            "similarities": similarities,
            "batch": batch,
            "n_steps": n_steps,
        }

    def compute_similarity(self, features, return_distances=False):
        details = self._flat_similarity_details(features)
        similarities = self._reshape_sequence(
            details["similarities"],
            details["batch"],
            details["n_steps"],
        )
        if not return_distances:
            return similarities
        distances = self._reshape_sequence(
            details["distances"],
            details["batch"],
            details["n_steps"],
        )
        return similarities, distances

    def forward(self, features, return_weights=False):
        details = self._flat_similarity_details(features)
        actions = details["similarities"] @ self._bounded_prototype_actions()
        actions = self._reshape_sequence(actions, details["batch"], details["n_steps"])
        if return_weights:
            weights = self._reshape_sequence(
                details["similarities"],
                details["batch"],
                details["n_steps"],
            )
            return actions, weights
        return actions

    @property
    def prototype_actions(self):
        return self._bounded_prototype_actions().detach()

    @property
    def prototype_drift(self):
        return self.prototypes.detach() - self.initial_prototypes.detach()

    def trainable_prototype_parameters(self):
        params = []
        if bool(getattr(self, "learn_prototypes", False)) and isinstance(getattr(self, "prototypes", None), nn.Parameter):
            params.append(self.prototypes)
        return params

    @property
    def has_trainable_prototypes(self):
        return len(self.trainable_prototype_parameters()) > 0

    def set_prototype_trainable(self, trainable):
        for param in self.trainable_prototype_parameters():
            param.requires_grad_(bool(trainable))

    def projection_parameters(self):
        return list(self.pre_mlp.parameters())

    def projection_identity_loss(self):
        """Penalize a linear projection's departure from the identity map."""
        if isinstance(self.pre_mlp, nn.Identity):
            return self.initial_prototypes.new_zeros(())
        if not isinstance(self.pre_mlp, nn.Linear):
            raise ValueError(
                "projection_identity_weight requires projection_mode='identity' "
                "or 'linear_identity'"
            )
        if self.pre_mlp.weight.shape[0] != self.pre_mlp.weight.shape[1]:
            raise ValueError("Identity regularization requires a square projection")
        identity = torch.eye(
            self.pre_mlp.weight.shape[0],
            device=self.pre_mlp.weight.device,
            dtype=self.pre_mlp.weight.dtype,
        )
        penalty = torch.mean((self.pre_mlp.weight - identity) ** 2)
        if self.pre_mlp.bias is not None:
            penalty = penalty + torch.mean(self.pre_mlp.bias**2)
        return penalty

    def set_projection_trainable(self, trainable):
        for param in self.projection_parameters():
            param.requires_grad_(bool(trainable))

    def extra_regularization(self, feature_sequence=None, loss_path=None):
        return {}

    def print_sample_prototypes(self, indices=None):
        if indices is None:
            indices = [0, min(50, self.num_prototypes - 1), min(218, self.num_prototypes - 1)]

        prototypes = self.prototypes.detach().cpu().numpy()
        actions = self.prototype_actions.detach().cpu().numpy()

        for i in indices:
            idx = int(i)
            if idx < 0 or idx >= self.num_prototypes:
                print(f"Prototype {idx}: out of range for {self.num_prototypes} stored prototypes")
                continue
            print(f"Prototype {idx}: Features = {prototypes[idx]}, Action = {actions[idx]}")


class ProtoHedgeAgent(_ProtoAgentBase):
    """
    PyTorch port of the TensorFlow ProtoAgent + ClusteredProtoLayer setup.
    The prototypes live in feature space and each prototype carries a trainable
    action vector. Inputs and prototypes are projected into a shared latent space
    before similarity weighting.
    """

    variant_name = "standard"

    def __init__(
        self,
        input_dim,
        num_prototypes,
        output_dim=1,
        prototype_init=None,
        feature_mean=None,
        feature_std=None,
        action_low=None,
        action_high=None,
        distance_feature_weights_init=None,
        learn_distance_feature_weights=False,
        learn_prototypes=False,
        projection_mode="learned",
        projection_hidden_width=32,
        projection_trainable=True,
        similarity_temperature=1.0,
        prototype_projection_bank=None,
        prototype_projection_chunk_size=8192,
        prototype_trust_radius=None,
        prototype_trust_radii=None,
        prototype_movement_mask=None,
        prototype_gradient_scales=None,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.learn_prototypes = bool(learn_prototypes)
        self.projection_mode = str(projection_mode).lower()
        self.prototype_projection_chunk_size = max(
            1, int(prototype_projection_chunk_size)
        )
        if prototype_trust_radius is not None and prototype_trust_radii is not None:
            raise ValueError(
                "Specify prototype_trust_radius or prototype_trust_radii, not both"
            )
        self.prototype_trust_radius = (
            None if prototype_trust_radius is None else float(prototype_trust_radius)
        )
        if (
            self.prototype_trust_radius is not None
            and self.prototype_trust_radius <= 0.0
        ):
            raise ValueError("prototype_trust_radius must be positive or None")
        if float(similarity_temperature) <= 0.0:
            raise ValueError("similarity_temperature must be positive")

        if prototype_init is None:
            prototype_tensor = torch.randn(num_prototypes, self.input_dim, dtype=torch.float32)
        else:
            if isinstance(prototype_init, np.ndarray):
                prototype_init = torch.tensor(prototype_init, dtype=torch.float32)
            elif not isinstance(prototype_init, torch.Tensor):
                prototype_init = torch.tensor(prototype_init, dtype=torch.float32)

            if prototype_init.ndim != 2:
                raise ValueError("prototype_init must have shape [num_prototypes, input_dim]")
            if prototype_init.shape[1] != self.input_dim:
                raise ValueError(
                    f"prototype_init feature dim {prototype_init.shape[1]} "
                    f"does not match input_dim {self.input_dim}"
                )
            prototype_tensor = prototype_init.detach().clone().float()
            num_prototypes = int(prototype_tensor.shape[0])

        self.num_prototypes = int(num_prototypes)

        if prototype_trust_radii is None:
            trust_radii = None
        else:
            trust_radii = torch.as_tensor(
                prototype_trust_radii, dtype=torch.float32
            ).reshape(-1)
            if trust_radii.numel() != self.num_prototypes:
                raise ValueError(
                    "prototype_trust_radii must contain one radius per prototype"
                )
            if bool((trust_radii <= 0.0).any()):
                raise ValueError("prototype_trust_radii must all be positive")
        if trust_radii is not None:
            self.register_buffer(
                "prototype_trust_radii", trust_radii, persistent=False
            )

        movement_mask = (
            torch.ones(self.num_prototypes, dtype=torch.float32)
            if prototype_movement_mask is None
            else torch.as_tensor(
                prototype_movement_mask, dtype=torch.float32
            ).reshape(-1)
        )
        if movement_mask.numel() != self.num_prototypes:
            raise ValueError(
                "prototype_movement_mask must contain one value per prototype"
            )
        if bool(((movement_mask != 0.0) & (movement_mask != 1.0)).any()):
            raise ValueError("prototype_movement_mask must contain only zero or one")
        gradient_scales = (
            torch.ones(self.num_prototypes, dtype=torch.float32)
            if prototype_gradient_scales is None
            else torch.as_tensor(
                prototype_gradient_scales, dtype=torch.float32
            ).reshape(-1)
        )
        if gradient_scales.numel() != self.num_prototypes:
            raise ValueError(
                "prototype_gradient_scales must contain one value per prototype"
            )
        if bool((gradient_scales < 0.0).any()) or not bool(
            torch.isfinite(gradient_scales).all()
        ):
            raise ValueError("prototype_gradient_scales must be finite and nonnegative")
        self.register_buffer(
            "prototype_movement_mask", movement_mask, persistent=False
        )
        self.register_buffer(
            "prototype_gradient_scales", gradient_scales, persistent=False
        )

        if feature_mean is None:
            feature_mean = torch.zeros(self.input_dim, dtype=torch.float32)
        if feature_std is None:
            feature_std = torch.ones(self.input_dim, dtype=torch.float32)

        if action_low is None:
            action_low = torch.full((self.output_dim,), -5.0, dtype=torch.float32)
        if action_high is None:
            action_high = torch.full((self.output_dim,), 5.0, dtype=torch.float32)

        self.register_buffer("feature_mean", torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.clamp(torch.as_tensor(feature_std, dtype=torch.float32), min=1e-8))
        self.register_buffer("action_low", torch.as_tensor(action_low, dtype=torch.float32).reshape(self.output_dim))
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32).reshape(self.output_dim))
        self.register_buffer(
            "similarity_temperature",
            torch.tensor(float(similarity_temperature), dtype=torch.float32),
            persistent=False,
        )

        prototype_tensor = prototype_tensor.detach().clone().float()
        self.register_buffer("initial_prototypes", prototype_tensor.clone())
        if self.learn_prototypes:
            self.prototypes = nn.Parameter(prototype_tensor.clone())
            self.prototypes.register_hook(
                lambda gradient: gradient
                * (
                    self.prototype_movement_mask
                    * self.prototype_gradient_scales
                ).reshape(-1, 1)
            )
        else:
            self.register_buffer("prototypes", prototype_tensor.clone())

        if prototype_projection_bank is not None:
            projection_bank = torch.as_tensor(
                prototype_projection_bank, dtype=torch.float32
            )
            if projection_bank.ndim != 2 or projection_bank.shape[1] != self.input_dim:
                raise ValueError(
                    "prototype_projection_bank must have shape [n_states, input_dim]"
                )
            if projection_bank.shape[0] < 1:
                raise ValueError("prototype_projection_bank cannot be empty")
            self.register_buffer(
                "prototype_projection_bank",
                projection_bank.detach().clone(),
                persistent=False,
            )
            self.register_buffer(
                "prototype_projection_indices",
                torch.full((self.num_prototypes,), -1, dtype=torch.long),
            )
            self.register_buffer(
                "prototype_projection_distances",
                torch.full((self.num_prototypes,), float("inf"), dtype=torch.float32),
            )
            self.register_buffer(
                "prototype_was_projected", torch.tensor(False, dtype=torch.bool)
            )

        self.pre_mlp = _projection_module(
            self.input_dim,
            mode=self.projection_mode,
            hidden_width=projection_hidden_width,
        )
        self.set_projection_trainable(projection_trainable)
        proto_action_init = torch.empty(self.num_prototypes, self.output_dim, dtype=torch.float32)
        nn.init.normal_(proto_action_init, mean=0.0, std=0.05)
        self.prototype_actions_unbounded = nn.Parameter(proto_action_init)
        self.internally_bounded_actions = True

        if distance_feature_weights_init is None:
            distance_feature_weights_init = torch.ones(self.input_dim, dtype=torch.float32)
        distance_feature_weights_init = torch.as_tensor(distance_feature_weights_init, dtype=torch.float32).reshape(self.input_dim)
        if bool(learn_distance_feature_weights):
            self.distance_feature_weights_unconstrained = nn.Parameter(
                _inverse_softplus(distance_feature_weights_init)
            )
        else:
            self.register_buffer("distance_feature_weights_fixed", distance_feature_weights_init)

    @torch.no_grad()
    def project_prototype_parameters(self):
        """Keep each learned prototype inside its initialization-centered ball."""
        if (
            (
                self.prototype_trust_radius is None
                and not hasattr(self, "prototype_trust_radii")
            )
            or not self.learn_prototypes
            or not isinstance(self.prototypes, nn.Parameter)
        ):
            return
        displacement = self.prototypes - self.initial_prototypes
        norms = torch.linalg.vector_norm(displacement, dim=1, keepdim=True)
        radii = (
            self.prototype_trust_radii.reshape(-1, 1)
            if hasattr(self, "prototype_trust_radii")
            else displacement.new_full(
                (self.num_prototypes, 1), self.prototype_trust_radius
            )
        )
        scale = torch.clamp(
            radii / torch.clamp(norms, min=1e-12),
            max=1.0,
        )
        masked_displacement = (
            displacement * scale * self.prototype_movement_mask.reshape(-1, 1)
        )
        self.prototypes.copy_(self.initial_prototypes + masked_displacement)

    @torch.no_grad()
    def remove_outward_prototype_momentum(self, optimizer):
        """Remove Adam momentum that repeatedly pushes against a trust boundary."""
        if not isinstance(self.prototypes, nn.Parameter):
            return 0
        state = optimizer.state.get(self.prototypes, {})
        momentum = state.get("exp_avg")
        if momentum is None:
            return 0
        if self.prototype_trust_radius is None and not hasattr(
            self, "prototype_trust_radii"
        ):
            return 0
        displacement = self.prototypes - self.initial_prototypes
        norms = torch.linalg.vector_norm(displacement, dim=1, keepdim=True)
        radii = (
            self.prototype_trust_radii.reshape(-1, 1)
            if hasattr(self, "prototype_trust_radii")
            else displacement.new_full(
                (self.num_prototypes, 1), self.prototype_trust_radius
            )
        )
        on_boundary = norms >= radii * (1.0 - 1e-6)
        radial_dot = torch.sum(momentum * displacement, dim=1, keepdim=True)
        outward_update = on_boundary & (radial_dot < 0.0)
        coefficient = radial_dot / torch.clamp(norms.square(), min=1e-12)
        correction = torch.where(outward_update, coefficient, torch.zeros_like(coefficient))
        momentum.sub_(correction * displacement)
        return int(outward_update.sum().item())

    @torch.no_grad()
    def snap_prototypes_to_bank(self):
        """Project every moving prototype onto its nearest training state.

        The bank is supplied by the training-only prototype payload.  Chunking
        avoids materializing a ``K x n_states`` distance matrix for K=500.
        """
        if not self.learn_prototypes or not isinstance(self.prototypes, nn.Parameter):
            raise RuntimeError("Only trainable standard prototypes can be projected")
        if not hasattr(self, "prototype_projection_bank"):
            raise RuntimeError(
                "Projected ProtoHedge requires a training-state projection bank"
            )

        positions = self.prototypes.detach()
        bank = self.prototype_projection_bank
        best_distances = torch.full(
            (self.num_prototypes,),
            float("inf"),
            device=positions.device,
            dtype=positions.dtype,
        )
        best_indices = torch.full(
            (self.num_prototypes,), -1, device=positions.device, dtype=torch.long
        )
        for start in range(0, int(bank.shape[0]), self.prototype_projection_chunk_size):
            stop = min(start + self.prototype_projection_chunk_size, int(bank.shape[0]))
            distances = torch.cdist(positions, bank[start:stop])
            chunk_distances, chunk_indices = distances.min(dim=1)
            improved = chunk_distances < best_distances
            best_distances = torch.where(improved, chunk_distances, best_distances)
            best_indices = torch.where(
                improved, chunk_indices + int(start), best_indices
            )

        if bool((best_indices < 0).any()) or not bool(torch.isfinite(best_distances).all()):
            raise RuntimeError("Could not project every prototype to the training bank")
        self.prototypes.copy_(bank[best_indices])
        self.prototype_projection_indices.copy_(best_indices)
        self.prototype_projection_distances.copy_(best_distances)
        self.prototype_was_projected.fill_(True)
        return {
            "mean_snap_distance": float(best_distances.mean().cpu().item()),
            "max_snap_distance": float(best_distances.max().cpu().item()),
            "unique_training_states": int(torch.unique(best_indices).numel()),
        }


class OnManifoldProtoHedgeAgent(_ProtoAgentBase):
    variant_name = "manifold"

    def __init__(
        self,
        input_dim,
        num_prototypes,
        anchor_bank,
        output_dim=1,
        prototype_init=None,
        feature_mean=None,
        feature_std=None,
        action_low=None,
        action_high=None,
        distance_feature_weights_init=None,
        learn_distance_feature_weights=False,
        learn_prototypes=True,
        anchor_neighbor_count=64,
        anchor_temperature=1.0,
        anchor_entropy_weight=0.0,
        anchor_initial_logit_gap=8.0,
        anchor_neighbor_chunk_size=8192,
        projection_mode="learned",
        projection_hidden_width=32,
        projection_trainable=True,
        similarity_temperature=1.0,
    ):
        super().__init__()

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.learn_prototypes = bool(learn_prototypes)
        self.projection_mode = str(projection_mode).lower()
        if float(similarity_temperature) <= 0.0:
            raise ValueError("similarity_temperature must be positive")
        self.anchor_temperature = max(1e-4, float(anchor_temperature))
        self.anchor_neighbor_chunk_size = max(1, int(anchor_neighbor_chunk_size))
        self.anchor_entropy_weight = float(anchor_entropy_weight)
        self.has_extra_regularization = self.anchor_entropy_weight > 0.0

        if prototype_init is None:
            raise ValueError("OnManifoldProtoHedgeAgent requires prototype_init from real data.")
        if isinstance(prototype_init, np.ndarray):
            prototype_init = torch.tensor(prototype_init, dtype=torch.float32)
        elif not isinstance(prototype_init, torch.Tensor):
            prototype_init = torch.tensor(prototype_init, dtype=torch.float32)
        prototype_tensor = prototype_init.detach().clone().float()
        if prototype_tensor.ndim != 2 or prototype_tensor.shape[1] != int(input_dim):
            raise ValueError("prototype_init must have shape [num_prototypes, input_dim]")
        num_prototypes = int(prototype_tensor.shape[0])
        self.num_prototypes = int(num_prototypes)

        anchor_bank = torch.as_tensor(anchor_bank, dtype=torch.float32)
        if anchor_bank.ndim != 2 or anchor_bank.shape[1] != self.input_dim:
            raise ValueError("anchor_bank must have shape [n_points, input_dim]")
        if anchor_bank.shape[0] < self.num_prototypes:
            raise ValueError("anchor_bank must have at least as many rows as num_prototypes")

        if feature_mean is None:
            feature_mean = torch.zeros(self.input_dim, dtype=torch.float32)
        if feature_std is None:
            feature_std = torch.ones(self.input_dim, dtype=torch.float32)
        if action_low is None:
            action_low = torch.full((self.output_dim,), -5.0, dtype=torch.float32)
        if action_high is None:
            action_high = torch.full((self.output_dim,), 5.0, dtype=torch.float32)

        self.register_buffer("feature_mean", torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.clamp(torch.as_tensor(feature_std, dtype=torch.float32), min=1e-8))
        self.register_buffer("action_low", torch.as_tensor(action_low, dtype=torch.float32).reshape(self.output_dim))
        self.register_buffer("action_high", torch.as_tensor(action_high, dtype=torch.float32).reshape(self.output_dim))
        self.register_buffer(
            "similarity_temperature",
            torch.tensor(float(similarity_temperature), dtype=torch.float32),
            persistent=False,
        )
        self.register_buffer("initial_prototypes", prototype_tensor.clone())
        self.register_buffer("anchor_bank", anchor_bank.clone())

        n_neighbors = min(int(anchor_neighbor_count), int(anchor_bank.shape[0]))
        if n_neighbors <= 0:
            raise ValueError("anchor_neighbor_count must be positive")

        with torch.no_grad():
            best_distances = torch.full(
                (self.num_prototypes, n_neighbors),
                float("inf"),
                dtype=prototype_tensor.dtype,
            )
            neighbor_indices = torch.full(
                (self.num_prototypes, n_neighbors), -1, dtype=torch.long
            )
            for start in range(
                0, int(anchor_bank.shape[0]), self.anchor_neighbor_chunk_size
            ):
                stop = min(
                    start + self.anchor_neighbor_chunk_size,
                    int(anchor_bank.shape[0]),
                )
                distances = torch.cdist(prototype_tensor, anchor_bank[start:stop])
                chunk_k = min(n_neighbors, stop - start)
                chunk_distances, chunk_indices = torch.topk(
                    distances, k=chunk_k, largest=False, dim=1
                )
                chunk_indices = chunk_indices + int(start)
                combined_distances = torch.cat(
                    [best_distances, chunk_distances], dim=1
                )
                combined_indices = torch.cat(
                    [neighbor_indices, chunk_indices], dim=1
                )
                best_distances, keep = torch.topk(
                    combined_distances, k=n_neighbors, largest=False, dim=1
                )
                neighbor_indices = torch.gather(combined_indices, 1, keep)
        if bool((neighbor_indices < 0).any()):
            raise RuntimeError("Could not construct every local prototype neighborhood")
        self.register_buffer("prototype_anchor_indices", neighbor_indices)

        logit_gap = max(0.0, float(anchor_initial_logit_gap))
        init_logits = torch.full(
            (self.num_prototypes, n_neighbors),
            -0.5 * logit_gap,
            dtype=torch.float32,
        )
        init_logits[:, 0] = 0.5 * logit_gap
        if self.learn_prototypes:
            self.prototype_anchor_logits = nn.Parameter(init_logits)
            # A zero gate exactly nests the fixed-medoid model. PyTorch's clamp
            # has unit derivative at zero, so a useful movement direction can
            # open the gate on the first optimization step.
            self.prototype_movement_gate = nn.Parameter(
                torch.zeros(self.num_prototypes, dtype=torch.float32)
            )
        else:
            self.register_buffer("prototype_anchor_logits", init_logits)
            self.register_buffer(
                "prototype_movement_gate",
                torch.zeros(self.num_prototypes, dtype=torch.float32),
            )

        self.pre_mlp = _projection_module(
            self.input_dim,
            mode=self.projection_mode,
            hidden_width=projection_hidden_width,
        )
        self.set_projection_trainable(projection_trainable)
        proto_action_init = torch.empty(self.num_prototypes, self.output_dim, dtype=torch.float32)
        nn.init.normal_(proto_action_init, mean=0.0, std=0.05)
        self.prototype_actions_unbounded = nn.Parameter(proto_action_init)
        self.internally_bounded_actions = True

        if distance_feature_weights_init is None:
            distance_feature_weights_init = torch.ones(self.input_dim, dtype=torch.float32)
        distance_feature_weights_init = torch.as_tensor(distance_feature_weights_init, dtype=torch.float32).reshape(self.input_dim)
        if bool(learn_distance_feature_weights):
            self.distance_feature_weights_unconstrained = nn.Parameter(
                _inverse_softplus(distance_feature_weights_init)
            )
        else:
            self.register_buffer("distance_feature_weights_fixed", distance_feature_weights_init)

    @property
    def prototypes(self):
        if not self.learn_prototypes:
            return self.initial_prototypes
        local_bank = self.anchor_bank[self.prototype_anchor_indices]
        weights = torch.softmax(self.prototype_anchor_logits / self.anchor_temperature, dim=-1)
        mixture = torch.sum(weights.unsqueeze(-1) * local_bank, dim=1)
        gate = torch.clamp(self.prototype_movement_gate, min=0.0, max=1.0).unsqueeze(-1)
        # Both terms are training states, so this remains in the local hull.
        return (1.0 - gate) * self.initial_prototypes + gate * mixture

    def trainable_prototype_parameters(self):
        if bool(self.learn_prototypes) and isinstance(self.prototype_anchor_logits, nn.Parameter):
            return [self.prototype_anchor_logits, self.prototype_movement_gate]
        return []

    @torch.no_grad()
    def project_prototype_parameters(self):
        if isinstance(self.prototype_movement_gate, nn.Parameter):
            self.prototype_movement_gate.clamp_(0.0, 1.0)

    def extra_regularization(self, feature_sequence=None, loss_path=None):
        if self.anchor_entropy_weight <= 0.0:
            return {}
        weights = torch.softmax(self.prototype_anchor_logits / self.anchor_temperature, dim=-1)
        entropy = -torch.sum(weights * torch.log(torch.clamp(weights, min=1e-8)), dim=-1).mean()
        return {"manifold_entropy_penalty": self.anchor_entropy_weight * entropy}


class LocalAffineProtoHedgeAgent(ProtoHedgeAgent):
    variant_name = "affine"

    def __init__(
        self,
        *args,
        affine_action_scale=0.1,
        affine_l2_weight=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.affine_action_scale = float(affine_action_scale)
        self.affine_l2_weight = float(affine_l2_weight)
        self.has_extra_regularization = self.affine_l2_weight > 0.0
        slope_init = torch.zeros(self.num_prototypes, self.input_dim, self.output_dim, dtype=torch.float32)
        self.prototype_action_slopes = nn.Parameter(slope_init)

    def forward(self, features, return_weights=False):
        details = self._flat_similarity_details(features)
        delta_latent = details["x_latent"][:, None, :] - details["proto_latent"][None, :, :]
        local_offset = torch.einsum("nkd,kdo->nko", delta_latent, self.prototype_action_slopes)
        local_unbounded = self.prototype_actions_unbounded.unsqueeze(0) + self.affine_action_scale * local_offset
        local_actions = self._bounded_action_tensor(local_unbounded)
        actions = torch.sum(details["similarities"].unsqueeze(-1) * local_actions, dim=1)
        actions = self._reshape_sequence(actions, details["batch"], details["n_steps"])
        if return_weights:
            weights = self._reshape_sequence(
                details["similarities"],
                details["batch"],
                details["n_steps"],
            )
            return actions, weights
        return actions

    def extra_regularization(self, feature_sequence=None, loss_path=None):
        if self.affine_l2_weight <= 0.0:
            return {}
        return {"affine_l2_penalty": self.affine_l2_weight * torch.mean(self.prototype_action_slopes.pow(2))}


class TailAwareProtoHedgeAgent(ProtoHedgeAgent):
    variant_name = "tail"
    has_extra_regularization = True
    requires_feature_sequence_regularization = True

    def __init__(
        self,
        *args,
        tail_loss_weight=0.0,
        tail_fraction=0.2,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.tail_loss_weight = float(tail_loss_weight)
        self.tail_fraction = float(tail_fraction)
        if self.tail_fraction <= 0.0 or self.tail_fraction > 1.0:
            raise ValueError("tail_fraction must lie in (0, 1].")
        self.has_extra_regularization = self.tail_loss_weight > 0.0

    def extra_regularization(self, feature_sequence=None, loss_path=None):
        if self.tail_loss_weight <= 0.0 or feature_sequence is None or loss_path is None:
            return {}

        n_paths, n_steps, _ = feature_sequence.shape
        k_tail = max(1, int(np.ceil(n_paths * self.tail_fraction)))
        detached_loss = loss_path.detach().reshape(-1)
        topk_idx = torch.topk(detached_loss, k=min(k_tail, detached_loss.numel()), largest=True).indices
        path_weights = torch.zeros_like(detached_loss)
        path_weights[topk_idx] = 1.0 / float(topk_idx.numel())
        state_weights = path_weights.repeat_interleave(n_steps)

        details = self._flat_similarity_details(feature_sequence)
        distortion = torch.sum(details["similarities"] * details["distances"], dim=-1)
        penalty = self.tail_loss_weight * torch.sum(state_weights * distortion)
        return {"tail_distortion_penalty": penalty}


class RegimeConditionalProtoHedgeAgent(ProtoHedgeAgent):
    variant_name = "regime"

    def __init__(
        self,
        *args,
        num_regimes=3,
        regime_gate_hidden=16,
        regime_gate_temperature=1.0,
        regime_entropy_weight=0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.num_regimes = int(num_regimes)
        if self.num_regimes <= 1:
            raise ValueError("num_regimes must be at least 2 for regime-conditional prototypes.")
        if self.num_prototypes % self.num_regimes != 0:
            raise ValueError(
                f"num_prototypes={self.num_prototypes} must be divisible by num_regimes={self.num_regimes}"
            )
        self.prototypes_per_regime = self.num_prototypes // self.num_regimes
        self.regime_gate_temperature = max(1e-4, float(regime_gate_temperature))
        self.regime_entropy_weight = float(regime_entropy_weight)
        self.has_extra_regularization = self.regime_entropy_weight > 0.0
        self.requires_feature_sequence_regularization = self.regime_entropy_weight > 0.0
        self.regime_gate = nn.Sequential(
            nn.Linear(self.input_dim, int(regime_gate_hidden)),
            nn.ReLU(),
            nn.Linear(int(regime_gate_hidden), self.num_regimes),
        )

    def _gate_weights(self, x_norm):
        logits = self.regime_gate(x_norm) / self.regime_gate_temperature
        return torch.softmax(logits, dim=-1)

    def compute_similarity(self, features, return_distances=False):
        details = self._flat_similarity_details(features)
        flat_distances = details["distances"]
        n_rows = flat_distances.shape[0]
        distances = flat_distances.reshape(n_rows, self.num_regimes, self.prototypes_per_regime)
        within = torch.softmax(self._distance_logits(distances), dim=-1)
        gates = self._gate_weights(details["x_norm"])
        responsibilities = (gates.unsqueeze(-1) * within).reshape(n_rows, self.num_prototypes)

        responsibilities = self._reshape_sequence(responsibilities, details["batch"], details["n_steps"])
        if not return_distances:
            return responsibilities

        flat_distances = self._reshape_sequence(flat_distances, details["batch"], details["n_steps"])
        return responsibilities, flat_distances

    def forward(self, features, return_weights=False):
        details = self._flat_similarity_details(features)
        n_rows = details["distances"].shape[0]
        distances = details["distances"].reshape(n_rows, self.num_regimes, self.prototypes_per_regime)
        within = torch.softmax(self._distance_logits(distances), dim=-1)
        gates = self._gate_weights(details["x_norm"])

        regime_actions = torch.einsum(
            "nrk,rko->nro",
            within,
            self._bounded_prototype_actions().reshape(
                self.num_regimes,
                self.prototypes_per_regime,
                self.output_dim,
            ),
        )
        actions = torch.einsum("nr,nro->no", gates, regime_actions)
        actions = self._reshape_sequence(actions, details["batch"], details["n_steps"])

        if return_weights:
            responsibilities = (gates.unsqueeze(-1) * within).reshape(n_rows, self.num_prototypes)
            responsibilities = self._reshape_sequence(
                responsibilities,
                details["batch"],
                details["n_steps"],
            )
            return actions, responsibilities
        return actions

    def extra_regularization(self, feature_sequence=None, loss_path=None):
        if self.regime_entropy_weight <= 0.0 or feature_sequence is None:
            return {}
        x_flat, _, _ = self._prepare_inputs(feature_sequence)
        entropy = self._gate_weights(self._normalize(x_flat))
        entropy = -torch.sum(entropy * torch.log(torch.clamp(entropy, min=1e-8)), dim=-1).mean()
        return {"regime_entropy_penalty": self.regime_entropy_weight * entropy}
