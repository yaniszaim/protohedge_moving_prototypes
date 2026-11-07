import numpy as np
import psutil
import torch
import torch.optim as optim
from collections import OrderedDict


def _weighted_mean(weights, x):
    return float(np.sum(weights * x))


def _weighted_err(weights, x):
    mean = _weighted_mean(weights, x)
    var = float(np.sum(weights * ((x - mean) ** 2)))
    return float(np.sqrt(var) / np.sqrt(len(weights)))


def _result_diagnostics(result, market):
    actions = result["actions"].detach().cpu().numpy()
    deltas = result["deltas"].detach().cpu().numpy()
    diag = {
        "action_abs_mean": float(np.mean(np.abs(actions))),
        "delta_abs_mean": float(np.mean(np.abs(deltas))),
        "pct_at_any_position_bound": 0.0,
        "pct_paths_touch_any_position_bound": 0.0,
    }
    if "ubnd_delta" in market and "lbnd_delta" in market:
        ubnd_delta = market["ubnd_delta"].detach().cpu().numpy()
        lbnd_delta = market["lbnd_delta"].detach().cpu().numpy()
        near_upper = np.isclose(deltas, ubnd_delta, atol=1e-4, rtol=0.0)
        near_lower = np.isclose(deltas, lbnd_delta, atol=1e-4, rtol=0.0)
        near_bound = near_upper | near_lower
        diag["pct_at_any_position_bound"] = float(np.mean(near_bound))
        diag["pct_paths_touch_any_position_bound"] = float(np.mean(np.any(near_bound, axis=(1, 2))))
    return diag


class TrainerTorch:
    def __init__(
        self,
        gym,
        lr=1e-3,
        device="cpu",
        clipvalue=None,
        global_clipnorm=None,
        lr_decay_factor=None,
        lr_decay_patience=None,
        lr_min=None,
        scheduler_monitor="val",
        prototype_lr_scale=1.0,
        separate_prototype_optimizer=False,
        prototype_clipvalue=None,
        prototype_clipnorm=None,
        prototype_gradient_accumulation_steps=1,
        prototype_gradient_consensus_threshold=None,
        prototype_remove_outward_momentum=False,
        prototype_unfreeze_epoch=0,
        prototype_projection_epoch=None,
        projection_freeze_epoch=None,
        alternating_prototype_epochs=0,
        alternating_base_epochs=0,
        alternating_start_epoch=None,
        alternating_static_control=False,
        permutation_seed=None,
        selection_min_epoch=0,
        early_stopping_patience=None,
        early_stopping_min_delta=0.0,
        early_stopping_min_epoch=0,
    ):
        self.gym = gym
        self.device = device
        self.best_state_dict = None
        self.clipvalue = None if clipvalue is None else float(clipvalue)
        self.global_clipnorm = None if global_clipnorm is None else float(global_clipnorm)
        self.scheduler_monitor = str(scheduler_monitor)
        self.prototype_lr_scale = float(prototype_lr_scale)
        if self.prototype_lr_scale <= 0.0:
            raise ValueError("prototype_lr_scale must be positive")
        self.separate_prototype_optimizer = bool(separate_prototype_optimizer)
        self.prototype_clipvalue = (
            None if prototype_clipvalue is None else float(prototype_clipvalue)
        )
        self.prototype_clipnorm = (
            None if prototype_clipnorm is None else float(prototype_clipnorm)
        )
        self.prototype_gradient_accumulation_steps = max(
            1, int(prototype_gradient_accumulation_steps)
        )
        self.prototype_gradient_consensus_threshold = (
            None
            if prototype_gradient_consensus_threshold is None
            else float(prototype_gradient_consensus_threshold)
        )
        if (
            self.prototype_gradient_consensus_threshold is not None
            and not -1.0
            <= self.prototype_gradient_consensus_threshold
            <= 1.0
        ):
            raise ValueError(
                "prototype_gradient_consensus_threshold must lie in [-1, 1]"
            )
        if (
            self.prototype_gradient_consensus_threshold is not None
            and self.prototype_gradient_accumulation_steps < 2
        ):
            raise ValueError(
                "prototype gradient consensus requires at least two accumulated batches"
            )
        self.prototype_remove_outward_momentum = bool(
            prototype_remove_outward_momentum
        )
        self.prototype_unfreeze_epoch = max(0, int(prototype_unfreeze_epoch))
        self.prototype_projection_epoch = (
            None
            if prototype_projection_epoch is None
            or int(prototype_projection_epoch) < 0
            else int(prototype_projection_epoch)
        )
        if (
            self.prototype_projection_epoch is not None
            and self.prototype_projection_epoch <= self.prototype_unfreeze_epoch
        ):
            raise ValueError(
                "prototype_projection_epoch must be after prototype_unfreeze_epoch"
            )
        self.prototypes_projected = False
        self.projection_freeze_epoch = (
            None if projection_freeze_epoch is None or int(projection_freeze_epoch) < 0
            else int(projection_freeze_epoch)
        )
        self.alternating_prototype_epochs = max(0, int(alternating_prototype_epochs))
        self.alternating_base_epochs = max(0, int(alternating_base_epochs))
        if bool(self.alternating_prototype_epochs) != bool(self.alternating_base_epochs):
            raise ValueError(
                "alternating_prototype_epochs and alternating_base_epochs must both be zero or positive"
            )
        self.alternating_start_epoch = (
            self.prototype_unfreeze_epoch
            if alternating_start_epoch is None
            else max(0, int(alternating_start_epoch))
        )
        self.alternating_static_control = bool(alternating_static_control)
        if self.alternating_static_control and not self.alternating_prototype_epochs:
            raise ValueError(
                "alternating_static_control requires a positive alternating schedule"
            )
        self.permutation_seed = (
            None if permutation_seed is None else int(permutation_seed)
        )
        self.selection_min_epoch = max(0, int(selection_min_epoch))
        self.early_stopping_patience = (
            None
            if early_stopping_patience is None
            else int(early_stopping_patience)
        )
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError("early_stopping_patience must be positive or None")
        self.early_stopping_min_delta = float(early_stopping_min_delta)
        if self.early_stopping_min_delta < 0.0:
            raise ValueError("early_stopping_min_delta cannot be negative")
        self.early_stopping_min_epoch = max(0, int(early_stopping_min_epoch))
        self.prototype_params = []
        self.prototype_group_idx = None

        prototype_ids = set()
        if hasattr(self.gym.agent, "trainable_prototype_parameters"):
            self.prototype_params = list(self.gym.agent.trainable_prototype_parameters())
        elif hasattr(self.gym.agent, "has_trainable_prototypes") and self.gym.agent.has_trainable_prototypes:
            self.prototype_params = [self.gym.agent.prototypes]

        if self.prototype_params:
            prototype_ids.update(id(param) for param in self.prototype_params)
            if self.prototype_unfreeze_epoch > 0:
                self.gym.agent.set_prototype_trainable(False)

        self.base_params = [p for p in self.gym.parameters() if id(p) not in prototype_ids]
        self.base_initial_trainability = {id(p): bool(p.requires_grad) for p in self.base_params}
        self.projection_params = (
            list(self.gym.agent.projection_parameters())
            if hasattr(self.gym.agent, "projection_parameters")
            else []
        )
        self.projection_ids = {id(p) for p in self.projection_params}
        self.non_projection_base_params = [
            parameter
            for parameter in self.base_params
            if id(parameter) not in self.projection_ids
        ]
        self.prototype_optimizer = None
        self.prototype_scheduler = None
        if self.separate_prototype_optimizer and self.prototype_params:
            self.optimizer = optim.Adam(self.base_params, lr=lr)
            self.prototype_optimizer = optim.Adam(
                self.prototype_params, lr=lr * self.prototype_lr_scale
            )
        else:
            param_groups = []
            if self.base_params:
                param_groups.append({"params": self.base_params, "lr": lr})
            if self.prototype_params:
                self.prototype_group_idx = len(param_groups)
                param_groups.append(
                    {
                        "params": self.prototype_params,
                        "lr": lr * self.prototype_lr_scale,
                    }
                )
            self.optimizer = optim.Adam(param_groups, lr=lr)
        self.scheduler = None
        if (
            lr_decay_factor is not None
            and lr_decay_patience is not None
            and float(lr_decay_factor) < 1.0
        ):
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer,
                mode="min",
                factor=float(lr_decay_factor),
                patience=int(lr_decay_patience),
                min_lr=0.0 if lr_min is None else float(lr_min),
            )
            if self.prototype_optimizer is not None:
                self.prototype_scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                    self.prototype_optimizer,
                    mode="min",
                    factor=float(lr_decay_factor),
                    patience=int(lr_decay_patience),
                    min_lr=0.0 if lr_min is None else float(lr_min),
                )

    @staticmethod
    def _clone_state_dict(module):
        return OrderedDict((k, v.detach().cpu().clone()) for k, v in module.state_dict().items())

    def _slice_batch(self, obj, idx):
        if isinstance(obj, torch.Tensor):
            if obj.ndim == 0:
                return obj
            return obj[idx]
        if isinstance(obj, dict):
            return {k: self._slice_batch(v, idx) for k, v in obj.items()}
        if hasattr(obj, "keys"):
            return obj.__class__({k: self._slice_batch(v, idx) for k, v in obj.items()})
        return obj

    def _maybe_unfreeze_prototypes(self, epoch):
        if (
            self.prototype_params
            and not self.prototypes_projected
            and self.prototype_unfreeze_epoch > 0
            and epoch >= self.prototype_unfreeze_epoch
            and not all(bool(param.requires_grad) for param in self.prototype_params)
        ):
            self.gym.agent.set_prototype_trainable(True)
            print(f"unfroze trainable prototypes at epoch {epoch}")

    def _maybe_project_prototypes(self, epoch):
        if (
            self.prototype_projection_epoch is None
            or self.prototypes_projected
            or epoch < self.prototype_projection_epoch
        ):
            return None
        if not self.prototype_params:
            raise RuntimeError(
                "prototype_projection_epoch requires trainable prototype parameters"
            )
        if not hasattr(self.gym.agent, "snap_prototypes_to_bank"):
            raise RuntimeError(
                "The configured agent cannot project prototypes to training states"
            )
        diagnostics = self.gym.agent.snap_prototypes_to_bank()
        self.prototypes_projected = True
        self.gym.agent.set_prototype_trainable(False)
        print(
            f"projected prototypes to training states at epoch {epoch} "
            f"(mean snap distance {diagnostics['mean_snap_distance']:.6f})"
        )
        return diagnostics

    @staticmethod
    def _gradient_norm(parameters):
        squared = 0.0
        for parameter in parameters:
            if parameter.grad is not None:
                squared += float(parameter.grad.detach().pow(2).sum().cpu().item())
        return float(np.sqrt(squared))

    @staticmethod
    def _clip_gradients(parameters, clipvalue, clipnorm):
        parameters_with_grad = [
            parameter for parameter in parameters if parameter.grad is not None
        ]
        if not parameters_with_grad:
            return False
        if clipvalue is not None:
            torch.nn.utils.clip_grad_value_(parameters_with_grad, clipvalue)
        if clipnorm is not None:
            torch.nn.utils.clip_grad_norm_(parameters_with_grad, clipnorm)
        return True

    def _snapshot_prototype_gradients(self):
        if not self.prototype_params:
            return None
        snapshot = []
        has_gradient = False
        for parameter in self.prototype_params:
            if parameter.grad is None:
                snapshot.append(torch.zeros_like(parameter))
            else:
                snapshot.append(parameter.grad.detach().clone())
                has_gradient = True
            parameter.grad = None
        return snapshot if has_gradient else None

    def _install_consensus_prototype_gradient(self, snapshots):
        snapshots = [sample for sample in snapshots if sample is not None]
        if not snapshots:
            return np.nan
        accepted = 0
        eligible = 0
        threshold = self.prototype_gradient_consensus_threshold
        for param_index, parameter in enumerate(self.prototype_params):
            stacked = torch.stack(
                [sample[param_index] for sample in snapshots], dim=0
            )
            combined = stacked.mean(dim=0)
            if threshold is not None and stacked.shape[0] >= 2:
                flat = stacked.reshape(stacked.shape[0], stacked.shape[1], -1)
                sample_norms = torch.linalg.vector_norm(flat, dim=-1)
                mean_flat = flat.mean(dim=0)
                mean_norms = torch.linalg.vector_norm(mean_flat, dim=-1)
                cosine = torch.sum(flat * mean_flat.unsqueeze(0), dim=-1) / torch.clamp(
                    sample_norms * mean_norms.unsqueeze(0), min=1e-12
                )
                valid = (sample_norms > 1e-12).any(dim=0) & (mean_norms > 1e-12)
                agreement = cosine.mean(dim=0)
                keep = valid & (agreement >= threshold)
                shape = (keep.shape[0],) + (1,) * (combined.ndim - 1)
                combined = combined * keep.reshape(shape)
                accepted += int(keep.sum().item())
                eligible += int(valid.sum().item())
            parameter.grad = combined
        if threshold is None:
            return 1.0
        return float(accepted / eligible) if eligible else 0.0

    def _step_separate_prototypes(self, snapshots):
        if self.prototype_optimizer is None:
            return np.nan, 0
        agreement_rate = self._install_consensus_prototype_gradient(snapshots)
        if not np.isfinite(agreement_rate):
            return agreement_rate, 0
        clipvalue = (
            self.clipvalue
            if self.prototype_clipvalue is None
            else self.prototype_clipvalue
        )
        clipnorm = (
            self.global_clipnorm
            if self.prototype_clipnorm is None
            else self.prototype_clipnorm
        )
        has_gradient = self._clip_gradients(
            self.prototype_params, clipvalue, clipnorm
        )
        if not has_gradient:
            self.prototype_optimizer.zero_grad()
            return agreement_rate, 0
        self.prototype_optimizer.step()
        if hasattr(self.gym.agent, "project_prototype_parameters"):
            self.gym.agent.project_prototype_parameters()
        outward_removed = 0
        if (
            self.prototype_remove_outward_momentum
            and hasattr(self.gym.agent, "remove_outward_prototype_momentum")
        ):
            outward_removed = self.gym.agent.remove_outward_prototype_momentum(
                self.prototype_optimizer
            )
        self.prototype_optimizer.zero_grad()
        return agreement_rate, int(outward_removed)

    @staticmethod
    def _parameter_vector(parameters):
        values = [parameter.detach().reshape(-1).cpu() for parameter in parameters]
        return torch.cat(values) if values else torch.empty(0)

    def _prototype_positions(self):
        if not hasattr(self.gym.agent, "prototypes"):
            return None
        return self.gym.agent.prototypes.detach().cpu().clone()

    def _set_optimization_phase(self, epoch):
        prototype_ready = bool(
            self.prototype_params
            and epoch >= self.prototype_unfreeze_epoch
            and not self.prototypes_projected
        )
        projection_frozen = bool(
            self.projection_freeze_epoch is not None
            and epoch >= self.projection_freeze_epoch
        )
        alternating = bool(
            self.alternating_prototype_epochs
            and epoch >= self.alternating_start_epoch
            and (prototype_ready or self.alternating_static_control)
        )

        if alternating:
            cycle = self.alternating_prototype_epochs + self.alternating_base_epochs
            cycle_position = (epoch - self.alternating_start_epoch) % cycle
            prototype_phase = cycle_position < self.alternating_prototype_epochs
            phase = (
                "prototype_only"
                if prototype_phase and self.prototype_params
                else ("idle_control" if prototype_phase else "base_only")
            )
        else:
            prototype_phase = False
            phase = (
                "projected_finetune"
                if self.prototypes_projected
                else ("joint" if prototype_ready else "base_warmup")
            )

        for parameter in self.base_params:
            trainable = self.base_initial_trainability[id(parameter)]
            if alternating and prototype_phase:
                trainable = False
            if projection_frozen and id(parameter) in self.projection_ids:
                trainable = False
            parameter.requires_grad_(trainable)

        if self.prototype_params:
            self.gym.agent.set_prototype_trainable(
                prototype_ready
                and not self.prototypes_projected
                and not (alternating and not prototype_phase)
            )
        return phase

    def _restore_trainability(self):
        for parameter in self.base_params:
            parameter.requires_grad_(self.base_initial_trainability[id(parameter)])
        if self.prototype_params and not self.prototypes_projected:
            self.gym.agent.set_prototype_trainable(True)

    def train(
        self,
        train_data,
        val_data,
        train_weights,
        val_weights,
        n_epochs=200,
        epoch_refresh=20,
        batch_size=None,
        selection_metric="train_loss",
        selection_alpha_action_abs=0.0,
        selection_alpha_delta_abs=0.0,
        selection_alpha_bound_occupancy=0.0,
        selection_alpha_path_bound_touch=0.0,
    ):
        selection_metric = str(selection_metric)

        def _selection_score(base_train_loss, base_val_loss, val_diag):
            if selection_metric == "train_loss":
                base = float(base_train_loss)
            elif selection_metric == "val_loss":
                base = float(base_val_loss)
            else:
                raise ValueError(f"Unsupported selection_metric '{selection_metric}'")
            return (
                base
                + float(selection_alpha_action_abs) * float(val_diag["action_abs_mean"])
                + float(selection_alpha_delta_abs) * float(val_diag["delta_abs_mean"])
                + float(selection_alpha_bound_occupancy) * float(val_diag["pct_at_any_position_bound"])
                + float(selection_alpha_path_bound_touch) * float(val_diag["pct_paths_touch_any_position_bound"])
            )

        history = {
            "losses": {"batch": [], "training": [], "val": []},
            "losses_err": {"training": [], "val": []},
            "utilities": {
                "training_util": [],
                "training_util0": [],
                "training_util_err": [],
                "training_util0_err": [],
                "val_util": [],
                "val_util0": [],
            },
            "process": {"memory_rss": [], "memory_vms": []},
            "diagnostics": {
                "train_action_abs_mean": [],
                "val_action_abs_mean": [],
                "train_delta_abs_mean": [],
                "val_delta_abs_mean": [],
                "train_pct_at_any_position_bound": [],
                "val_pct_at_any_position_bound": [],
                "train_pct_paths_touch_any_position_bound": [],
                "val_pct_paths_touch_any_position_bound": [],
            },
            "learning_rate": [],
            "learning_rate_prototypes": [],
            "optimization": {
                "phase": [],
                "prototype_gradient_norm": [],
                "projection_gradient_norm": [],
                "base_gradient_norm": [],
                "prototype_gradient_agreement_rate": [],
                "prototype_outward_momentum_removed": [],
                "prototype_drift_l2_mean": [],
                "prototype_drift_l2_max": [],
                "projection_parameter_change_l2": [],
            },
            "selection_metric": selection_metric,
            "selection_scores": {"val": []},
            "best_epoch": -1,
            "best_loss": None,
            "best_score": None,
            "init_loss": None,
            "init_loss_err": None,
            "prototype_unfreeze_epoch": (
                None if not self.prototype_params or self.prototype_unfreeze_epoch <= 0
                else int(self.prototype_unfreeze_epoch)
            ),
            "separate_prototype_optimizer": self.separate_prototype_optimizer,
            "prototype_gradient_accumulation_steps": int(
                self.prototype_gradient_accumulation_steps
            ),
            "prototype_gradient_consensus_threshold": (
                self.prototype_gradient_consensus_threshold
            ),
            "prototype_remove_outward_momentum": (
                self.prototype_remove_outward_momentum
            ),
            "prototype_projection_epoch": self.prototype_projection_epoch,
            "prototype_projection_event": None,
            "projection_freeze_epoch": self.projection_freeze_epoch,
            "alternating_prototype_epochs": self.alternating_prototype_epochs,
            "alternating_base_epochs": self.alternating_base_epochs,
            "alternating_start_epoch": self.alternating_start_epoch,
            "alternating_static_control": self.alternating_static_control,
            "permutation_seed": self.permutation_seed,
            "selection_min_epoch": int(self.selection_min_epoch),
            "requested_epochs": int(n_epochs),
            "completed_epochs": 0,
            "stopped_early": False,
            "stop_epoch": None,
            "early_stopping_patience": self.early_stopping_patience,
            "early_stopping_min_delta": self.early_stopping_min_delta,
            "early_stopping_min_epoch": int(self.early_stopping_min_epoch),
        }

        initial_prototype_positions = self._prototype_positions()
        initial_projection_vector = self._parameter_vector(self.projection_params)

        process = psutil.Process()
        with process.oneshot():
            history["process"]["memory_rss"].append(process.memory_info().rss / (1024.0 * 1024.0))
            history["process"]["memory_vms"].append(process.memory_info().vms / (1024.0 * 1024.0))

        with torch.no_grad():
            init_result = self.gym.forward(train_data, training=False, return_paths=False)
            init_val_result = self.gym.forward(val_data, training=False, return_paths=False)
        init_loss_path = init_result["loss_path"].detach().cpu().numpy()
        init_val_loss_path = init_val_result["loss_path"].detach().cpu().numpy()
        history["init_loss"] = _weighted_mean(train_weights, init_loss_path)
        history["init_loss_err"] = _weighted_err(train_weights, init_loss_path)
        history["best_loss"] = history["init_loss"]
        init_val_loss = _weighted_mean(val_weights, init_val_loss_path)
        init_val_diag = _result_diagnostics(init_val_result, val_data["market"])
        history["best_score"] = (
            _selection_score(history["init_loss"], init_val_loss, init_val_diag)
            if self.selection_min_epoch <= 0
            else float("inf")
        )
        self.best_state_dict = self._clone_state_dict(self.gym) if self.selection_min_epoch <= 0 else None

        n_train = len(train_weights)
        effective_batch_size = 32 if batch_size is None else int(batch_size)
        permutation_generator = None
        if self.permutation_seed is not None:
            permutation_generator = torch.Generator(device="cpu")
            permutation_generator.manual_seed(self.permutation_seed)
        early_stop_best_score = float("inf")
        early_stop_last_improvement = None

        for epoch in range(n_epochs):
            projection_event = self._maybe_project_prototypes(epoch)
            if projection_event is not None:
                history["prototype_projection_event"] = {
                    "epoch": int(epoch),
                    **projection_event,
                }
            self._maybe_unfreeze_prototypes(epoch)
            optimization_phase = self._set_optimization_phase(epoch)
            self.gym.train()
            permutation = torch.randperm(
                n_train, generator=permutation_generator
            )
            batch_losses = []
            batch_sizes = []
            prototype_gradient_norms = []
            projection_gradient_norms = []
            base_gradient_norms = []
            prototype_gradient_agreement_rates = []
            prototype_outward_momentum_removed = []
            prototype_gradient_snapshots = []
            optimize_epoch = any(
                parameter.requires_grad for parameter in self.gym.parameters()
            )

            for start in range(0, n_train, effective_batch_size):
                idx = permutation[start:start + effective_batch_size]
                batch = self._slice_batch(train_data, idx)
                self.optimizer.zero_grad()
                if self.prototype_optimizer is not None:
                    self.prototype_optimizer.zero_grad()
                if optimize_epoch:
                    batch_result = self.gym.forward(
                        batch, training=True, return_paths=False
                    )
                    batch_result["loss"].backward()
                    prototype_gradient_norms.append(
                        self._gradient_norm(self.prototype_params)
                    )
                    projection_gradient_norms.append(
                        self._gradient_norm(self.projection_params)
                    )
                    base_gradient_norms.append(
                        self._gradient_norm(self.non_projection_base_params)
                    )
                    if self.prototype_optimizer is not None:
                        prototype_gradient_snapshots.append(
                            self._snapshot_prototype_gradients()
                        )
                        if self._clip_gradients(
                            self.base_params,
                            self.clipvalue,
                            self.global_clipnorm,
                        ):
                            self.optimizer.step()
                        prototype_step_due = (
                            len(prototype_gradient_snapshots)
                            >= self.prototype_gradient_accumulation_steps
                            or start + effective_batch_size >= n_train
                        )
                        if prototype_step_due:
                            agreement_rate, outward_removed = (
                                self._step_separate_prototypes(
                                    prototype_gradient_snapshots
                                )
                            )
                            if np.isfinite(agreement_rate):
                                prototype_gradient_agreement_rates.append(
                                    float(agreement_rate)
                                )
                            prototype_outward_momentum_removed.append(
                                int(outward_removed)
                            )
                            prototype_gradient_snapshots = []
                    else:
                        if self._clip_gradients(
                            self.gym.parameters(),
                            self.clipvalue,
                            self.global_clipnorm,
                        ):
                            self.optimizer.step()
                        if hasattr(
                            self.gym.agent, "project_prototype_parameters"
                        ):
                            self.gym.agent.project_prototype_parameters()
                else:
                    with torch.no_grad():
                        batch_result = self.gym.forward(
                            batch, training=False, return_paths=False
                        )
                    prototype_gradient_norms.append(0.0)
                    projection_gradient_norms.append(0.0)
                    base_gradient_norms.append(0.0)
                batch_losses.append(float(batch_result["loss"].detach().cpu().item()))
                batch_sizes.append(int(idx.numel()))

            batch_loss = float(np.average(batch_losses, weights=batch_sizes))

            self.gym.eval()
            with torch.no_grad():
                train_result = self.gym.forward(train_data, training=False, return_paths=False)
                val_result = self.gym.forward(val_data, training=False, return_paths=False)

            train_loss_path = train_result["loss_path"].detach().cpu().numpy()
            val_loss_path = val_result["loss_path"].detach().cpu().numpy()
            train_utility = train_result["utility"].detach().cpu().numpy()
            train_utility0 = train_result["utility0"].detach().cpu().numpy()
            val_utility = val_result["utility"].detach().cpu().numpy()
            val_utility0 = val_result["utility0"].detach().cpu().numpy()
            train_diag = _result_diagnostics(train_result, train_data["market"])
            val_diag = _result_diagnostics(val_result, val_data["market"])

            train_loss = _weighted_mean(train_weights, train_loss_path)
            val_loss = _weighted_mean(val_weights, val_loss_path)
            history["losses"]["batch"].append(batch_loss)
            history["losses"]["training"].append(train_loss)
            history["losses"]["val"].append(val_loss)
            history["losses_err"]["training"].append(_weighted_err(train_weights, train_loss_path))
            history["losses_err"]["val"].append(_weighted_err(val_weights, val_loss_path))

            history["utilities"]["training_util"].append(_weighted_mean(train_weights, train_utility))
            history["utilities"]["training_util0"].append(_weighted_mean(train_weights, train_utility0))
            history["utilities"]["training_util_err"].append(_weighted_err(train_weights, train_utility))
            history["utilities"]["training_util0_err"].append(_weighted_err(train_weights, train_utility0))
            history["utilities"]["val_util"].append(_weighted_mean(val_weights, val_utility))
            history["utilities"]["val_util0"].append(_weighted_mean(val_weights, val_utility0))
            history["diagnostics"]["train_action_abs_mean"].append(train_diag["action_abs_mean"])
            history["diagnostics"]["val_action_abs_mean"].append(val_diag["action_abs_mean"])
            history["diagnostics"]["train_delta_abs_mean"].append(train_diag["delta_abs_mean"])
            history["diagnostics"]["val_delta_abs_mean"].append(val_diag["delta_abs_mean"])
            history["diagnostics"]["train_pct_at_any_position_bound"].append(train_diag["pct_at_any_position_bound"])
            history["diagnostics"]["val_pct_at_any_position_bound"].append(val_diag["pct_at_any_position_bound"])
            history["diagnostics"]["train_pct_paths_touch_any_position_bound"].append(train_diag["pct_paths_touch_any_position_bound"])
            history["diagnostics"]["val_pct_paths_touch_any_position_bound"].append(val_diag["pct_paths_touch_any_position_bound"])
            history["learning_rate"].append(float(self.optimizer.param_groups[0]["lr"]))
            if self.prototype_optimizer is not None:
                history["learning_rate_prototypes"].append(
                    float(self.prototype_optimizer.param_groups[0]["lr"])
                )
            elif self.prototype_group_idx is not None:
                history["learning_rate_prototypes"].append(
                    float(self.optimizer.param_groups[self.prototype_group_idx]["lr"])
                )
            else:
                history["learning_rate_prototypes"].append(np.nan)
            current_prototypes = self._prototype_positions()
            if initial_prototype_positions is not None and current_prototypes is not None:
                prototype_drift = torch.linalg.vector_norm(
                    current_prototypes - initial_prototype_positions, dim=1
                ).numpy()
                drift_mean = float(prototype_drift.mean())
                drift_max = float(prototype_drift.max())
            else:
                drift_mean = np.nan
                drift_max = np.nan
            projection_change = self._parameter_vector(self.projection_params)
            projection_change = (
                float(torch.linalg.vector_norm(projection_change - initial_projection_vector).item())
                if projection_change.numel()
                else 0.0
            )
            history["optimization"]["phase"].append(optimization_phase)
            history["optimization"]["prototype_gradient_norm"].append(
                float(np.average(prototype_gradient_norms, weights=batch_sizes))
            )
            history["optimization"]["projection_gradient_norm"].append(
                float(np.average(projection_gradient_norms, weights=batch_sizes))
            )
            history["optimization"]["base_gradient_norm"].append(
                float(np.average(base_gradient_norms, weights=batch_sizes))
            )
            history["optimization"]["prototype_gradient_agreement_rate"].append(
                float(np.mean(prototype_gradient_agreement_rates))
                if prototype_gradient_agreement_rates
                else np.nan
            )
            history["optimization"]["prototype_outward_momentum_removed"].append(
                int(np.sum(prototype_outward_momentum_removed))
            )
            history["optimization"]["prototype_drift_l2_mean"].append(drift_mean)
            history["optimization"]["prototype_drift_l2_max"].append(drift_max)
            history["optimization"]["projection_parameter_change_l2"].append(
                projection_change
            )
            selection_score = _selection_score(train_loss, val_loss, val_diag)
            history["selection_scores"]["val"].append(float(selection_score))

            if train_loss < history["best_loss"]:
                history["best_loss"] = train_loss
            if epoch >= self.selection_min_epoch and selection_score < history["best_score"]:
                history["best_score"] = float(selection_score)
                history["best_epoch"] = epoch
                self.best_state_dict = self._clone_state_dict(self.gym)

            # Track material improvements as soon as checkpoints are eligible,
            # but delay termination until the configured minimum stop epoch.
            # Otherwise a strong checkpoint found before that minimum is
            # forgotten and patience is incorrectly restarted at the boundary.
            early_stop_update_eligible = epoch >= self.selection_min_epoch
            if (
                self.early_stopping_patience is not None
                and early_stop_update_eligible
            ):
                if (
                    early_stop_last_improvement is None
                    or selection_score
                    < early_stop_best_score - self.early_stopping_min_delta
                ):
                    early_stop_best_score = float(selection_score)
                    early_stop_last_improvement = int(epoch)

            if self.scheduler is not None:
                monitor_value = val_loss if self.scheduler_monitor == "val" else train_loss
                self.scheduler.step(monitor_value)
                if self.prototype_scheduler is not None:
                    self.prototype_scheduler.step(monitor_value)

            with process.oneshot():
                history["process"]["memory_rss"].append(process.memory_info().rss / (1024.0 * 1024.0))
                history["process"]["memory_vms"].append(process.memory_info().vms / (1024.0 * 1024.0))

            if epoch % epoch_refresh == 0:
                print(
                    f"epoch {epoch} | batch {batch_loss:.4f} | train {train_loss:.4f} "
                    f"| val {val_loss:.4f} | select {selection_score:.4f}"
                )

            if (
                self.early_stopping_patience is not None
                and early_stop_last_improvement is not None
                and epoch >= self.early_stopping_min_epoch
                and epoch - early_stop_last_improvement
                >= self.early_stopping_patience
            ):
                history["stopped_early"] = True
                history["stop_epoch"] = int(epoch)
                print(
                    "early stopping at epoch "
                    f"{epoch}; no material validation improvement for "
                    f"{self.early_stopping_patience} epochs"
                )
                break

        history["completed_epochs"] = len(history["losses"]["training"])

        if self.best_state_dict is None:
            self.best_state_dict = self._clone_state_dict(self.gym)
            history["best_epoch"] = max(0, history["completed_epochs"] - 1)

        if self.best_state_dict is not None:
            self.gym.load_state_dict(self.best_state_dict)
        self._restore_trainability()

        if history["best_epoch"] >= 0:
            k = int(history["best_epoch"])
            history["best_val_action_abs_mean"] = float(history["diagnostics"]["val_action_abs_mean"][k])
            history["best_val_delta_abs_mean"] = float(history["diagnostics"]["val_delta_abs_mean"][k])
            history["best_val_pct_at_any_position_bound"] = float(history["diagnostics"]["val_pct_at_any_position_bound"][k])
            history["best_val_pct_paths_touch_any_position_bound"] = float(
                history["diagnostics"]["val_pct_paths_touch_any_position_bound"][k]
            )
            history["selected_prototype_drift_l2_mean"] = float(
                history["optimization"]["prototype_drift_l2_mean"][k]
            )
            history["selected_projection_parameter_change_l2"] = float(
                history["optimization"]["projection_parameter_change_l2"][k]
            )
        else:
            history["best_val_action_abs_mean"] = float(init_val_diag["action_abs_mean"])
            history["best_val_delta_abs_mean"] = float(init_val_diag["delta_abs_mean"])
            history["best_val_pct_at_any_position_bound"] = float(init_val_diag["pct_at_any_position_bound"])
            history["best_val_pct_paths_touch_any_position_bound"] = float(
                init_val_diag["pct_paths_touch_any_position_bound"]
            )
            history["selected_prototype_drift_l2_mean"] = np.nan
            history["selected_projection_parameter_change_l2"] = np.nan

        return history
