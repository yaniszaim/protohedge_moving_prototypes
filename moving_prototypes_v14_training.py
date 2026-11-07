"""V14 isolated training: behavioral budgets and transactional accepted updates.

No V13 code or artifacts are modified. Trial probes are newly simulated training
data, never checkpoint-validation or development-evaluation trajectories.
"""

import copy
import hashlib
import time

import numpy as np
import pandas as pd
import torch

from deephedging import moving_prototypes_v9_utils as v9
from deephedging.base_torch import torchCast
from deephedging.moving_prototypes_v13_training import (
    V13Training, atomic_torch, cvar, gains, load_torch,
)
from deephedging.world_torch import SimpleWorld_Spot_ATM


def seed_for(seed, partition, index=0):
    return int(np.random.SeedSequence([140014, int(seed), int(partition), int(index)])
               .generate_state(1)[0])


def state_hash(state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.no_grad()
def behavior_change(agent, before, bank):
    """Position-only JS/rms changes, with current actions/projection fixed."""
    proposal = agent.prototypes.detach().clone()
    new_action, new_weight = agent(bank, return_weights=True)
    try:
        agent.prototypes.copy_(before)
        old_action, old_weight = agent(bank, return_weights=True)
    finally:
        agent.prototypes.copy_(proposal)
    # Double precision avoids a negative JS caused by float32 cancellation.
    p, q = old_weight.double(), new_weight.double()
    middle = ((p + q) / 2).clamp_min(1e-30)
    js = .5 * ((p * (p.clamp_min(1e-30).log() - middle.log())).sum(-1)
               + (q * (q.clamp_min(1e-30).log() - middle.log())).sum(-1))
    return float(js.mean().clamp_min(0)), float((new_action - old_action).double().square().mean().sqrt())


@torch.no_grad()
def limit_joint_behavior(agent, before, bank, routing_cap, action_cap):
    proposal = agent.prototypes.detach().clone()
    full = None
    for exponent in range(7):
        fraction = .5 ** exponent
        agent.prototypes.copy_(before + fraction * (proposal - before))
        routing, action = behavior_change(agent, before, bank)
        full = (routing, action) if full is None else full
        if np.isfinite([routing, action]).all() and routing <= routing_cap and action <= action_cap:
            return fraction, routing, action, full
    agent.prototypes.copy_(before)
    return 0., 0., 0., full


def transaction_snapshot(gym, optimizers):
    return dict(state={k: v.detach().clone() for k, v in gym.state_dict().items()},
                optimizers=[copy.deepcopy(opt.state_dict()) for opt in optimizers])


def restore_transaction(gym, optimizers, snapshot):
    gym.load_state_dict(snapshot["state"], strict=True)
    for optimizer, saved in zip(optimizers, snapshot["optimizers"]):
        optimizer.load_state_dict(saved)
        optimizer.zero_grad(set_to_none=True)


def accept_transaction(gym, optimizers, before, evaluate, feasible=None):
    """Evaluate exact full/half candidates; reject restores all optimizer moments.

    evaluate() returns two aligned gain arrays. No threshold fitting occurs here.
    Accepted line-search steps retain the full proposal's Adam moments; moments
    are NOT silently recomputed using validation outcomes. The convention is
    shared by accepted-static and accepted-moving controls.
    """
    proposal = transaction_snapshot(gym, optimizers)
    gym.load_state_dict(before["state"], strict=True)
    baseline = evaluate()
    attempts = []
    parameter_names = set(dict(gym.named_parameters()))
    for fraction in (1., .5):
        candidate = {}
        for key, value in proposal["state"].items():
            old = before["state"][key]
            candidate[key] = old + fraction * (value - old) if fraction != 1 and key in parameter_names else value
        gym.load_state_dict(candidate, strict=True)
        evaluated_hash = state_hash(gym.state_dict())
        if feasible is not None and not feasible():
            attempts.append(dict(fraction=fraction, accepted=False, feasible=False,
                                 evaluated_sha=evaluated_hash))
            continue
        outcomes = evaluate()
        effects = [cvar(new) - cvar(old) for new, old in zip(outcomes, baseline)]
        pooled = cvar(np.concatenate(outcomes)) - cvar(np.concatenate(baseline))
        keep = bool(np.isfinite(effects + [pooled]).all() and min(effects) >= 0 and pooled > 0)
        attempts.append(dict(fraction=fraction, effect_probe1=effects[0], effect_probe2=effects[1],
                             pooled_effect=pooled, accepted=keep, feasible=True, evaluated_sha=evaluated_hash))
        if keep:
            for optimizer, state in zip(optimizers, proposal["optimizers"]):
                optimizer.load_state_dict(state)
            assert evaluated_hash == state_hash(gym.state_dict())
            return attempts, dict(accepted=True, fraction=fraction, before_sha=state_hash(before["state"]),
                                  proposed_sha=state_hash(proposal["state"]), accepted_sha=evaluated_hash)
    restore_transaction(gym, optimizers, before)
    return attempts, dict(accepted=False, fraction=0., before_sha=state_hash(before["state"]),
                          proposed_sha=state_hash(proposal["state"]), accepted_sha=state_hash(gym.state_dict()))


@torch.no_grad()
def checkpoint_metrics(gym, data, batch_size):
    """Comparable empirical CVaR and separated loss components at ONE state."""
    values, totals, n = [], {}, len(data["market"]["hedges"])
    for start in range(0, n, batch_size):
        batch = v9._slice_nested(data, slice(start, start + batch_size))
        result = gym(batch, training=False, return_paths=False)
        size = len(result["gains"])
        values.append(result["gains"].cpu().numpy())
        for name, value in {"hedged_threshold_loss": -result["utility"].mean(),
                            "unhedged_loss": -result["utility0"].mean(),
                            "anchor_loss": result["anchor_penalty"],
                            "total_objective": result["loss"]}.items():
            totals[name] = totals.get(name, 0.) + float(value) * size / n
    joined = np.concatenate(values)
    if not np.isfinite(joined).all() or not np.isfinite(list(totals.values())).all():
        raise FloatingPointError("Nonfinite fixed-checkpoint metrics")
    return {**totals, "cvar50": cvar(joined), "cvar05": cvar(joined, .05), "mean_gain": float(joined.mean())}


class V14Training(V13Training):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.budgets = None
        self.updates = []
        self.calibration_proposals = []
        self.accepted_movement_steps = 0
        self.best_accepted_movement_steps = 0
        self.best_train_metrics = None

    def _probe_data(self, epoch, split):
        cfg = dict(self.components["config"]["world"])
        cfg.pop("val_world", None)
        cfg.update(samples=self.options["probe_samples"], seed=seed_for(self.options["seed"], 70 + split, epoch))
        return torchCast(SimpleWorld_Spot_ATM(cfg).torch_data)

    def _raw_prototype_step(self, snapshots):
        trainer, agent = self.trainer, self.gym.agent
        trainer._install_consensus_prototype_gradient(snapshots)
        p = agent.prototypes
        if p.grad is None:
            return
        p.grad.mul_(self.active[:, None])
        trainer._clip_gradients([p], self.options["prototype_clipvalue"], self.options["prototype_clipnorm"])
        for key in ("exp_avg", "exp_avg_sq"):
            if key in trainer.prototype_optimizer.state.get(p, {}):
                trainer.prototype_optimizer.state[p][key][~self.active] = 0
        old = p.detach().clone()
        trainer.prototype_optimizer.step()
        agent.project_prototype_parameters()
        with torch.no_grad():
            p[~self.active] = old[~self.active]

    def _calibrate_budgets(self):
        if self.options["joint_fraction"] is None or self.budgets is not None:
            return
        optimizers = [self.trainer.optimizer, self.trainer.prototype_optimizer]
        original = transaction_snapshot(self.gym, optimizers)
        rng = torch.Generator().manual_seed(seed_for(self.options["seed"], 60))
        training = self.components["train_data"]
        n = len(training["market"]["hedges"])
        saved_rng = torch.get_rng_state()
        try:
            for index in range(self.options["budget_proposals"]):
                restore_transaction(self.gym, optimizers, original)
                samples = []
                for _ in range(self.options["accumulation_steps"]):
                    idx = torch.randperm(n, generator=rng)[:self.options["batch_size"]]
                    result = self.gym(v9._slice_nested(training, idx), training=True)
                    gradient, = torch.autograd.grad(result["loss"], self.gym.agent.prototypes)
                    if not torch.isfinite(gradient).all():
                        raise FloatingPointError("Nonfinite dry-run prototype gradient")
                    samples.append([gradient])
                before = self.gym.agent.prototypes.detach().clone()
                self._raw_prototype_step(samples)
                routing, action = behavior_change(self.gym.agent, before, self.bank)
                self.calibration_proposals.append(dict(proposal=index, routing_js=routing, action_rms=action))
        finally:
            restore_transaction(self.gym, optimizers, original)
            torch.set_rng_state(saved_rng)
        budgets = {}
        for name, floor in (("routing_js", 1e-12), ("action_rms", 1e-8)):
            values = np.asarray([row[name] for row in self.calibration_proposals])
            if not np.isfinite(values).all():
                raise FloatingPointError("Nonfinite behavior-budget calibration")
            positive = values[values > floor]
            scale = float(np.median(positive)) if len(positive) else floor
            budgets[name] = max(floor, scale * self.options["joint_fraction"])
            budgets[name + "_floor_used"] = not len(positive)
        self.budgets = budgets

    def _prototype_step(self, snapshots):
        if self.options["joint_fraction"] is None:
            return super()._prototype_step(snapshots)
        agent, trainer = self.gym.agent, self.trainer
        before = agent.prototypes.detach().clone()
        old_optimizer = copy.deepcopy(trainer.prototype_optimizer.state_dict())
        self._raw_prototype_step(snapshots)
        fraction, routing, action, full = limit_joint_behavior(
            agent, before, self.bank, self.budgets["routing_js"], self.budgets["action_rms"])
        if fraction == 0:
            trainer.prototype_optimizer.load_state_dict(old_optimizer)
        # Accepted backtracked positions use the proposed Adam moments. The next
        # transaction checks its own actual effect; no claim of an RL theorem.
        if fraction > 0:
            agent.remove_outward_prototype_momentum(trainer.prototype_optimizer)
        trainer.prototype_optimizer.zero_grad(set_to_none=True)
        self.step_stats.append((fraction, action, full[1]))
        self.updates.append(dict(kind="behavior", epoch=self.epoch, block=self.block,
                                 fraction=fraction, routing_js=routing, action_rms=action,
                                 full_routing_js=full[0], full_action_rms=full[1]))

    def _gate_block(self, snapshot, index):
        probes = [self._probe_data(index, split) for split in (0, 1)]
        optimizers = [self.trainer.optimizer]
        if self.trainer.prototype_optimizer is not None:
            optimizers.append(self.trainer.prototype_optimizer)
        def evaluate():
            return [gains(self.gym, data, self.options["eval_batch_size"]).numpy() for data in probes]
        def feasible():
            if self.budgets is None:
                return True
            routing, action = behavior_change(self.gym.agent, snapshot["state"]["agent.prototypes"], self.bank)
            return (np.isfinite([routing, action]).all() and routing <= self.budgets["routing_js"]
                    and action <= self.budgets["action_rms"])
        # Halving both actions and positions need not preserve a nonlinear
        # behavior bound: check the actual full/half candidate again.
        attempts, decision = accept_transaction(self.gym, optimizers, snapshot, evaluate, feasible)
        for attempt in attempts:
            self.updates.append(dict(kind="probe_attempt", epoch=self.epoch, block=self.block, **attempt))
        self.updates.append(dict(kind="transaction", epoch=self.epoch, block=self.block, **decision))
        if decision["accepted"] and self.trainer.prototype_optimizer is not None:
            if not torch.equal(self.gym.agent.prototypes, snapshot["state"]["agent.prototypes"]):
                self.accepted_movement_steps += 1
        return decision["accepted"]

    def _checkpoint(self, next_epoch):
        trainer = self.trainer
        saved = dict(request_hash=self.request_hash, next_epoch=next_epoch,
                     state=trainer._clone_state_dict(self.gym), optimizer=trainer.optimizer.state_dict(),
                     prototype_optimizer=None if trainer.prototype_optimizer is None else trainer.prototype_optimizer.state_dict(),
                     generator=self.generator.get_state(), torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state())
        for key in ("best", "best_score", "best_epoch", "trace", "trials", "active", "cap", "bank", "elapsed",
                    "budgets", "updates", "calibration_proposals", "accepted_movement_steps",
                    "best_accepted_movement_steps", "best_train_metrics"):
            saved[key] = getattr(self, key)
        atomic_torch(saved, self.directory / "resume.pt")
        for name, rows in (("training_trace", self.trace), ("prototype_trials", self.trials),
                           ("update_audit", self.updates), ("budget_calibration", self.calibration_proposals)):
            v9._atomic_csv(pd.DataFrame(rows), self.directory / f"{name}.csv")

    def fit(self, stop_after=None):
        opt, trainer = self.options, self.trainer
        training, validation = self.components["train_data"], self.components["val_data"]
        n = len(training["market"]["hedges"])
        start_epoch = 0
        checkpoint = self.directory / "resume.pt"
        if checkpoint.exists():
            saved = load_torch(checkpoint)
            if saved["request_hash"] != self.request_hash:
                raise ValueError("V14 resume request changed")
            self.gym.load_state_dict(saved["state"], strict=True)
            trainer.optimizer.load_state_dict(saved["optimizer"])
            if trainer.prototype_optimizer is not None:
                trainer.prototype_optimizer.load_state_dict(saved["prototype_optimizer"])
            for key in ("best", "best_score", "best_epoch", "trace", "trials", "active", "cap", "bank", "elapsed",
                        "budgets", "updates", "calibration_proposals", "accepted_movement_steps",
                        "best_accepted_movement_steps", "best_train_metrics"):
                setattr(self, key, saved[key])
            self.generator.set_state(saved["generator"])
            torch.set_rng_state(saved["torch_rng"])
            np.random.set_state(saved["numpy_rng"])
            start_epoch = saved["next_epoch"]
            print(f"Resuming {self.directory.name}: {start_epoch}/{opt['epochs']}", flush=True)
        else:
            trainer._set_optimization_phase(0)
            self._calibrate_budgets()
            if opt["continuation"]:
                self.best_score = cvar(gains(self.gym, validation, opt["eval_batch_size"]).numpy())
                self.best = trainer._clone_state_dict(self.gym)
                self.best_train_metrics = checkpoint_metrics(self.gym, training, opt["eval_batch_size"])
        end = opt["epochs"] if stop_after is None else min(opt["epochs"], stop_after)
        for epoch in range(start_epoch, end):
            started = time.perf_counter()
            self.epoch = epoch
            phase = trainer._set_optimization_phase(epoch)
            if trainer.prototype_optimizer is not None and opt["joint_fraction"] is None and epoch % opt["trial_every"] == 0:
                self._refresh_bank(epoch)
                if opt["trial_selection"] and epoch > 0:
                    self._select_trials(epoch)
            self.gym.train()
            permutation = torch.randperm(n, generator=self.generator)
            batch_losses, proto_norms, base_norms, self.step_stats = [], [], [], []
            base_clips, rejected_blocks = 0, 0
            chunks = list(range(0, n, opt["batch_size"]))
            block_size = opt["accumulation_steps"]
            for block, block_start in enumerate(range(0, len(chunks), block_size)):
                self.block = block
                optimizers = [trainer.optimizer] + ([trainer.prototype_optimizer] if trainer.prototype_optimizer else [])
                snapshot = transaction_snapshot(self.gym, optimizers) if opt["accept_updates"] else None
                snapshots = []
                old_positions = self.gym.agent.prototypes.detach().clone() if trainer.prototype_optimizer else None
                for start in chunks[block_start:block_start + block_size]:
                    idx = permutation[start:start + opt["batch_size"]]
                    trainer.optimizer.zero_grad(set_to_none=True)
                    if trainer.prototype_optimizer:
                        trainer.prototype_optimizer.zero_grad(set_to_none=True)
                    result = self.gym(v9._slice_nested(training, idx), training=True)
                    loss = result["loss"]
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite loss at epoch {epoch}")
                    loss.backward()
                    pn, bn = trainer._gradient_norm(trainer.prototype_params), trainer._gradient_norm(trainer.base_params)
                    if not np.isfinite([pn, bn]).all():
                        raise FloatingPointError(f"Nonfinite gradients at epoch {epoch}")
                    proto_norms.append(pn)
                    base_norms.append(bn)
                    base_clips += int(bn > (trainer.global_clipnorm or np.inf))
                    if trainer.prototype_optimizer:
                        snapshots.append(trainer._snapshot_prototype_gradients())
                    if trainer._clip_gradients(trainer.base_params, trainer.clipvalue, trainer.global_clipnorm):
                        trainer.optimizer.step()
                    batch_losses.append((float(loss.detach()), len(idx)))
                if trainer.prototype_optimizer:
                    self._prototype_step(snapshots)
                if opt["accept_updates"]:
                    token = epoch * ((len(chunks) + block_size - 1) // block_size) + block
                    rejected_blocks += int(not self._gate_block(snapshot, token))
                elif old_positions is not None and not torch.equal(old_positions, self.gym.agent.prototypes):
                    self.accepted_movement_steps += 1
            self.gym.eval()
            fixed = {}
            score = np.nan
            if (epoch + 1) % opt["validate_every"] == 0 or epoch + 1 == opt["epochs"]:
                train_metrics = checkpoint_metrics(self.gym, training, opt["eval_batch_size"])
                val_metrics = checkpoint_metrics(self.gym, validation, opt["eval_batch_size"])
                fixed = {f"{split}_{key}": value for split, metrics in (("training", train_metrics), ("validation", val_metrics)) for key, value in metrics.items()}
                score = val_metrics["cvar50"]
                if score > self.best_score:
                    self.best_score, self.best_epoch = score, epoch
                    self.best = trainer._clone_state_dict(self.gym)
                    self.best_train_metrics = train_metrics
                    self.best_accepted_movement_steps = self.accepted_movement_steps
            elapsed = time.perf_counter() - started
            self.elapsed += elapsed
            agent = self.gym.agent
            drift = (agent.prototypes - agent.initial_prototypes).detach().norm(dim=1) if hasattr(agent, "prototypes") else torch.zeros(1)
            fractions = [row[0] for row in self.step_stats]
            self.trace.append(dict(epoch=epoch, phase=phase, validation_cvar50=score,
                batch_loss=np.average([x[0] for x in batch_losses], weights=[x[1] for x in batch_losses]),
                best_cvar50=self.best_score, seconds=elapsed, cumulative_seconds=self.elapsed,
                prototype_gradient_norm=max(proto_norms), base_gradient_norm=max(base_norms),
                base_clipped_batches=base_clips, prototype_drift_mean=float(drift.mean()), prototype_drift_max=float(drift.max()),
                mean_step_fraction=float(np.mean(fractions)) if fractions else np.nan,
                rejected_steps=sum(x == 0 for x in fractions), rejected_blocks=rejected_blocks,
                accepted_movement_steps=self.accepted_movement_steps, **{k: v for k, v in fixed.items() if k != "validation_cvar50"}))
            if (epoch + 1) % opt["checkpoint_every"] == 0 or epoch + 1 == end:
                self._checkpoint(epoch + 1)
            if epoch == start_epoch or (epoch + 1) % opt["print_every"] == 0:
                print(f"{self.directory.name}: {epoch+1}/{opt['epochs']}, best CVaR50 {self.best_score:.6f}, "
                      f"{elapsed:.1f}s/epoch, model ETA ~{elapsed*(opt['epochs']-epoch-1)/3600:.1f}h", flush=True)
        if end == opt["epochs"]:
            if self.best is None:
                raise RuntimeError("No finite validation checkpoint")
            self.gym.load_state_dict(self.best, strict=True)
        return dict(completed_epochs=end, selected_epoch=self.best_epoch, validation_cvar50=self.best_score,
                    training_seconds=self.elapsed, behavior_cap=self.cap, joint_budgets=self.budgets,
                    selected_training_metrics=self.best_train_metrics,
                    selected_accepted_movement_steps=self.best_accepted_movement_steps)
