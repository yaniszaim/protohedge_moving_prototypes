"""Isolated, resumable V13 training. Legacy trainers and studies are unchanged."""

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deephedging import moving_prototypes_v9_utils as v9
from deephedging.base_torch import torchCast
from deephedging.world_torch import SimpleWorld_Spot_ATM


def atomic_torch(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def load_torch(path):
    # Only locally generated research checkpoints are loaded here.
    return torch.load(path, map_location="cpu", weights_only=False)


def seed_for(seed, partition, index=0):
    return int(np.random.SeedSequence([130013, int(seed), int(partition), int(index)])
               .generate_state(1)[0])


def gains(gym, data, batch_size):
    n = len(data["market"]["hedges"])
    pieces = []
    with torch.no_grad():
        for start in range(0, n, batch_size):
            result = gym(v9._slice_nested(data, slice(start, start + batch_size)),
                         training=False, return_paths=False)
            pieces.append(result["gains"].detach().cpu())
    result = torch.cat(pieces)
    if not torch.isfinite(result).all():
        raise FloatingPointError("Nonfinite evaluation gains; this run is not valid.")
    return result


def cvar(values, alpha=0.5):
    return v9.empirical_expected_shortfall(values, alpha)


def regret_loss(candidate, reference):
    return torch.relu(reference.detach() - candidate).mean()


@torch.no_grad()
def limit_behavior(agent, before, features, cap, max_backtracks=12):
    """Backtrack ONLY positions, holding the current reference actions fixed."""
    proposal = agent.prototypes.detach().clone()
    agent.prototypes.copy_(before)
    old_actions = agent(features)
    action_range = (agent.action_high - agent.action_low).clamp_min(1e-8)
    full_change = None
    for i in range(max_backtracks + 1):
        fraction = 0.5 ** i
        agent.prototypes.copy_(before + fraction * (proposal - before))
        change = float((((agent(features) - old_actions) / action_range).square().mean()).sqrt())
        if full_change is None:
            full_change = change
        if np.isfinite(change) and change <= cap:
            return fraction, change, full_change
    agent.prototypes.copy_(before)
    return 0.0, 0.0, full_change


class V13Training:
    def __init__(self, components, options, artifact_dir, request_hash,
                 reference=None, initial_active=None, state_bank=None):
        self.components = components
        self.gym = components["gym"]
        self.trainer = components["trainer"]
        self.options = options
        self.directory = Path(artifact_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.request_hash = request_hash
        self.reference = reference
        self.active = None if initial_active is None else torch.as_tensor(initial_active).bool()
        self.state_bank = state_bank
        self.bank = state_bank
        self.cap = None
        self.trace = []
        self.trials = []
        self.best = None
        self.best_score = -np.inf
        self.best_epoch = -1
        self.elapsed = 0.0
        self.generator = torch.Generator().manual_seed(int(options["permutation_seed"]))
        self.step_stats = []

    def _probe_data(self, epoch, split):
        cfg = dict(self.components["config"]["world"])
        cfg.pop("val_world", None)
        cfg.update(samples=self.options["probe_samples"],
                   seed=seed_for(self.options["seed"], 30 + split, epoch))
        return torchCast(SimpleWorld_Spot_ATM(cfg).torch_data)

    @torch.no_grad()
    def _refresh_bank(self, epoch):
        if self.state_bank is None:
            return
        data = self.components["train_data"]
        n = len(data["market"]["hedges"])
        rng = np.random.default_rng(seed_for(self.options["seed"], 32, epoch))
        indices = torch.as_tensor(rng.choice(n, min(n, 64), replace=False))
        result = self.gym(v9._slice_nested(data, indices), training=False, return_paths=True)
        current = result["agent_features"].reshape(-1, self.state_bank.shape[1]).detach()
        limit = self.options["behavior_bank_size"] // 2
        self.bank = torch.cat([self.state_bank[:limit], current[:limit]])

    def _select_trials(self, epoch):
        agent = self.gym.agent
        p = agent.prototypes
        original = p.detach().clone()
        probes = [self._probe_data(epoch, split) for split in (0, 1)]
        # The simulator sorts paths by terminal price. Never take its first
        # minibatch as a representative sample of the context.
        rng = np.random.default_rng(seed_for(self.options["seed"], 33, epoch))
        indices = torch.as_tensor(rng.choice(self.options["probe_samples"],
                                  min(self.options["batch_size"], self.options["probe_samples"]), replace=False))
        sample = v9._slice_nested(probes[0], indices)
        result = self.gym(sample, training=True, return_paths=False)
        loss = result["loss"]
        if self.options["regret_weight"]:
            with torch.no_grad():
                ref = self.reference(sample, training=False)["gains"]
            loss = loss + self.options["regret_weight"] * regret_loss(result["gains"], ref)
        gradient, = torch.autograd.grad(loss, p)
        norms = gradient.norm(dim=1)
        shortlist = norms.argsort(descending=True)[:min(self.options["trial_candidates"], len(p))]
        baseline = [cvar(gains(self.gym, data, self.options["eval_batch_size"]).numpy())
                    for data in probes]
        accepted = []
        proposals = {}
        try:
            for index in shortlist.tolist():
                if not torch.isfinite(norms[index]) or float(norms[index]) <= 1e-12:
                    continue
                with torch.no_grad():
                    p.copy_(original)
                    p[index].add_(-gradient[index] / norms[index] * self.options["trial_step"])
                    agent.project_prototype_parameters()
                    if self.cap is not None:
                        limit_behavior(agent, original, self.bank, self.cap)
                    proposal = p[index].clone()
                effects = [cvar(gains(self.gym, data, self.options["eval_batch_size"]).numpy()) - base
                           for data, base in zip(probes, baseline)]
                keep = min(effects) > self.options["trial_min_effect"]
                self.trials.append(dict(epoch=epoch, prototype=index, effect_probe1=effects[0],
                                        effect_probe2=effects[1], accepted=keep))
                if keep:
                    accepted.append(index)
                    proposals[index] = proposal
            with torch.no_grad():
                p.copy_(original)
                for index in accepted:
                    p[index].copy_(proposals[index])
                if self.cap is not None:
                    limit_behavior(agent, original, self.bank, self.cap)
            joint = [cvar(gains(self.gym, data, self.options["eval_batch_size"]).numpy()) - base
                     for data, base in zip(probes, baseline)] if accepted else [0.0, 0.0]
            if min(joint) <= self.options["trial_min_effect"]:
                accepted = []
            self.active.zero_()
            self.active[accepted[:self.options["active_prototypes"]]] = True
            self.trials.append(dict(epoch=epoch, prototype=-1, effect_probe1=joint[0],
                                    effect_probe2=joint[1], accepted=bool(accepted)))
            self.trainer.prototype_optimizer.state.clear()
        finally:
            with torch.no_grad():
                p.copy_(original)
            self.trainer.optimizer.zero_grad(set_to_none=True)
            self.trainer.prototype_optimizer.zero_grad(set_to_none=True)

    def _prototype_step(self, snapshots):
        trainer, agent = self.trainer, self.gym.agent
        if not snapshots or not any(x is not None for x in snapshots):
            return
        trainer._install_consensus_prototype_gradient(snapshots)
        p = agent.prototypes
        p.grad.mul_(self.active[:, None])
        trainer._clip_gradients([p], self.options["prototype_clipvalue"],
                                self.options["prototype_clipnorm"])
        state = trainer.prototype_optimizer.state.get(p, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][~self.active] = 0
        before = p.detach().clone()
        old_optimizer = copy.deepcopy(trainer.prototype_optimizer.state_dict())
        trainer.prototype_optimizer.step()
        agent.project_prototype_parameters()
        with torch.no_grad():
            p[~self.active] = before[~self.active]
        fraction, change, proposal_change = 1.0, np.nan, np.nan
        if self.options["behavior_fraction"] is not None:
            if self.cap is None:
                with torch.no_grad():
                    proposed = p.clone()
                    after = agent(self.bank)
                    p.copy_(before)
                    diff = (after - agent(self.bank)) / (agent.action_high - agent.action_low)
                    scale = float(diff.square().mean().sqrt())
                    p.copy_(proposed)
                self.cap = max(1e-8, self.options["behavior_fraction"] * scale)
            fraction, change, proposal_change = limit_behavior(agent, before, self.bank, self.cap)
            if fraction == 0:
                trainer.prototype_optimizer.load_state_dict(old_optimizer)
            elif fraction < 1:
                trainer.prototype_optimizer.state[p]["exp_avg"].zero_()
        agent.remove_outward_prototype_momentum(trainer.prototype_optimizer)
        trainer.prototype_optimizer.zero_grad(set_to_none=True)
        self.step_stats.append((fraction, change, proposal_change))

    def _checkpoint(self, next_epoch):
        trainer = self.trainer
        atomic_torch(dict(
            request_hash=self.request_hash, next_epoch=next_epoch,
            state=trainer._clone_state_dict(self.gym), optimizer=trainer.optimizer.state_dict(),
            prototype_optimizer=None if trainer.prototype_optimizer is None else trainer.prototype_optimizer.state_dict(),
            best=self.best, best_score=self.best_score, best_epoch=self.best_epoch,
            trace=self.trace, trials=self.trials, active=self.active, cap=self.cap,
            bank=self.bank, elapsed=self.elapsed, generator=self.generator.get_state(),
            torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
        ), self.directory / "resume.pt")
        v9._atomic_csv(pd.DataFrame(self.trace), self.directory / "training_trace.csv")
        v9._atomic_csv(pd.DataFrame(self.trials), self.directory / "prototype_trials.csv")

    def fit(self, stop_after=None):
        options, trainer = self.options, self.trainer
        training = self.components["train_data"]
        validation = self.components["val_data"]
        n = len(training["market"]["hedges"])
        checkpoint = self.directory / "resume.pt"
        start_epoch = 0
        if checkpoint.exists():
            saved = load_torch(checkpoint)
            if saved["request_hash"] != self.request_hash:
                raise ValueError("Resume request changed; use a new output root.")
            self.gym.load_state_dict(saved["state"], strict=True)
            trainer.optimizer.load_state_dict(saved["optimizer"])
            if trainer.prototype_optimizer is not None:
                trainer.prototype_optimizer.load_state_dict(saved["prototype_optimizer"])
            for key in ("best", "best_score", "best_epoch", "trace", "trials", "active", "cap", "bank", "elapsed"):
                setattr(self, key, saved[key])
            self.generator.set_state(saved["generator"])
            torch.set_rng_state(saved["torch_rng"])
            np.random.set_state(saved["numpy_rng"])
            start_epoch = saved["next_epoch"]
            print(f"Resuming {self.directory.name}: epoch {start_epoch}/{options['epochs']}", flush=True)
        elif options["continuation"]:
            self.best_score = cvar(gains(self.gym, validation, options["eval_batch_size"]).numpy())
            self.best = trainer._clone_state_dict(self.gym)
        reference_gains = None
        if options["regret_weight"]:
            reference_gains = gains(self.reference, training, options["eval_batch_size"])
        end = options["epochs"] if stop_after is None else min(options["epochs"], stop_after)
        for epoch in range(start_epoch, end):
            started = time.perf_counter()
            phase = trainer._set_optimization_phase(epoch)
            if trainer.prototype_optimizer is not None and epoch % options["trial_every"] == 0:
                self._refresh_bank(epoch)
                if options["trial_selection"] and epoch > 0:
                    self._select_trials(epoch)
            self.gym.train()
            permutation = torch.randperm(n, generator=self.generator)
            snapshots = []
            batch_losses, proto_norms, base_norms = [], [], []
            self.step_stats = []
            for start in range(0, n, options["batch_size"]):
                idx = permutation[start:start + options["batch_size"]]
                batch = v9._slice_nested(training, idx)
                trainer.optimizer.zero_grad(set_to_none=True)
                if trainer.prototype_optimizer is not None:
                    trainer.prototype_optimizer.zero_grad(set_to_none=True)
                result = self.gym(batch, training=True, return_paths=False)
                loss = result["loss"]
                if reference_gains is not None:
                    loss = loss + options["regret_weight"] * regret_loss(result["gains"], reference_gains[idx])
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at epoch {epoch}; refusing to hide failed seed.")
                loss.backward()
                norms = [trainer._gradient_norm(trainer.prototype_params), trainer._gradient_norm(trainer.base_params)]
                if not np.isfinite(norms).all():
                    raise FloatingPointError(f"Nonfinite gradients at epoch {epoch}")
                proto_norms.append(norms[0])
                base_norms.append(norms[1])
                if trainer.prototype_optimizer is not None:
                    snapshots.append(trainer._snapshot_prototype_gradients())
                if trainer._clip_gradients(trainer.base_params, trainer.clipvalue, trainer.global_clipnorm):
                    trainer.optimizer.step()
                if trainer.prototype_optimizer is not None and (
                    len(snapshots) >= options["accumulation_steps"] or start + options["batch_size"] >= n
                ):
                    self._prototype_step(snapshots)
                    snapshots = []
                batch_losses.append((float(loss.detach()), len(idx)))
            self.gym.eval()
            score = np.nan
            if (epoch + 1) % options["validate_every"] == 0 or epoch + 1 == options["epochs"]:
                score = cvar(gains(self.gym, validation, options["eval_batch_size"]).numpy())
                if score > self.best_score:
                    self.best_score, self.best_epoch = score, epoch
                    self.best = trainer._clone_state_dict(self.gym)
            elapsed = time.perf_counter() - started
            self.elapsed += elapsed
            agent = self.gym.agent
            drift = (agent.prototypes - agent.initial_prototypes).detach().norm(dim=1) if hasattr(agent, "prototypes") else torch.zeros(1)
            fractions = [x[0] for x in self.step_stats]
            self.trace.append(dict(epoch=epoch, phase=phase, batch_loss=np.average(
                [x[0] for x in batch_losses], weights=[x[1] for x in batch_losses]),
                validation_cvar50=score, best_cvar50=self.best_score, seconds=elapsed,
                cumulative_seconds=self.elapsed, prototype_gradient_norm=max(proto_norms),
                base_gradient_norm=max(base_norms), prototype_drift_mean=float(drift.mean()),
                prototype_drift_max=float(drift.max()), active_prototypes=0 if self.active is None else int(self.active.sum()),
                behavior_cap=self.cap, mean_step_fraction=float(np.mean(fractions)) if fractions else np.nan,
                rejected_steps=sum(x == 0 for x in fractions), backtracked_steps=sum(x < 1 for x in fractions)))
            if (epoch + 1) % options["checkpoint_every"] == 0 or epoch + 1 == end:
                self._checkpoint(epoch + 1)
            if epoch == start_epoch or (epoch + 1) % options["print_every"] == 0:
                remaining = elapsed * (options["epochs"] - epoch - 1) / 3600
                print(f"{self.directory.name}: {epoch+1}/{options['epochs']}, best CVaR50 {self.best_score:.6f}, "
                      f"{elapsed:.1f}s/epoch, model ETA ~{remaining:.1f}h", flush=True)
        if end == options["epochs"]:
            if self.best is None:
                raise RuntimeError("No eligible validation checkpoint was produced.")
            self.gym.load_state_dict(self.best, strict=True)
        return dict(completed_epochs=end, selected_epoch=self.best_epoch,
                    validation_cvar50=self.best_score, training_seconds=self.elapsed,
                    behavior_cap=self.cap)
