"""Small local timing probe; does not train or select study models."""

import math
import time

import numpy as np
import pandas as pd
import torch

from deephedging import moving_prototypes_v9_utils as v9
from deephedging.moving_prototypes_v13_training import V13Training
from deephedging.moving_prototypes_v13_utils import _config, _options, method
from deephedging.run_train_torch import build_experiment_components


def benchmark_v13_runtime(study, repeats=12):
    cfg = study["config"]
    rows = []
    small, large = cfg["prototype_counts"]
    tasks = [("vanilla", 0, None, 3), ("base_small", small, None, 3), ("base_large", large, None, 3),
             ("static_small", small, method("static", moving=False), 9),
             ("moving_small", small, method("moving", behavior=0.25), 21),
             ("static_large", large, method("static", moving=False), 3),
             ("moving_large", large, method("moving", behavior=0.25), 3)]
    for label, k, spec, count in tasks:
        if k:
            model = dict(agent_type="protopnet", proto_variant="standard", feature_list=list(v9.V9_FEATURES),
                         prototype_init=np.random.default_rng(13).normal(size=(k, 5)).astype(np.float32),
                         learn_prototypes=bool(spec and spec["moving"]),
                         projection_trainable=spec is None, prototype_trust_radius=cfg["trust_radius"])
        else:
            model = v9._vanilla_model_config()
        config = _config(study, cfg["seeds"][0], model, spec)
        batch = config["training"]["batch_size"]
        config["world"].update(samples=max(cfg["eval_batch_size"], batch),
                                val_world=dict(samples=32, seed=1234567))
        fitted = build_experiment_components(config)
        trainer, gym = fitted["trainer"], fitted["gym"]
        trainer._set_optimization_phase(0)
        sample = v9._slice_nested(fitted["train_data"], slice(0, batch))
        active = np.zeros(k, dtype=bool)
        active[:min(k, cfg["active_prototypes"])] = True
        bank = torch.zeros(cfg["behavior_bank_size"], 5)
        runner = V13Training(fitted, _options(study, config, spec), study["root"] / "timing_probe",
                             "timing-only", initial_active=active if k else None, state_bank=bank if k else None)
        durations, snapshots = [], []
        for i in range(repeats + 2):
            started = time.perf_counter()
            trainer.optimizer.zero_grad(set_to_none=True)
            if trainer.prototype_optimizer is not None:
                trainer.prototype_optimizer.zero_grad(set_to_none=True)
            loss = gym(sample, training=True)["loss"]
            loss.backward()
            trainer._gradient_norm(trainer.prototype_params)
            trainer._gradient_norm(trainer.base_params)
            if trainer.prototype_optimizer is not None:
                snapshots.append(trainer._snapshot_prototype_gradients())
            trainer._clip_gradients(trainer.base_params, trainer.clipvalue, trainer.global_clipnorm)
            trainer.optimizer.step()
            if trainer.prototype_optimizer is not None and len(snapshots) >= cfg["accumulation_steps"]:
                runner._prototype_step(snapshots)
                snapshots = []
            if i >= 2:
                durations.append(time.perf_counter()-started)
        with torch.no_grad():
            started = time.perf_counter()
            gym(fitted["train_data"], training=False)
            forward = time.perf_counter()-started
        seconds = float(np.mean(durations))
        epochs = config["training"]["epochs"]
        train_seconds = seconds * math.ceil(cfg["train_samples"]/batch)*epochs
        validation_seconds = forward * math.ceil(cfg["val_samples"]/cfg["eval_batch_size"])*math.ceil(epochs/cfg["validate_every"])
        rows.append(dict(task=label, fits=count, batch_seconds=seconds, forward_batch_seconds=forward,
                         hours_per_fit=(train_seconds+validation_seconds)/3600,
                         projected_hours=count*(train_seconds+validation_seconds)/3600))
    frame = pd.DataFrame(rows)
    # Trial-selection refreshes include up to 8 single-prototype probes and one
    # joint probe, each evaluated on two independent probe batches.
    sf = frame.loc[frame.task.eq("moving_small"), "forward_batch_seconds"].iloc[0]
    lf = frame.loc[frame.task.eq("moving_large"), "forward_batch_seconds"].iloc[0]
    rounds = max(0, (cfg["continuation_epochs"]-1)//cfg["trial_every"])
    probe_multiplier = rounds*2*(cfg["trial_candidates"]+2)*math.ceil(cfg["probe_samples"]/cfg["eval_batch_size"])
    trial_hours = probe_multiplier*(12*sf+3*lf)/3600
    contexts = sum(cfg[f"selector_{part}_contexts"] for part in ("train", "calibration", "test"))*len(cfg["seeds"])
    selector_hours = contexts*2*math.ceil(cfg["selector_paths"]/cfg["eval_batch_size"])*lf/3600
    evaluation_hours = 45*math.ceil(cfg["evaluation_samples"]/cfg["eval_batch_size"])*lf/3600
    central = float(frame.projected_hours.sum()+trial_hours+selector_hours+evaluation_hours)
    result = dict(timing=frame, training_hours=float(frame.projected_hours.sum()),
                  trial_overhead_hours=float(trial_hours), selector_hours=float(selector_hours),
                  evaluation_hours=float(evaluation_hours),
                  estimated_hours_range=[0.8*central, 1.6*central],
                  note="Extrapolation, not a guarantee: initialization, KMeans, audits, bootstrap, disk, and thermal throttling vary. CPU path; computer must remain awake.")
    v9._atomic_csv(frame, study["root"] / "runtime_probe.csv")
    v9._write_json_atomic({k: v for k, v in result.items() if k != "timing"}, study["root"] / "runtime_estimate.json")
    return result
