"""Local throughput estimate including accepted-update and context costs."""

import gc
import math
import time

import numpy as np
import pandas as pd
import torch

from deephedging import moving_prototypes_v9_utils as v9
from deephedging.moving_prototypes_v14_utils import _config, method, v14_workload
from deephedging.run_train_torch import build_experiment_components


def benchmark_v14_runtime(study, repeats=3):
    cfg = study["config"]
    rows = []
    for k in [0] + cfg["prototype_counts"]:
        for continuation in ([False] if k == 0 else [False, True]):
            spec = method("timing", moving=True) if continuation else None
            model = v9._vanilla_model_config() if k == 0 else dict(
                agent_type="protopnet", proto_variant="standard", feature_list=list(v9.V9_FEATURES),
                prototype_init=np.random.default_rng(14).normal(size=(k, 5)).astype(np.float32),
                learn_prototypes=continuation, projection_trainable=not continuation,
                prototype_trust_radius=cfg["trust_radius"])
            config = _config(study, cfg["seeds"][0], model, spec)
            batch = config["training"]["batch_size"]
            config["world"].update(samples=max(batch, cfg["eval_batch_size"]),
                                   val_world=dict(samples=32, seed=145003))
            fitted = build_experiment_components(config)
            gym, trainer = fitted["gym"], fitted["trainer"]
            trainer._set_optimization_phase(0)
            sample = v9._slice_nested(fitted["train_data"], slice(0, batch))
            durations = []
            for i in range(repeats + 1):
                start = time.perf_counter()
                trainer.optimizer.zero_grad(set_to_none=True)
                if trainer.prototype_optimizer:
                    trainer.prototype_optimizer.zero_grad(set_to_none=True)
                result = gym(sample, training=True)
                result["loss"].backward()
                trainer._clip_gradients(trainer.base_params, trainer.clipvalue, trainer.global_clipnorm)
                trainer.optimizer.step()
                if trainer.prototype_optimizer:
                    trainer._clip_gradients(trainer.prototype_params, .25, .5)
                    trainer.prototype_optimizer.step()
                    gym.agent.project_prototype_parameters()
                if i:
                    durations.append(time.perf_counter()-start)
            with torch.no_grad():
                start = time.perf_counter()
                gym(fitted["train_data"], training=False)
                per_path = (time.perf_counter()-start)/config["world"]["samples"]
            epochs = config["training"]["epochs"]
            seconds = np.median(durations)*math.ceil(cfg["train_samples"]/batch)*epochs
            seconds += per_path*(cfg["train_samples"]+cfg["val_samples"])*math.ceil(epochs/cfg["validate_every"])
            rows.append(dict(k=k, continuation=continuation, batch_seconds=float(np.median(durations)),
                             forward_path_seconds=per_path, ordinary_fit_hours=float(seconds/3600)))
            del fitted, gym, trainer, result
            gc.collect()
    table = pd.DataFrame(rows)
    seeds = len(cfg["seeds"])
    source_hours = seeds*float(table.loc[table.k.eq(0), "ordinary_fit_hours"].iloc[0])
    base_hours = seeds*table[~table.continuation & table.k.gt(0)].ordinary_fit_hours.sum()
    continuation = table[table.continuation].set_index("k")
    dev = cfg["development_k"]
    # Eight continuation branches at the development size; three or four elsewhere.
    other = continuation.drop(index=dev)
    ordinary_low = seeds*(8*continuation.loc[dev, "ordinary_fit_hours"]+3*other.ordinary_fit_hours.sum())
    ordinary_high = seeds*(8*continuation.loc[dev, "ordinary_fit_hours"]+4*other.ordinary_fit_hours.sum())
    blocks = math.ceil(math.ceil(cfg["train_samples"]/cfg["continuation_batch_size"])/cfg["accumulation_steps"])
    # Two probes, before/full/half: worst-case three rollouts per gate.
    gate_paths = blocks*cfg["continuation_epochs"]*2*3*cfg["probe_samples"]
    gate_low = seeds*2*gate_paths*continuation.loc[dev, "forward_path_seconds"]/3600
    gate_high = gate_low+seeds*2*gate_paths*other.forward_path_seconds.sum()/3600
    contexts = seeds*sum(cfg[f"selector_{s}_contexts"] for s in ("train", "calibration", "test"))
    paths = contexts*cfg["selector_paths"]
    selector_range = [paths*2*continuation.forward_path_seconds.min()/3600,
                      paths*2*continuation.forward_path_seconds.max()/3600]
    fit_counts = v14_workload(cfg)
    evaluation = fit_counts.maximum_fits.sum()*(cfg["evaluation_samples"]+cfg["audit_samples"])*continuation.forward_path_seconds.max()/3600
    # Old trial-mask scans, JS banks, dry runs, clustering, bootstrap, disk, and
    # thermal effects are not measured by the simple minibatch probe.
    low = .8*(source_hours+base_hours+ordinary_low+gate_low+selector_range[0])
    high = 1.8*(source_hours+base_hours+ordinary_high+gate_high+selector_range[1]+evaluation)
    result = dict(estimated_hours_range=[float(low), float(high)],
                  context_count=contexts, paired_market_futures=paths,
                  accepted_update_overhead_hours=[float(gate_low), float(gate_high)],
                  context_forward_hours=selector_range,
                  note="Rough local throughput estimate, not a completion promise. Includes gate/context rollouts; extra margin covers unmeasured costs. Keep computer awake.")
    v9._atomic_csv(table, study["root"]/"runtime_probe.csv")
    v9._write_json_atomic(result, study["root"]/"runtime_estimate.json")
    return {**result, "timing": table}
