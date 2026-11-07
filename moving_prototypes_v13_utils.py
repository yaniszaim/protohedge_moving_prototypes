"""V13 staged development study. No V12 artifacts or source files are modified."""

import copy
import gc
import hashlib
import json
import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

from deephedging import moving_prototypes_v9_utils as v9
from deephedging.base_torch import torchCast
from deephedging.moving_prototypes_v13_training import (
    V13Training, atomic_torch, cvar, gains, load_torch, seed_for,
)
from deephedging.prototype_extraction_torch import build_prototype_payload, save_prototype_payload
from deephedging.run_train_torch import _merged_config, build_experiment_components
from deephedging.world_torch import SimpleWorld_Spot_ATM


ROOT = Path(__file__).resolve().parent
CODE_FILES = [
    "moving_prototypes_v13_utils.py", "moving_prototypes_v13_training.py",
    "moving_prototypes_v13_selector.py", "moving_prototypes_v9_utils.py",
    "run_train_torch.py", "trainer_torch.py", "agents_torch.py", "gym_torch.py",
    "world_torch.py", "objectives_torch.py", "prototype_extraction_torch.py",
    "prototype_loss_torch.py", "softclip_torch.py", "base_torch.py",
]


def digest_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def code_hash():
    return v9._json_hash({name: digest_file(ROOT / name) for name in CODE_FILES})


def v13_profile(name="large"):
    cfg = dict(
        name=name, seeds=[131003, 131009, 131017], train_samples=20000, val_samples=8000,
        evaluation_samples=100000, audit_samples=5000, base_epochs=800, continuation_epochs=400,
        prototype_counts=[100, 500], base_batch_size=32, continuation_batch_size=256,
        eval_batch_size=512, audit_batch_size=128, validate_every=5, checkpoint_every=5,
        print_every=25, threads=1, active_prototypes=32, trust_radius=0.0025,
        anchor_weight=0.01, prototype_lr_scale=0.01, accumulation_steps=8,
        behavior_bank_size=1024, behavior_fractions=[0.25, 1.0], trial_every=25,
        trial_candidates=8, probe_samples=2048, trial_step=0.00025, trial_min_effect=0.0,
        regret_weights=[0.1, 1.0], bootstrap_repeats=300,
        selector_train_contexts=100, selector_calibration_contexts=100, selector_test_contexts=100,
        selector_paths=10000, selector_alpha=0.10, selector_tolerance=0.0,
        selector_bootstrap_repeats=200, selector_feature_paths=128,
    )
    if name == "smoke":
        cfg.update(seeds=[139001, 139003, 139007], train_samples=64, val_samples=48,
                   evaluation_samples=128, audit_samples=32, base_epochs=2, continuation_epochs=2,
                   prototype_counts=[4, 8], base_batch_size=32, continuation_batch_size=32,
                   eval_batch_size=32, audit_batch_size=16, validate_every=1, checkpoint_every=1,
                   print_every=1, threads=1, active_prototypes=2, accumulation_steps=2,
                   behavior_bank_size=64, trial_every=1, trial_candidates=2, probe_samples=32,
                   bootstrap_repeats=10, selector_train_contexts=12, selector_calibration_contexts=12,
                   selector_test_contexts=12, selector_paths=64, selector_bootstrap_repeats=10,
                   selector_feature_paths=16)
    elif name != "large":
        raise ValueError("Profile must be 'large' or 'smoke'.")
    return cfg


def method(name, moving=True, behavior=None, trial=False, regret=0.0):
    return dict(name=name, moving=bool(moving), behavior_fraction=behavior,
                trial_selection=bool(trial), regret_weight=float(regret))


def part_a_methods(cfg):
    return [method("static", moving=False), method("moving_reference"),
            method("behavior_tight", behavior=cfg["behavior_fractions"][0]),
            method("behavior_loose", behavior=cfg["behavior_fractions"][1])]


def v13_workload(profile="large"):
    cfg = v13_profile(profile) if isinstance(profile, str) else profile
    n = len(cfg["seeds"])
    return pd.DataFrame([
        ("Shared vanilla models", n), ("Static bases, two K values", 2*n),
        ("A: movement / behavior", 4*n), ("B: trial selection", 2*n),
        ("C: matched regret objectives", 4*n), ("D: larger-bank continuations", 2*n),
    ], columns=["work", "fits"])


def create_v13_study(profile="large", output_root=None):
    cfg = v13_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    if len(cfg["seeds"]) != len(set(cfg["seeds"])):
        raise ValueError("Training seeds must be distinct.")
    if len(cfg["prototype_counts"]) != 2 or len(cfg["regret_weights"]) != 2 or len(cfg["behavior_fractions"]) != 2:
        raise ValueError("V13 requires two K values, two behavior caps, and two penalty strengths.")
    protocol = dict(schema="moving_protohedge.v13.development.v1", profile=cfg, code_sha256=code_hash(),
                    primary="paired CVaR50 versus matched continuation", confirmatory=False,
                    selection="median validation CVaR50 difference across all three seeds",
                    checkpoint_selection="maximum empirical validation CVaR50, not penalized loss",
                    context_risk="P(authorize AND true context CVaR50 disadvantage > tolerance)",
                    selector_guarantee="exploratory: finite Monte Carlo labels; no certified safety claim")
    fingerprint = v9._json_hash(protocol)
    root = Path(output_root) if output_root else ROOT / ".deephedging_real_runs" / "moving_prototypes_v13" / cfg["name"] / fingerprint[:12]
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    v9._guard_json(protocol, root / "protocol.json", "V13 protocol")
    torch.set_num_threads(cfg["threads"])
    return dict(root=root, config=cfg, fingerprint=fingerprint, protocol=protocol)


def _guard_code(study):
    if code_hash() != study["protocol"]["code_sha256"]:
        raise RuntimeError("Code changed after setup. Restart the kernel and create a new fingerprinted study.")


def _world(study, seed, scenario="stochastic_volatility"):
    cfg = study["config"]
    return {**v9.v9_scenario_config(scenario), "samples": cfg["train_samples"],
            "seed": seed_for(seed, 1),
            "val_world": {"samples": cfg["val_samples"], "seed": seed_for(seed, 2)}}


def _config(study, seed, model, spec=None, scenario="stochastic_volatility"):
    cfg = study["config"]
    continuation = spec is not None
    moving = continuation and spec["moving"]
    epochs = cfg["continuation_epochs"] if continuation else cfg["base_epochs"]
    batch = cfg["continuation_batch_size"] if continuation else cfg["base_batch_size"]
    training = v9._training_config(seed, epochs, batch, selection_min_epoch=0,
        learn_prototypes=moving, anchor_weight=cfg["anchor_weight"] if moving else 0.0,
        prototype_lr_scale=cfg["prototype_lr_scale"] if moving else 1.0,
        projection_freeze_epoch=0 if continuation else None)
    training.update(proto_diversity_weight=0.0, proto_l2_weight=0.0,
                    separate_prototype_optimizer=bool(moving), prototype_clipvalue=0.25,
                    prototype_clipnorm=0.5, prototype_gradient_accumulation_steps=cfg["accumulation_steps"],
                    prototype_remove_outward_momentum=True, permutation_seed=seed_for(seed, 3))
    return _merged_config(override_world=_world(study, seed, scenario), override_model=model,
                          override_training=training,
                          override_objective=dict(risk_measure="cvar", risk_aversion=1.0,
                                                  tail_mixture_weight=0.0, tail_alpha=0.05))


def _options(study, config, spec):
    cfg = study["config"]
    return {**cfg, **(spec or method("base", moving=False)), **config["training"],
            "continuation": spec is not None, "accumulation_steps": cfg["accumulation_steps"]}


def _fit(study, path, config, spec=None, initial_path=None, controls=None):
    _guard_code(study)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    proto = config["model"].get("prototype_path")
    request = dict(study=study["fingerprint"], config=config, method=spec,
                   initial_sha=None if initial_path is None else digest_file(initial_path),
                   prototypes_sha=None if proto is None else digest_file(proto))
    request_hash = v9._json_hash(request)
    v9._guard_json(request, path / "request.json", "V13 fit request")
    metadata_path = path / "metadata.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if metadata["request_sha256"] != request_hash or metadata["state_sha256"] != digest_file(path / "gym_state.pt"):
            raise ValueError(f"Corrupted or mismatched completed artifact: {path}")
        print(f"Cached: {path.relative_to(study['root'])}", flush=True)
        return path
    components = build_experiment_components(config)
    reference = None
    initial_state = None
    if initial_path is not None:
        initial_state = load_torch(initial_path)
        components["gym"].load_state_dict(initial_state, strict=True)
        if spec["regret_weight"]:
            reference = copy.deepcopy(components["gym"])
            reference.eval()
            for parameter in reference.parameters():
                parameter.requires_grad_(False)
    print(f"Training V13: {path.relative_to(study['root'])}", flush=True)
    runner = V13Training(components, _options(study, config, spec), path, request_hash,
                         reference=reference,
                         initial_active=None if controls is None else controls["active"],
                         state_bank=None if controls is None else controls["bank"])
    metadata = runner.fit()
    selected = components["trainer"]._clone_state_dict(components["gym"])
    if initial_state is not None:
        projection_change = sum(float((selected[k] - initial_state[k]).square().sum())
                                for k in selected if "pre_mlp" in k) ** 0.5
        if projection_change != 0:
            raise RuntimeError("Continuation changed its frozen projection.")
        if not spec["moving"] and not torch.equal(selected["agent.prototypes"], initial_state["agent.prototypes"]):
            raise RuntimeError("Static continuation changed prototype positions.")
        metadata["projection_change_l2"] = projection_change
    atomic_torch(selected, path / "gym_state.pt")
    metadata.update(request_sha256=request_hash, config=config, method=spec,
                    state_sha256=digest_file(path / "gym_state.pt"), fit_kind="continuation" if spec else "base",
                    seed=config["training"]["seed"], prototype_count=int(getattr(components["gym"].agent, "num_prototypes", 0)))
    v9._write_json_atomic(metadata, metadata_path)
    del runner, components, reference
    gc.collect()
    return path


def load_fit(path):
    path = Path(path)
    metadata = json.loads((path / "metadata.json").read_text())
    if digest_file(path / "gym_state.pt") != metadata["state_sha256"]:
        raise ValueError(f"Checkpoint hash mismatch: {path}")
    components = build_experiment_components(metadata["config"])
    components["gym"].load_state_dict(load_torch(path / "gym_state.pt"), strict=True)
    components["gym"].eval()
    return components


def _seed_root(study, seed, scenario="stochastic_volatility"):
    return study["root"] / scenario / f"seed_{seed}"


def ensure_base(study, seed, k, scenario="stochastic_volatility"):
    root = _seed_root(study, seed, scenario)
    source = _fit(study, root / "vanilla", _config(study, seed, v9._vanilla_model_config(), scenario=scenario))
    proto_path = root / f"training_only_prototypes_k{k}.pkl"
    extraction = dict(source_sha=digest_file(source / "gym_state.pt"), k=k, partition="training_only")
    extraction_path = proto_path.with_suffix(".json")
    if not proto_path.exists():
        fitted = load_fit(source)
        result = v9.evaluate_gym_in_batches(fitted["gym"], fitted["train_data"],
                                            batch_size=study["config"]["eval_batch_size"], return_paths=True)
        payload = build_prototype_payload(world=fitted["world"], result=result, n_prototypes=k,
                                          feature_names=v9.V9_FEATURES, random_state=seed, max_points=None)
        save_prototype_payload(payload, proto_path)
        v9._write_json_atomic({**extraction, "sha256": digest_file(proto_path)}, extraction_path)
        del fitted, result, payload
        gc.collect()
    else:
        saved = json.loads(extraction_path.read_text())
        if saved != {**extraction, "sha256": digest_file(proto_path)}:
            raise ValueError("Prototype source changed or extraction file is corrupted.")
    model = v9._prototype_model_config(proto_path, learn_prototypes=False)
    base = _fit(study, root / f"k{k}" / "base", _config(study, seed, model, scenario=scenario))
    return base, proto_path


def _controls(study, base):
    path = base / "training_controls.pt"
    if path.exists():
        saved = load_torch(path)
        if saved["base_sha"] != digest_file(base / "gym_state.pt"):
            raise ValueError("Training controls do not match base checkpoint.")
        return saved
    fitted = load_fit(base)
    gym, data = fitted["gym"], fitted["train_data"]
    cfg = study["config"]
    usage, outcomes, banks = [], [], []
    n = len(data["market"]["hedges"])
    # Worlds are sorted by terminal price; sample training states across paths.
    bank_indices = torch.as_tensor(np.random.default_rng(13).choice(n, min(n, 64), replace=False))
    with torch.no_grad():
        bank_result = gym(v9._slice_nested(data, bank_indices), training=False, return_paths=True)
        bank = bank_result["agent_features"].reshape(-1, gym.agent.input_dim)
        idx = torch.linspace(0, len(bank)-1, min(len(bank), cfg["behavior_bank_size"])).long()
        banks.append(bank[idx].cpu())
        del bank_result
        for start in range(0, n, cfg["audit_batch_size"]):
            result = gym(v9._slice_nested(data, slice(start, start+cfg["audit_batch_size"])),
                         training=False, return_paths=True)
            usage.append(result["prototype_weights"].mean(dim=1).cpu())
            outcomes.append(result["gains"].cpu())
    usage = torch.cat(usage).numpy()
    outcomes = torch.cat(outcomes).numpy()
    indices = np.argsort(outcomes)[:max(1, int(np.ceil(0.05*n)))]
    overall, tail = usage.mean(0), usage[indices].mean(0)
    score = tail * (1 + np.maximum(np.log((tail + 1e-12)/(overall + 1e-12)), 0))
    active = np.zeros(len(score), dtype=bool)
    active[np.argsort(score)[-min(cfg["active_prototypes"], len(score)):]] = True
    positive = tail[active & (tail > 1e-12)]
    median = float(np.median(positive)) if len(positive) else 1.0
    scales = np.clip(np.sqrt(median / np.maximum(tail, median*0.25)), 0.5, 2.0)
    saved = dict(active=active, scales=scales.tolist(), bank=torch.cat(banks),
                 base_sha=digest_file(base / "gym_state.pt"), partition="training_only")
    atomic_torch(saved, path)
    return saved


def fit_branch(study, seed, k, spec, scenario="stochastic_volatility"):
    base, proto_path = ensure_base(study, seed, k, scenario)
    controls = _controls(study, base) if spec["moving"] else None
    model = v9._prototype_model_config(proto_path, learn_prototypes=spec["moving"])
    model["projection_trainable"] = False
    if spec["moving"]:
        model.update(prototype_trust_radius=study["config"]["trust_radius"],
                     prototype_gradient_scales=controls["scales"])
    cfg = _config(study, seed, model, spec, scenario)
    return _fit(study, base.parent / spec["name"], cfg, spec=spec,
                initial_path=base / "gym_state.pt", controls=controls)


def _validation_table(study, specs, k, scenario="stochastic_volatility"):
    rows = []
    for seed in study["config"]["seeds"]:
        root = _seed_root(study, seed, scenario) / f"k{k}"
        for spec in specs:
            metadata = json.loads((root / spec["name"] / "metadata.json").read_text())
            rows.append(dict(seed=seed, k=k, model=spec["name"],
                             validation_cvar50=metadata["validation_cvar50"],
                             selected_epoch=metadata["selected_epoch"],
                             training_seconds=metadata["training_seconds"]))
    return pd.DataFrame(rows)


def _choose(study, specs, k, name, static_name="static"):
    table = _validation_table(study, specs + [method(static_name, moving=False)], k)
    base = table[table.model.eq(static_name)].set_index("seed").validation_cvar50
    table = table[~table.model.eq(static_name)].copy()
    table["gap"] = table.validation_cvar50 - table.seed.map(base)
    ranking = table.groupby("model").agg(median_gap=("gap", "median"), mean_gap=("gap", "mean"),
                                         seeds=("seed", "nunique")).reset_index()
    if not ranking.seeds.eq(len(study["config"]["seeds"])).all():
        raise RuntimeError("Cannot choose a method with missing seeds.")
    ranking = ranking.sort_values(["median_gap", "model"], ascending=[False, True])
    winner = next(x for x in specs if x["name"] == ranking.iloc[0].model)
    v9._guard_json(winner, study["root"] / f"{name}.json", "V13 validation selection")
    v9._atomic_csv(ranking, study["root"] / f"{name}_ranking.csv")
    return winner


def read_choice(study, name):
    path = study["root"] / f"{name}.json"
    if not path.exists():
        raise RuntimeError(f"Run the preceding section first: missing {name}.")
    return json.loads(path.read_text())


def run_part_a(study):
    cfg = study["config"]
    k = cfg["prototype_counts"][0]
    specs = part_a_methods(cfg)
    for seed in cfg["seeds"]:
        for spec in specs:
            fit_branch(study, seed, k, spec)
    _choose(study, specs[2:], k, "behavior_choice")
    return _validation_table(study, specs, k)


def part_b_methods(study):
    chosen = read_choice(study, "behavior_choice")
    return [method("trial_only", trial=True),
            method("behavior_trial", trial=True, behavior=chosen["behavior_fraction"])]


def run_part_b(study):
    cfg, specs = study["config"], part_b_methods(study)
    k = cfg["prototype_counts"][0]
    for seed in cfg["seeds"]:
        for spec in specs:
            fit_branch(study, seed, k, spec)
    candidates = part_a_methods(cfg)[1:] + specs
    _choose(study, candidates, k, "movement_choice")
    return _validation_table(study, candidates, k)


def part_c_methods(study):
    chosen = read_choice(study, "movement_choice")
    result = []
    for weight in study["config"]["regret_weights"]:
        suffix = str(weight).replace(".", "p")
        result += [method(f"static_regret_{suffix}", moving=False, regret=weight),
                   {**chosen, "name": f"moving_regret_{suffix}", "regret_weight": weight}]
    return result


def run_part_c(study):
    cfg, specs = study["config"], part_c_methods(study)
    for seed in cfg["seeds"]:
        for spec in specs:
            fit_branch(study, seed, cfg["prototype_counts"][0], spec)
    return _validation_table(study, specs, cfg["prototype_counts"][0])


def run_part_d(study):
    cfg = study["config"]
    specs = [method("static", moving=False), read_choice(study, "movement_choice")]
    for seed in cfg["seeds"]:
        for spec in specs:
            fit_branch(study, seed, cfg["prototype_counts"][1], spec)
    return pd.concat([_validation_table(study, specs, k) for k in cfg["prototype_counts"]], ignore_index=True)


def comparison_pairs(study):
    cfg = study["config"]
    small, large = cfg["prototype_counts"]
    pairs = [(small, spec, method("static", moving=False)) for spec in part_a_methods(cfg)[1:] + part_b_methods(study)]
    penalties = part_c_methods(study)
    pairs += [(small, penalties[i+1], penalties[i]) for i in range(0, len(penalties), 2)]
    pairs += [(large, read_choice(study, "movement_choice"), method("static", moving=False))]
    return pairs


def lock_selector_pair(study):
    rows = []
    for k, moving, static in comparison_pairs(study):
        data = _validation_table(study, [moving, static], k)
        table = data.pivot(index="seed", columns="model", values="validation_cvar50")
        gap = table[moving["name"]] - table[static["name"]]
        rows.append(dict(k=k, moving=moving, static=static, median_gap=float(gap.median())))
    chosen = sorted(rows, key=lambda x: (-x["median_gap"], x["k"], x["moving"]["name"]))[0]
    v9._guard_json(chosen, study["root"] / "selector_pair.json", "V13 selector pair")
    return chosen


def paired_interval(moving, static, alpha, repeats, rng):
    moving, static = np.asarray(moving), np.asarray(static)
    if len(moving) != len(static):
        raise ValueError("Paired inference needs aligned trajectories.")
    estimates = []
    for _ in range(repeats):
        idx = rng.integers(0, len(moving), len(moving))
        estimates.append(cvar(moving[idx], alpha) - cvar(static[idx], alpha))
    return np.quantile(estimates, [0.025, 0.975]).tolist()


def _audit(study, fitted, data):
    agent = fitted["gym"].agent
    if not hasattr(agent, "prototypes"):
        return {}
    cfg = study["config"]
    path_usage, outcomes, assignments, features = [], [], [], []
    error, simplex_error, min_weight = 0.0, 0.0, 1.0
    with torch.no_grad():
        for start in range(0, len(data["market"]["hedges"]), cfg["audit_batch_size"]):
            result = fitted["gym"](v9._slice_nested(data, slice(start, start+cfg["audit_batch_size"])),
                                   training=False, return_paths=True)
            weights = result["prototype_weights"]
            error = max(error, float((weights @ agent.prototype_actions - result["actions"]).abs().max()))
            simplex_error = max(simplex_error, float((weights.sum(-1)-1).abs().max()))
            min_weight = min(min_weight, float(weights.min()))
            path_usage.append(weights.mean(1).numpy())
            outcomes.append(result["gains"].numpy())
            assignments.append(weights.argmax(-1).numpy().reshape(-1))
            features.append(result["agent_features"].numpy().reshape(-1, agent.input_dim))
    use = np.concatenate(path_usage)
    outcome = np.concatenate(outcomes)
    avg = use.mean(0)
    tail = use[np.argsort(outcome)[:max(1, int(np.ceil(0.05*len(outcome))))]].mean(0)
    with open(fitted["config"]["model"]["prototype_path"], "rb") as handle:
        payload = pickle.load(handle)
    p = agent.prototypes.detach().numpy()
    nearest = NearestNeighbors(n_neighbors=1).fit(payload["feature_bank"]).kneighbors(p)[0][:, 0]
    drift = (agent.prototypes-agent.initial_prototypes).detach().norm(dim=1).numpy()
    from sklearn.metrics import adjusted_mutual_info_score
    x, clusters = np.concatenate(features), np.concatenate(assignments)
    specialization = [adjusted_mutual_info_score(v9._quantile_bins(x[:, j]), clusters) for j in range(x.shape[1])]
    action_bank = agent.prototype_actions.numpy()
    action_spread = float(np.sqrt(np.sum(avg[:, None] * (action_bank - avg @ action_bank)**2)))
    return dict(reconstruction_error=error, simplex_error=simplex_error, min_weight=min_weight,
                nearest_state_mean=float(nearest.mean()), nearest_state_max=float(nearest.max()),
                drift_mean=float(drift.mean()), drift_max=float(drift.max()), moved_prototypes=int((drift>1e-8).sum()),
                effective_usage=float(1/np.square(avg).sum()), effective_tail_usage=float(1/np.square(tail).sum()),
                max_usage=float(avg.max()), active_usage=int((avg>1/len(avg)/100).sum()),
                state_specialization_ami=float(np.mean(specialization)), reference_action_spread=action_spread,
                audit_pass=bool(error<1e-5 and simplex_error<1e-5 and min_weight>=0 and
                                nearest.max()<=cfg["trust_radius"]+1e-5))


def evaluate_model(study, path, seed, scenario="stochastic_volatility"):
    cfg = study["config"]
    output = path / "development_evaluation"
    output.mkdir(exist_ok=True)
    if (output / "metrics.json").exists():
        saved = json.loads((output / "metrics.json").read_text())
        if saved["state_sha"] != digest_file(path / "gym_state.pt"):
            raise ValueError("Evaluation checkpoint mismatch.")
        return saved
    started = time.perf_counter()
    fitted = load_fit(path)
    world = SimpleWorld_Spot_ATM(v9._evaluation_world(scenario, seed_for(seed, 4), cfg["evaluation_samples"]))
    result = v9.evaluate_gym_in_batches(fitted["gym"], torchCast(world.torch_data), batch_size=cfg["eval_batch_size"])
    values = result["gains"].numpy()
    if not np.isfinite(values).all():
        raise FloatingPointError("Nonfinite test gains")
    metrics = v9.v9_result_metrics(result, world.data.market)
    atomic_torch(values, output / "gains.pt")
    del result, world
    audit_world = SimpleWorld_Spot_ATM(v9._evaluation_world(scenario, seed_for(seed, 5), cfg["audit_samples"]))
    audit = _audit(study, fitted, torchCast(audit_world.torch_data))
    metadata = json.loads((path / "metadata.json").read_text())
    saved = {**metrics, **audit, "seed": seed, "model": path.name,
             "k": metadata["prototype_count"], "state_sha": metadata["state_sha256"],
             "selected_epoch": metadata["selected_epoch"], "training_seconds": metadata["training_seconds"],
             "evaluation_seconds": time.perf_counter()-started}
    v9._write_json_atomic(saved, output / "metrics.json")
    return saved


def evaluate_v13(study):
    _guard_code(study)
    lock_selector_pair(study)  # Lock using validation BEFORE opening development evaluation.
    cfg = study["config"]
    metrics, effects = [], []
    paths = {}
    for seed in cfg["seeds"]:
        root = _seed_root(study, seed)
        for k, moving, static in comparison_pairs(study):
            for spec in (moving, static):
                path = root / f"k{k}" / spec["name"]
                paths[str(path)] = (path, seed)
        paths[str(root / "vanilla")] = (root / "vanilla", seed)
        for k in cfg["prototype_counts"]:
            path = root / f"k{k}" / "base"
            paths[str(path)] = (path, seed)
    for path, seed in paths.values():
        print(f"Evaluating {path.relative_to(study['root'])}", flush=True)
        metrics.append(evaluate_model(study, path, seed))
        gc.collect()
    for seed in cfg["seeds"]:
        root = _seed_root(study, seed)
        for k, moving, static in comparison_pairs(study):
            m = load_torch(root / f"k{k}" / moving["name"] / "development_evaluation" / "gains.pt")
            s = load_torch(root / f"k{k}" / static["name"] / "development_evaluation" / "gains.pt")
            row = dict(seed=seed, k=k, moving=moving["name"], static=static["name"], mean_gap=float(np.mean(m)-np.mean(s)))
            for alpha, label in ((0.5, "cvar50"), (0.05, "cvar05")):
                low, high = paired_interval(m, s, alpha, cfg["bootstrap_repeats"], np.random.default_rng(seed_for(seed, 6)))
                row.update({f"{label}_gap": cvar(m, alpha)-cvar(s, alpha), f"{label}_path_ci_low": low,
                            f"{label}_path_ci_high": high})
            effects.append(row)
    metrics, effects = pd.DataFrame(metrics), pd.DataFrame(effects)
    summary = effects.groupby(["k", "moving", "static"]).agg(
        seeds=("seed", "nunique"), cvar50_mean_gap=("cvar50_gap", "mean"),
        cvar50_median_gap=("cvar50_gap", "median"), worst_seed_gap=("cvar50_gap", "min"),
        seed_wins=("cvar50_gap", lambda x: int((x>0).sum())), cvar05_mean_gap=("cvar05_gap", "mean")).reset_index()
    for name, frame in (("metrics", metrics), ("paired_seed_effects", effects), ("summary", summary)):
        v9._atomic_csv(frame, study["root"] / f"{name}.csv")
    return dict(metrics=metrics, effects=effects, summary=summary)


def v13_progress(study):
    complete, running = [], []
    for request in study["root"].glob("*/seed_*/*/request.json"):
        running.append(request.parent)
    for request in study["root"].glob("*/seed_*/k*/*/request.json"):
        running.append(request.parent)
    for path in running:
        if (path / "metadata.json").exists():
            row = json.loads((path / "metadata.json").read_text())
            complete.append(dict(path=str(path.relative_to(study["root"])), kind=row["fit_kind"],
                                 k=row["prototype_count"], hours=row["training_seconds"]/3600))
    return dict(completed_fits=len(complete), planned_main_fits=int(v13_workload(study["config"]).fits.sum()),
                in_progress=[str(p.relative_to(study["root"])) for p in running if not (p/"metadata.json").exists()],
                completed=pd.DataFrame(complete))


def run_black_scholes_transfer(study):
    chosen = read_choice(study, "selector_pair")
    cfg, k = study["config"], study["config"]["prototype_counts"][0]
    rows = []
    for seed in cfg["seeds"]:
        for spec in (chosen["static"], chosen["moving"]):
            path = fit_branch(study, seed, k, spec, scenario="black_scholes")
            rows.append(evaluate_model(study, path, seed, scenario="black_scholes"))
    frame = pd.DataFrame(rows)
    v9._atomic_csv(frame, study["root"] / "black_scholes_transfer.csv")
    return frame
