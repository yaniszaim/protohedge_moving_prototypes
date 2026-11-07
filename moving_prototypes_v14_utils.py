"""V14 five-stage development study; completed V1-V13 sources are unchanged."""
import copy
import fcntl
import gc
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
from deephedging import moving_prototypes_v13_utils as v13
from deephedging.base_torch import torchCast
from deephedging.moving_prototypes_v14_training import V14Training, seed_for
from deephedging.moving_prototypes_v13_training import atomic_torch, load_torch, gains, cvar
from deephedging.prototype_extraction_torch import build_prototype_payload, save_prototype_payload
from deephedging.run_train_torch import _merged_config, build_experiment_components
from deephedging.world_torch import SimpleWorld_Spot_ATM

ROOT = Path(__file__).resolve().parent
_LOCKS = {}
CODE_FILES = list(dict.fromkeys(v13.CODE_FILES + [
    "moving_prototypes_v14_utils.py", "moving_prototypes_v14_training.py",
    "moving_prototypes_v14_selector.py", "moving_prototypes_v14_reporting.py",
    "moving_prototypes_v14_runtime.py", "features_torch.py", "model_base_torch.py",
    "config_torch.py", "deephedging/__init__.py",
]))
digest_file = v13.digest_file
paired_interval = v13.paired_interval
read_choice = v13.read_choice
load_fit = v13.load_fit


def code_hash():
    return v9._json_hash({name: digest_file(ROOT / name) for name in CODE_FILES})


def v14_profile(name="large"):
    cfg = v13.v13_profile("large" if name == "large" else "smoke")
    cfg.update(name=name, seeds=[141003, 141009, 141017, 141029],
               prototype_counts=[50, 100, 150, 250, 350, 500], development_k=100,
               budget_proposals=32, joint_fractions=[.25, 1.0],
               selector_train_contexts=200, selector_calibration_contexts=200,
               selector_test_contexts=200, selector_batch_paths=10000, selector_batches=5,
               selector_paths=50000, selector_family_error=.05,
               selector_threshold_quantiles=[.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.],
               selector_precision_levels=[1, 5])
    if name == "smoke":
        cfg.update(seeds=[149003, 149009, 149017, 149029], prototype_counts=[4, 6, 8, 10, 12, 16],
                   development_k=6, budget_proposals=3, selector_train_contexts=8,
                   selector_calibration_contexts=8, selector_test_contexts=8,
                   selector_batch_paths=32, selector_batches=5, selector_paths=160,
                   selector_feature_paths=16, selector_bootstrap_repeats=10)
    elif name != "large":
        raise ValueError("Use 'large' or 'smoke'.")
    return cfg


def method(name, moving=True, behavior=None, trial=False, joint=None, accept=False):
    return dict(name=name, moving=bool(moving), behavior_fraction=behavior,
                trial_selection=bool(trial), regret_weight=0.,
                joint_fraction=joint, accept_updates=bool(accept))


def part_a_methods(cfg):
    return [method("static", moving=False), method("moving_reference"),
            method("behavior_tight", behavior=.25),
            method("joint_tight", joint=cfg["joint_fractions"][0]),
            method("joint_loose", joint=cfg["joint_fractions"][1])]


def v14_workload(profile="large", accepted_selected=None):
    cfg = v14_profile(profile) if isinstance(profile, str) else profile
    n, sizes = len(cfg["seeds"]), len(cfg["prototype_counts"])
    return pd.DataFrame([
        ("Vanilla sources", n, n), ("Static bases, all sizes", sizes*n, sizes*n),
        ("A: five continuation arms", 5*n, 5*n), ("B: three additional arms", 3*n, 3*n),
        ("C: remaining-size continuations", (sizes-1)*3*n, (sizes-1)*4*n),
    ], columns=["work", "minimum_fits", "maximum_fits"])


def create_v14_study(profile="large", output_root=None):
    cfg = v14_profile(profile) if isinstance(profile, str) else copy.deepcopy(profile)
    if len(cfg["seeds"]) != 4 or len(set(cfg["seeds"])) != 4:
        raise ValueError("V14 requires four distinct seeds.")
    if len(cfg["prototype_counts"]) != 6 or len(set(cfg["prototype_counts"])) != 6:
        raise ValueError("V14 requires six distinct prototype counts.")
    if cfg["development_k"] not in cfg["prototype_counts"]:
        raise ValueError("Development K must appear in the size sweep.")
    if cfg["selector_batches"] != 5 or cfg["selector_precision_levels"] != [1, 5]:
        raise ValueError("Precision comparison uses the first batch versus all five.")
    if cfg["selector_paths"] != cfg["selector_batch_paths"] * cfg["selector_batches"]:
        raise ValueError("Context label path budget is inconsistent.")
    if len(cfg["joint_fractions"]) != 2:
        raise ValueError("Two prespecified behavior budgets are required.")
    protocol = dict(schema="moving_protohedge.v14.development.v1", profile=cfg,
                    code_sha256=code_hash(), primary="paired CVaR50 against matched static",
                    confirmatory=False, certified_risk_guarantee=False,
                    selection="validation median gap, worst seed gap, runtime, name",
                    selector_transfer="leave-one-policy-pair-out predictor; pair-specific calibration",
                    context_risk="P(authorize AND population CVaR50 disadvantage > tolerance)",
                    risk_testing="finite family, conservative estimated-label sensitivity; NOT certified true CVaR",
                    accepted_update="transaction per accumulation block; full then half; restore moments on rejection",
                    gradient_scaling="training-only nonpersistent scales verified after base checkpoint clone")
    fingerprint = v9._json_hash(protocol)
    root = (Path(output_root) if output_root else ROOT/".deephedging_real_runs"/"moving_prototypes_v14"/cfg["name"]/fingerprint[:12]).resolve()
    if "moving_prototypes_v13" in root.parts:
        raise ValueError("V14 must never write into V13 artifacts.")
    root.mkdir(parents=True, exist_ok=True)
    if str(root) not in _LOCKS:
        handle = open(root / "study.lock", "a+")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.close()
            raise RuntimeError("Another kernel/process is using this V14 study root.") from None
        _LOCKS[str(root)] = handle
    v9._guard_json(protocol, root/"protocol.json", "V14 protocol")
    torch.set_num_threads(cfg["threads"])
    return dict(root=root, config=cfg, fingerprint=fingerprint, protocol=protocol)


def _guard_code(study):
    if code_hash() != study["protocol"]["code_sha256"]:
        raise RuntimeError("Code changed after setup. Restart and use a new fingerprinted study.")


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
    training = v9._training_config(seed_for(seed, 10), epochs, batch, selection_min_epoch=0,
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
                   prototypes_sha=None if proto is None else digest_file(proto),
                   controls_sha=None if controls is None else v9._json_hash({
                       "active": np.asarray(controls["active"]).tolist(), "scales": controls["scales"],
                       "bank": controls["bank"].tolist()}))
    request_hash = v9._json_hash(request)
    v9._guard_json(request, path / "request.json", "V14 fit request")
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
        if controls is not None and spec["moving"]:
            expected_scales = torch.as_tensor(controls["scales"], dtype=components["gym"].agent.prototypes.dtype)
            if not torch.equal(components["gym"].agent.prototype_gradient_scales, expected_scales):
                raise RuntimeError("Loading the base changed training-only gradient scales.")
        if spec["regret_weight"]:
            reference = copy.deepcopy(components["gym"])
            reference.eval()
            for parameter in reference.parameters():
                parameter.requires_grad_(False)
    print(f"Training V14: {path.relative_to(study['root'])}", flush=True)
    runner = V14Training(components, _options(study, config, spec), path, request_hash,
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
                                          feature_names=v9.V9_FEATURES, random_state=seed_for(seed, 11), max_points=None)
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



def _validation_table(study, specs, k):
    return v13._validation_table(study, specs, k)


def _rank(study, candidates, k, name):
    """candidates is a list of (moving, matched_static), validation only."""
    records = []
    for moving, static in candidates:
        table = _validation_table(study, [moving, static], k)
        m = table[table.model.eq(moving["name"])].set_index("seed")
        s = table[table.model.eq(static["name"])].set_index("seed")
        if len(m) != 4 or set(m.index) != set(study["config"]["seeds"]) or set(m.index) != set(s.index):
            raise RuntimeError("Selection requires all four matched seeds.")
        delta = m.validation_cvar50 - s.validation_cvar50
        records.append(dict(model=moving["name"], static=static["name"], k=k,
                            median_gap=float(delta.median()), worst_gap=float(delta.min()),
                            mean_gap=float(delta.mean()), training_seconds=float(m.training_seconds.sum())))
    ranking = pd.DataFrame(records).sort_values(
        ["median_gap", "worst_gap", "training_seconds", "model"], ascending=[False, False, True, True])
    winner = next((m, s) for m, s in candidates if m["name"] == ranking.iloc[0].model)
    choice = dict(moving=winner[0], static=winner[1], k=int(k), selection_partition="validation_only")
    v9._guard_json(choice, study["root"]/f"{name}.json", "V14 validation choice")
    v9._atomic_csv(ranking, study["root"]/f"{name}_ranking.csv")
    return choice


def run_part_a(study):
    _guard_code(study)
    cfg = study["config"]
    specs, k = part_a_methods(cfg), cfg["development_k"]
    for seed in cfg["seeds"]:
        for spec in specs:
            fit_branch(study, seed, k, spec)
    _rank(study, [(s, specs[0]) for s in specs[3:]], k, "behavior_choice")
    return _validation_table(study, specs, k)


def part_b_methods(study):
    chosen = read_choice(study, "behavior_choice")["moving"]
    return [method("legacy_cap_trial", behavior=.25, trial=True),
            method("accepted_static", moving=False, accept=True),
            method("accepted_moving", joint=chosen["joint_fraction"], accept=True)]


def run_part_b(study):
    _guard_code(study)
    cfg, specs = study["config"], part_b_methods(study)
    for seed in cfg["seeds"]:
        for spec in specs:
            fit_branch(study, seed, cfg["development_k"], spec)
    chosen = read_choice(study, "behavior_choice")["moving"]
    _rank(study, [(chosen, method("static", moving=False)), (specs[2], specs[1])],
          cfg["development_k"], "movement_choice")
    return _validation_table(study, specs, cfg["development_k"])


def size_methods(study):
    choice = read_choice(study, "movement_choice")
    specs = [method("static", moving=False), method("moving_reference"),
             choice["moving"], choice["static"]]
    return list({s["name"]: s for s in specs}.values())


def run_part_c(study):
    _guard_code(study)
    cfg, specs = study["config"], size_methods(study)
    tables = []
    for k in cfg["prototype_counts"]:
        for seed in cfg["seeds"]:
            for spec in specs:
                fit_branch(study, seed, k, spec)
        tables.append(_validation_table(study, specs, k))
    lock_selector_pair(study)
    return pd.concat(tables, ignore_index=True)


def lock_selector_pair(study):
    choice = read_choice(study, "movement_choice")
    records = []
    for k in study["config"]["prototype_counts"]:
        table = _validation_table(study, [choice["moving"], choice["static"]], k)
        m = table[table.model.eq(choice["moving"]["name"])].set_index("seed")
        s = table[table.model.eq(choice["static"]["name"])].set_index("seed")
        gap = m.validation_cvar50 - s.validation_cvar50
        records.append(dict(k=k, median_gap=gap.median(), worst_gap=gap.min(),
                            absolute_validation=m.validation_cvar50.mean()))
    ranking = pd.DataFrame(records).sort_values(
        ["median_gap", "worst_gap", "absolute_validation", "k"], ascending=[False, False, False, True])
    pair = {**choice, "k": int(ranking.iloc[0].k)}
    v9._guard_json(pair, study["root"]/"selector_pair.json", "V14 selector pair")
    v9._atomic_csv(ranking, study["root"]/"selector_pair_ranking.csv")
    return pair


def comparison_pairs(study):
    cfg = study["config"]
    normal = method("static", moving=False)
    pairs = [(cfg["development_k"], s, normal) for s in part_a_methods(cfg)[1:]]
    old, accepted_static, accepted_moving = part_b_methods(study)
    pairs += [(cfg["development_k"], old, normal),
              (cfg["development_k"], accepted_moving, accepted_static),
              (cfg["development_k"], accepted_moving, normal),
              (cfg["development_k"], accepted_static, normal)]
    chosen = read_choice(study, "movement_choice")
    for k in cfg["prototype_counts"]:
        pairs.extend([(k, method("moving_reference"), normal), (k, chosen["moving"], chosen["static"])])
        if chosen["static"]["name"] != "static":
            pairs.extend([(k, chosen["moving"], normal), (k, chosen["static"], normal)])
    return list({(k, m["name"], s["name"]): (k, m, s) for k, m, s in pairs}.values())


def evaluate_v14(study):
    _guard_code(study)
    lock_selector_pair(study)
    cfg = study["config"]
    paths, metrics, effects = {}, [], []
    for seed in cfg["seeds"]:
        root = _seed_root(study, seed)
        paths[str(root/"vanilla")] = (root/"vanilla", seed)
        for k in cfg["prototype_counts"]:
            paths[str(root/f"k{k}"/"base")] = (root/f"k{k}"/"base", seed)
        for k, moving, static in comparison_pairs(study):
            for spec in (moving, static):
                path = root/f"k{k}"/spec["name"]
                paths[str(path)] = (path, seed)
    for path, seed in paths.values():
        print(f"Evaluating {path.relative_to(study['root'])}", flush=True)
        row = evaluate_model(study, path, seed)
        metadata = json.loads((path/"metadata.json").read_text())
        row.update(validation_cvar50=metadata["validation_cvar50"],
                   training_cvar50=(metadata["selected_training_metrics"] or {}).get("cvar50", np.nan),
                   selected_accepted_movement_steps=metadata["selected_accepted_movement_steps"])
        metrics.append(row)
        gc.collect()
    for seed in cfg["seeds"]:
        root = _seed_root(study, seed)
        for k, moving, static in comparison_pairs(study):
            out = root/f"k{k}"/moving["name"]/"development_evaluation"/f"paired_with_{static['name']}.json"
            if out.exists():
                effects.append(json.loads(out.read_text()))
                continue
            m = load_torch(root/f"k{k}"/moving["name"]/"development_evaluation"/"gains.pt")
            s = load_torch(root/f"k{k}"/static["name"]/"development_evaluation"/"gains.pt")
            row = dict(seed=seed, k=k, moving=moving["name"], static=static["name"], mean_gap=float(np.mean(m)-np.mean(s)))
            for alpha, label in ((.5, "cvar50"), (.05, "cvar05")):
                low, high = paired_interval(m, s, alpha, cfg["bootstrap_repeats"], np.random.default_rng(seed_for(seed, 6)))
                row.update({f"{label}_gap": cvar(m, alpha)-cvar(s, alpha),
                            f"{label}_path_ci_low": low, f"{label}_path_ci_high": high})
            v9._write_json_atomic(row, out)
            effects.append(row)
    metrics, effects = pd.DataFrame(metrics), pd.DataFrame(effects)
    summary = effects.groupby(["k", "moving", "static"]).agg(
        seeds=("seed", "nunique"), cvar50_mean_gap=("cvar50_gap", "mean"),
        cvar50_median_gap=("cvar50_gap", "median"), worst_seed_gap=("cvar50_gap", "min"),
        seed_wins=("cvar50_gap", lambda x: int((x > 0).sum())),
        cvar05_mean_gap=("cvar05_gap", "mean")).reset_index()
    for name, frame in (("metrics", metrics), ("paired_seed_effects", effects), ("summary", summary)):
        v9._atomic_csv(frame, study["root"]/f"{name}.csv")
    return dict(metrics=metrics, effects=effects, summary=summary)


def v14_progress(study):
    rows = []
    for path in study["root"].glob("stochastic_volatility/seed_*/**/request.json"):
        directory = path.parent
        metadata = directory/"metadata.json"
        resume = directory/"resume.pt"
        row = dict(path=str(directory.relative_to(study["root"])), complete=metadata.exists())
        if metadata.exists():
            saved = json.loads(metadata.read_text())
            row.update(epochs=saved["completed_epochs"], hours=saved["training_seconds"]/3600)
        elif resume.exists():
            saved = load_torch(resume)
            row.update(epochs=saved["next_epoch"], hours=saved["elapsed"]/3600)
        rows.append(row)
    frame = pd.DataFrame(rows)
    plan = v14_workload(study["config"])
    choice = study["root"]/"movement_choice.json"
    exact = int(plan.maximum_fits.sum() if choice.exists() and read_choice(study, "movement_choice")["moving"]["accept_updates"]
                else plan.minimum_fits.sum())
    contexts = len(list((study["root"]/"selector").glob("seed_*/*/context_*/context.json")))
    return dict(completed_fits=sum(r["complete"] for r in rows),
                planned_fits=exact if choice.exists() else [int(plan.minimum_fits.sum()), int(plan.maximum_fits.sum())],
                completed_contexts=contexts,
                planned_contexts=len(study["config"]["seeds"])*sum(study["config"][f"selector_{s}_contexts"] for s in ("train", "calibration", "test")),
                fits=frame)
