"""V14 cross-pair deployment experiments, with explicit Monte Carlo caveats.

Risk testing below concerns conservative SIMULATED labels. It is not a theorem
about population CVaR, arbitrary shifts, or conditional risk among authorizations.
"""

import gc
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from deephedging import moving_prototypes_v9_utils as v9
from deephedging.base_torch import torchCast
from deephedging.moving_prototypes_v13_selector import (
    FEATURES as V13_FEATURES, _context_shifts, conformal_upper_residual, inception_features,
)
from deephedging.moving_prototypes_v13_training import atomic_torch, cvar, gains, load_torch
from deephedging.moving_prototypes_v14_training import seed_for
from deephedging.moving_prototypes_v14_utils import (
    _guard_code, _seed_root, digest_file, load_fit, paired_interval, read_choice,
)
from deephedging.world_torch import SimpleWorld_Spot_ATM


MARKET_FEATURES = V13_FEATURES[:6]
FEATURES = V13_FEATURES + ["candidate_drift_mean"]
MODEL_NAMES = ["volatility_only", "market_ridge", "prototype_ridge", "prototype_tree", "disagreement_only"]


def risk_upper(events, count, error=.05):
    if count <= 0 or events == count:
        return 1.
    return float(beta.ppf(1-error, events+1, count-events))


def select_risk_threshold(cal_scores, conservative_harm, thresholds, target, family_error):
    """Simultaneous binomial bounds for a fixed finite family of score cutoffs.

    The caller allocates family_error across predictors and precision levels.
    Ambiguous Monte Carlo labels count as harmful here. No true-CVaR claim.
    """
    thresholds = np.unique(np.asarray(thresholds, dtype=float))
    records = []
    for threshold in thresholds:
        authorized = np.asarray(cal_scores) <= threshold
        events = int(np.sum(authorized & np.asarray(conservative_harm, dtype=bool)))
        upper = risk_upper(events, len(authorized), family_error / len(thresholds))
        records.append(dict(threshold=threshold, calibration_authorization=float(authorized.mean()),
                            calibration_events=events, simultaneous_estimated_label_risk_upper=upper,
                            eligible=upper <= target))
    eligible = [row for row in records if row["eligible"]]
    chosen = max(eligible, key=lambda row: (row["calibration_authorization"], row["threshold"])) if eligible else None
    return (-np.inf if chosen is None else chosen["threshold"]), records


def context_labels(moving_batches, static_batches, repeats, seed, precision):
    moving = np.concatenate(moving_batches[:precision])
    static = np.concatenate(static_batches[:precision])
    low, high = paired_interval(moving, static, .5, repeats, np.random.default_rng(seed))
    gap = cvar(moving) - cvar(static)
    return {f"disadvantage_b{precision}": -gap, f"mc_low_b{precision}": -high,
            f"mc_high_b{precision}": -low, f"moving_cvar50_b{precision}": cvar(moving),
            f"static_cvar50_b{precision}": cvar(static)}


def generate_contexts(study):
    _guard_code(study)
    cfg, pair = study["config"], read_choice(study, "selector_pair")
    rows = []
    for seed in cfg["seeds"]:
        root = study["root"]/"selector"/f"seed_{seed}"
        root.mkdir(parents=True, exist_ok=True)
        base = _seed_root(study, seed)/f"k{pair['k']}"
        mpath, spath = base/pair["moving"]["name"], base/pair["static"]["name"]
        contract = dict(study=study["fingerprint"], pair=pair, features=FEATURES,
                        moving_sha=digest_file(mpath/"gym_state.pt"), static_sha=digest_file(spath/"gym_state.pt"))
        v9._guard_json(contract, root/"contract.json", "V14 context generation")
        moving, static = load_fit(mpath)["gym"], load_fit(spath)["gym"]
        displacement = (moving.agent.prototypes-moving.agent.initial_prototypes).detach().norm(dim=1)
        drift = float(displacement.mean())
        retained_movement = bool(displacement.max() > 1e-8)
        for split, partition in (("train", 40), ("calibration", 41), ("test", 42)):
            count = cfg[f"selector_{split}_contexts"]
            for index in range(count):
                path = root/split/f"context_{index:04d}"
                path.mkdir(parents=True, exist_ok=True)
                metadata = path/"context.json"
                if metadata.exists():
                    saved = json.loads(metadata.read_text())
                    if saved["contract_sha"] != v9._json_hash(contract):
                        raise ValueError("Context contract changed")
                    for name, digest in saved["batch_sha256"].items():
                        if digest_file(path/name) != digest:
                            raise ValueError("Context outcome cache is corrupted")
                    rows.append(saved)
                    continue
                started = time.perf_counter()
                context_seed = seed_for(seed, partition, index)
                shifts = _context_shifts(np.random.default_rng(context_seed))
                inception = SimpleWorld_Spot_ATM(v9._evaluation_world(
                    "stochastic_volatility", seed_for(context_seed, 45), cfg["selector_feature_paths"], shifts))
                features = inception_features(static, moving, inception, shifts)
                features["candidate_drift_mean"] = drift
                del inception
                mvalues, svalues, hashes = [], [], {}
                for batch_index in range(cfg["selector_batches"]):
                    batch_path = path/f"batch_{batch_index}.pt"
                    batch_request = dict(contract_sha=v9._json_hash(contract), context_seed=context_seed,
                                         batch_index=batch_index, samples=cfg["selector_batch_paths"])
                    marker = path/f"batch_{batch_index}.json"
                    if marker.exists():
                        record = json.loads(marker.read_text())
                        if record["request"] != batch_request or record["sha256"] != digest_file(batch_path):
                            raise ValueError("Mismatched context batch")
                        values = load_torch(batch_path)
                    else:
                        world = SimpleWorld_Spot_ATM(v9._evaluation_world(
                            "stochastic_volatility", seed_for(context_seed, 46, batch_index), cfg["selector_batch_paths"], shifts))
                        data = torchCast(world.torch_data)
                        values = dict(moving=gains(moving, data, cfg["eval_batch_size"]).numpy(),
                                      static=gains(static, data, cfg["eval_batch_size"]).numpy())
                        atomic_torch(values, batch_path)
                        v9._write_json_atomic(dict(request=batch_request, sha256=digest_file(batch_path)), marker)
                        del data, world
                    mvalues.append(values["moving"])
                    svalues.append(values["static"])
                    hashes[batch_path.name] = digest_file(batch_path)
                labels = {}
                for precision in cfg["selector_precision_levels"]:
                    labels.update(context_labels(mvalues, svalues, cfg["selector_bootstrap_repeats"],
                                  seed_for(context_seed, 47, precision), precision))
                row = dict(seed=seed, split=split, context=index, context_seed=context_seed,
                           context_id=f"{seed}:{split}:{index}", **features, **labels,
                           retained_movement=retained_movement, path=str(path),
                           contract_sha=v9._json_hash(contract), batch_sha256=hashes,
                           elapsed_seconds=time.perf_counter()-started)
                v9._write_json_atomic(shifts, path/"simulator_parameters_NOT_predictor_inputs.json")
                v9._write_json_atomic(row, metadata)
                rows.append(row)
                if index % 10 == 0 or index + 1 == count:
                    print(f"V14 contexts seed {seed}, {split}: {index+1}/{count}; "
                          f"{row['elapsed_seconds']:.1f}s/context (five paired batches)", flush=True)
        del moving, static
        gc.collect()
    frame = pd.DataFrame(rows)
    if frame.context_id.duplicated().any():
        raise ValueError("Duplicate context IDs")
    v9._atomic_csv(frame.drop(columns=["batch_sha256"]), study["root"]/"selector_contexts.csv")
    return frame


def split_fold(table, held_seed):
    train = table[table.split.eq("train") & ~table.seed.eq(held_seed)]
    calibration = table[table.split.eq("calibration") & table.seed.eq(held_seed)]
    test = table[table.split.eq("test") & table.seed.eq(held_seed)]
    if train.seed.nunique() != 3 or not len(calibration) or not len(test):
        raise ValueError("Each fold requires three fitting pairs and a separate calibration/test pair")
    if any(set(a.context_id) & set(b.context_id) for a, b in ((train, calibration), (train, test), (calibration, test))):
        raise ValueError("Selector split leakage")
    return train, calibration, test


def fit_predictors(train, calibration, test, precision):
    columns = {"volatility_only": [FEATURES[0]], "market_ridge": MARKET_FEATURES,
               "prototype_ridge": FEATURES, "prototype_tree": FEATURES,
               "disagreement_only": ["initial_action_disagreement"]}
    predictions = {}
    for name, features in columns.items():
        if name == "prototype_tree":
            estimator = DecisionTreeRegressor(max_depth=2, min_samples_leaf=max(3, len(train)//10), random_state=14)
        else:
            estimator = make_pipeline(StandardScaler(), Ridge(alpha=1.))
        estimator.fit(train[features], train[f"disadvantage_b{precision}"])
        predictions[name] = tuple(estimator.predict(part[features]) for part in (train, calibration, test))
    return predictions


def load_test_outcomes(test, precision):
    moving, static = [], []
    for row in test.itertuples():
        values = [load_torch(f"{row.path}/batch_{i}.pt") for i in range(precision)]
        moving.append(np.concatenate([v["moving"] for v in values]))
        static.append(np.concatenate([v["static"] for v in values]))
    return np.stack(moving), np.stack(static)


def analyze_selectors(study, table, precision, include_grid):
    cfg, pair = study["config"], read_choice(study, "selector_pair")
    label, lo, hi = f"disadvantage_b{precision}", f"mc_low_b{precision}", f"mc_high_b{precision}"
    results, predictions, diagnostics, calibration_grid = [], [], [], []
    for held_seed in cfg["seeds"]:
        train, calibration, test = split_fold(table, held_seed)
        scores = fit_predictors(train, calibration, test, precision)
        base = _seed_root(study, held_seed)/f"k{pair['k']}"
        val_m = json.loads((base/pair["moving"]["name"]/"metadata.json").read_text())["validation_cvar50"]
        val_s = json.loads((base/pair["static"]["name"]/"metadata.json").read_text())["validation_cvar50"]
        rules = {"always_static": np.zeros(len(test), bool), "always_moving": np.ones(len(test), bool),
                 "validation_fixed": np.full(len(test), val_m > val_s)}
        prediction = test[["context_id", "seed", "context", "retained_movement", label, lo, hi]].copy()
        for name, (fit_score, cal_score, test_score) in scores.items():
            quantile = conformal_upper_residual(calibration[hi].to_numpy()-cal_score, cfg["selector_alpha"])
            upper = test_score + quantile
            rules[f"{name}_point"] = test_score <= cfg["selector_tolerance"]
            rules[f"{name}_residual"] = upper <= cfg["selector_tolerance"]
            prediction[f"{name}_predicted_disadvantage"] = test_score
            prediction[f"{name}_upper"] = upper
            rank = np.nan
            if np.std(test_score) > 0 and np.std(test[label]) > 0:
                rank = float(spearmanr(test_score, test[label]).statistic)
            diagnostics.append(dict(seed=held_seed, precision_batches=precision, model=name,
                fitting_pairs=sorted(int(x) for x in train.seed.unique()),
                pair_specific_calibration=True, prediction_mae=float(np.mean(abs(test_score-test[label].to_numpy()))),
                rank_correlation=rank, estimated_label_coverage=float(np.mean(test[label].to_numpy() <= upper)),
                mean_upper_margin=float(np.mean(upper-test_score)),
                ambiguous_context_rate=float(np.mean((test[lo] <= 0) & (test[hi] >= 0)))))
            if include_grid:
                thresholds = np.quantile(fit_score, cfg["selector_threshold_quantiles"])
                cutoff, grid = select_risk_threshold(cal_score, calibration[hi].to_numpy() > cfg["selector_tolerance"],
                    thresholds, cfg["selector_alpha"], cfg["selector_family_error"] / (len(MODEL_NAMES)*len(cfg["selector_precision_levels"])))
                rules[f"{name}_risk_grid"] = test_score <= cutoff
                prediction[f"{name}_risk_cutoff"] = cutoff
                calibration_grid.extend(dict(seed=held_seed, model=name, precision_batches=precision, **g) for g in grid)
        mg, sg = load_test_outcomes(test, precision)
        static_cv50, always_cv50 = cvar(sg), cvar(mg)
        static_cv5 = cvar(sg, .05)
        for name, authorize in rules.items():
            harm = test[label].to_numpy() > cfg["selector_tolerance"]
            unsafe = int(np.sum(authorize & harm))
            selected = np.where(authorize[:, None], mg, sg)
            results.append(dict(seed=held_seed, rule=name, precision_batches=precision,
                paths_per_context=cfg["selector_batch_paths"]*precision, test_contexts=len(test),
                candidate_retained_movement=bool(test.retained_movement.iloc[0]),
                authorization_rate=float(authorize.mean()), unsafe_authorization_rate=unsafe/len(test),
                point_label_risk_upper95=risk_upper(unsafe, len(test)),
                conditional_harm_rate=float(harm[authorize].mean()) if authorize.any() else np.nan,
                possibly_harmful_authorization_rate=float(np.mean(authorize & (test[hi].to_numpy() > cfg["selector_tolerance"]))),
                confidently_harmful_authorization_rate=float(np.mean(authorize & (test[lo].to_numpy() > cfg["selector_tolerance"]))),
                pooled_cvar50_gain=cvar(selected)-static_cv50, pooled_cvar05_gain=cvar(selected, .05)-static_cv5,
                always_moving_pooled_cvar50_gain=always_cv50-static_cv50,
                mean_context_gain=float(np.mean(-authorize.astype(float)*test[label].to_numpy())),
                risk_estimand="joint authorization-and-harm, conditional on fitted pair",
                certified_risk_guarantee=False))
            prediction[f"{name}_authorized"] = authorize
        predictions.append(prediction.assign(precision_batches=precision))
        del mg, sg, selected
        gc.collect()
    return dict(results=pd.DataFrame(results), predictions=pd.concat(predictions, ignore_index=True),
                diagnostics=pd.DataFrame(diagnostics), calibration_grid=pd.DataFrame(calibration_grid))


def run_part_d(study):
    table = generate_contexts(study)
    output = analyze_selectors(study, table, precision=1, include_grid=False)
    for name, frame in output.items():
        v9._atomic_csv(frame, study["root"]/f"part_d_{name}.csv")
    return output


def run_part_e(study):
    table = generate_contexts(study)
    outputs = [analyze_selectors(study, table, precision=p, include_grid=True)
               for p in study["config"]["selector_precision_levels"]]
    combined = {name: pd.concat([o[name] for o in outputs], ignore_index=True) for name in outputs[0]}
    for name, frame in combined.items():
        v9._atomic_csv(frame, study["root"]/f"selector_{name}.csv")
    v9._write_json_atomic(dict(certified_risk_guarantee=False,
        reason="Monte Carlo CVaR labels and their bootstrap bounds are not exact population labels; no unbounded-loss theorem is asserted.",
        transfer="Predictor uses three other fitted pairs; calibration uses the held-out pair.",
        primary_rule="prototype_ridge_risk_grid; other rules are development ablations",
        independent_fitted_pairs=4, final_confirmation=False), study["root"]/"selector_validity.json")
    return combined
