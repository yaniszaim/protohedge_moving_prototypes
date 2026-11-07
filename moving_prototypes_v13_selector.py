"""Context-level deployment feasibility, not a certified CVaR safety theorem."""

import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import beta
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from deephedging import moving_prototypes_v9_utils as v9
from deephedging.base_torch import torchCast
from deephedging.moving_prototypes_v13_training import atomic_torch, cvar, gains, load_torch, seed_for
from deephedging.moving_prototypes_v13_utils import (
    _guard_code, _seed_root, digest_file, load_fit, paired_interval, read_choice,
)
from deephedging.world_torch import SimpleWorld_Spot_ATM


FEATURES = ["initial_implied_vol_mean", "initial_implied_vol_std", "initial_quote_mean",
            "spot_cost", "option_price_cost", "option_vega_cost", "routing_concentration",
            "initial_action_disagreement", "distance_to_prototype"]


def conformal_upper_residual(residuals, alpha):
    residuals = np.asarray(residuals, dtype=float)
    rank = int(np.ceil((len(residuals)+1)*(1-alpha)))
    return float(np.sort(residuals)[rank-1]) if rank <= len(residuals) else float("inf")


def _context_shifts(rng):
    ivol = float(rng.uniform(0.12, 0.35))
    cost_scale = float(np.exp(rng.uniform(np.log(0.5), np.log(2.0))))
    return dict(ivol=ivol, rvol=float(ivol*rng.uniform(0.85, 1.15)),
                volvol_ivol=float(rng.uniform(0.2, 0.8)), volvol_rvol=float(rng.uniform(0.2, 0.8)),
                cost_s=0.0002*cost_scale, cost_p=0.0005*cost_scale, cost_v=0.02*cost_scale)


@torch.no_grad()
def inception_features(static, moving, world, shifts):
    """Only initial observable quotes/costs, from independent predeployment cases.

    No realized future volatility, simulator drift, future return, or terminal
    model outcome enters the selector. The whole inception sample is used;
    selecting rows by simulator order would use its future-price sorting.
    """
    data = torchCast(world.torch_data)
    n, _, inst = data["market"]["hedges"].shape
    zero = torch.zeros(n)
    positions = torch.zeros(n, inst)
    x = static._feature_tensor(data, 0, positions, positions, zero, zero)
    actions, weights = static.agent(x, return_weights=True)
    moving_actions = moving.agent(x)
    distances = torch.cdist(static.agent._normalize(x), static.agent.prototypes)
    ivol = np.asarray(world.data.features.per_step.ivol)[:, 0]
    quote = np.asarray(world.data.features.per_step.call_price)[:, 0]
    return dict(initial_implied_vol_mean=float(ivol.mean()), initial_implied_vol_std=float(ivol.std()),
                initial_quote_mean=float(quote.mean()), spot_cost=shifts["cost_s"],
                option_price_cost=shifts["cost_p"], option_vega_cost=shifts["cost_v"],
                routing_concentration=float(weights.square().sum(-1).mean()),
                initial_action_disagreement=float((actions-moving_actions).square().mean().sqrt()),
                distance_to_prototype=float(distances.min(-1).values.mean()))


def _generate_contexts(study, seed, pair):
    cfg = study["config"]
    root = study["root"] / "selector" / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=True)
    base = _seed_root(study, seed) / f"k{pair['k']}"
    mpath, spath = base/pair["moving"]["name"], base/pair["static"]["name"]
    contract = dict(pair=pair, moving_sha=digest_file(mpath/"gym_state.pt"),
                    static_sha=digest_file(spath/"gym_state.pt"), study=study["fingerprint"],
                    features=FEATURES, unit="market context, whole-policy deployment")
    v9._guard_json(contract, root / "contract.json", "V13 context contract")
    moving, static = load_fit(mpath)["gym"], load_fit(spath)["gym"]
    rows = []
    for split, partition in (("train", 40), ("calibration", 41), ("test", 42)):
        count = cfg[f"selector_{split}_contexts"]
        for index in range(count):
            path = root / split / f"context_{index:04d}"
            path.mkdir(parents=True, exist_ok=True)
            if (path/"context.json").exists():
                rows.append(json.loads((path/"context.json").read_text()))
                continue
            started = time.perf_counter()
            context_seed = seed_for(seed, partition, index)
            shifts = _context_shifts(np.random.default_rng(context_seed))
            inception = SimpleWorld_Spot_ATM(v9._evaluation_world(
                "stochastic_volatility", seed_for(context_seed, 45), cfg["selector_feature_paths"], shifts))
            features = inception_features(static, moving, inception, shifts)
            world = SimpleWorld_Spot_ATM(v9._evaluation_world(
                "stochastic_volatility", seed_for(context_seed, 46), cfg["selector_paths"], shifts))
            data = torchCast(world.torch_data)
            mg = gains(moving, data, cfg["eval_batch_size"]).numpy()
            sg = gains(static, data, cfg["eval_batch_size"]).numpy()
            gap = cvar(mg)-cvar(sg)
            low, high = paired_interval(mg, sg, 0.5, cfg["selector_bootstrap_repeats"],
                                       np.random.default_rng(seed_for(context_seed, 47)))
            row = dict(seed=seed, split=split, context=index, context_seed=context_seed, **features,
                       delta_cvar50=gap, disadvantage=-gap, disadvantage_mc_low=-high,
                       disadvantage_mc_high=-low, moving_cvar50=cvar(mg), static_cvar50=cvar(sg),
                       path=str(path), elapsed_seconds=time.perf_counter()-started)
            atomic_torch(dict(moving=mg, static=sg), path/"gains.pt")
            v9._write_json_atomic(shifts, path/"simulator_parameters_NOT_predictor_inputs.json")
            v9._write_json_atomic(row, path/"context.json")
            rows.append(row)
            if index % 10 == 0:
                print(f"Selector seed {seed}, {split}: {index+1}/{count}, "
                      f"{row['elapsed_seconds']:.1f}s/context", flush=True)
    table = pd.DataFrame(rows)
    v9._atomic_csv(table, root/"contexts.csv")
    return table


def _risk_upper(events, n):
    return 1.0 if events == n else float(beta.ppf(0.95, events+1, n-events))


def analyze_contexts(table, cfg):
    train = table[table.split.eq("train")]
    calibration = table[table.split.eq("calibration")]
    test = table[table.split.eq("test")].copy()
    xtrain, xcal, xtest = (part[FEATURES].to_numpy() for part in (train, calibration, test))
    models = {
        "ridge": (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), list(range(len(FEATURES)))),
        "tree": (DecisionTreeRegressor(max_depth=2, min_samples_leaf=max(3, len(train)//10), random_state=13), list(range(len(FEATURES)))),
        "volatility_only": (make_pipeline(StandardScaler(), Ridge(alpha=1.0)), [0]),
    }
    rules = {"always_static": np.zeros(len(test), dtype=bool), "always_moving": np.ones(len(test), dtype=bool)}
    predictions = test[["seed", "context", "delta_cvar50", "disadvantage_mc_low", "disadvantage_mc_high"]].copy()
    diagnostics = []
    for name, (model, cols) in models.items():
        model.fit(xtrain[:, cols], train.disadvantage.to_numpy())
        cal_pred = model.predict(xcal[:, cols])
        prediction = model.predict(xtest[:, cols])
        # Inflation by bootstrap label bounds is conservative in spirit, but
        # not a finite-sample guarantee for true CVaR labels. Report as exploratory.
        residual = calibration.disadvantage_mc_high.to_numpy() - cal_pred
        q = conformal_upper_residual(residual, cfg["selector_alpha"])
        upper = prediction + q
        rules[f"{name}_calibrated"] = upper <= cfg["selector_tolerance"]
        rules[f"{name}_point"] = prediction <= cfg["selector_tolerance"]
        predictions[f"{name}_predicted_disadvantage"] = prediction
        predictions[f"{name}_upper"] = upper
        diagnostics.append(dict(model=name, calibration_residual_quantile=q,
                                test_prediction_mae=float(np.abs(prediction-test.disadvantage.to_numpy()).mean()),
                                estimated_label_coverage=float(np.mean(test.disadvantage.to_numpy()<=upper)),
                                mc_upper_label_coverage=float(np.mean(test.disadvantage_mc_high.to_numpy()<=upper))))
    results = []
    for name, authorized in rules.items():
        selected, static, moving = [], [], []
        for use_moving, row in zip(authorized, test.itertuples()):
            values = load_torch(f"{row.path}/gains.pt")
            selected.append(values["moving"] if use_moving else values["static"])
            static.append(values["static"])
            moving.append(values["moving"])
        harm = test.disadvantage.to_numpy() > cfg["selector_tolerance"]
        unsafe = int(np.sum(authorized & harm))
        results.append(dict(rule=name, seed=int(test.seed.iloc[0]), test_contexts=len(test),
                            authorization_rate=float(authorized.mean()), unsafe_authorization_rate=unsafe/len(test),
                            unsafe_rate_binomial_upper95_for_estimated_labels=_risk_upper(unsafe, len(test)),
                            conditional_harm_rate=float(np.mean(harm[authorized])) if authorized.any() else np.nan,
                            confidently_harmful_authorization_rate=float(np.mean(authorized & (test.disadvantage_mc_low.to_numpy()>cfg["selector_tolerance"]))),
                            possibly_harmful_authorization_rate=float(np.mean(authorized & (test.disadvantage_mc_high.to_numpy()>cfg["selector_tolerance"]))),
                            mean_context_cvar50_gain=float(np.mean(authorized*test.delta_cvar50.to_numpy())),
                            pooled_cvar50_gain=cvar(np.concatenate(selected))-cvar(np.concatenate(static)),
                            pooled_cvar05_gain=cvar(np.concatenate(selected), .05)-cvar(np.concatenate(static), .05),
                            always_moving_pooled_cvar50_gain=cvar(np.concatenate(moving))-cvar(np.concatenate(static)),
                            certified_risk_guarantee=False))
        predictions[f"{name}_authorized"] = authorized
    return pd.DataFrame(results), predictions, pd.DataFrame(diagnostics)


def run_part_e(study):
    _guard_code(study)
    pair = read_choice(study, "selector_pair")
    all_results, all_contexts = [], []
    for seed in study["config"]["seeds"]:
        table = _generate_contexts(study, seed, pair)
        results, predictions, diagnostics = analyze_contexts(table, study["config"])
        root = study["root"] / "selector" / f"seed_{seed}"
        for name, frame in (("results", results), ("predictions", predictions), ("diagnostics", diagnostics)):
            v9._atomic_csv(frame, root/f"{name}.csv")
        all_contexts.append(table)
        all_results.append(results)
    results, contexts = pd.concat(all_results), pd.concat(all_contexts)
    v9._atomic_csv(results, study["root"] / "selector_results.csv")
    v9._atomic_csv(contexts, study["root"] / "selector_contexts.csv")
    return dict(results=results, contexts=contexts)
