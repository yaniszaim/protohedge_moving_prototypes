"""Read saved V14 results without selecting models using holdout outcomes."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from deephedging.moving_prototypes_v14_utils import _seed_root, read_choice, v9


def validation_plots(study):
    pair = read_choice(study, "selector_pair")
    models = list(dict.fromkeys(["static", "moving_reference", pair["static"]["name"], pair["moving"]["name"]]))
    colors = dict(zip(models, ["#59656f", "#278386", "#bb782f", "#9c4f56"]))
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    rows = []
    for ax, seed in zip(axes.flat, study["config"]["seeds"]):
        for model in models:
            root = _seed_root(study, seed)/f"k{pair['k']}"/model
            trace = pd.read_csv(root/"training_trace.csv").dropna(subset=["validation_cvar50"])
            metadata = json.loads((root/"metadata.json").read_text())
            ax.plot(trace.epoch+1, -trace.validation_cvar50, color=colors[model], label=model)
            ax.plot(trace.epoch+1, -trace.training_cvar50, color=colors[model], ls="--", alpha=.5)
            validation_loss = -metadata["validation_cvar50"]
            row = dict(seed=seed, k=pair["k"], model=model, selected_epoch=metadata["selected_epoch"],
                       validation_loss=validation_loss, training_loss=-metadata["selected_training_metrics"]["cvar50"])
            evaluation = root/"development_evaluation"/"metrics.json"
            if evaluation.exists():
                score = -json.loads(evaluation.read_text())["gains_cvar50"]
                ax.scatter(metadata["selected_epoch"]+1, score, color=colors[model], marker="X", s=60)
                row.update(holdout_loss=score, holdout_minus_validation=score-validation_loss)
            rows.append(row)
        ax.set_title(f"Seed {seed}, K={pair['k']}")
        ax.set_xlabel("Continuation epochs (0 = initial checkpoint)")
        ax.set_ylabel("Negative empirical CVaR50; lower is better")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("Same-checkpoint loss: training dashed, validation solid, selected holdout X")
    fig.tight_layout()
    fig.savefig(study["root"]/"validation_holdout.png", dpi=160)
    v9._atomic_csv(pd.DataFrame(rows), study["root"]/"validation_holdout.csv")
    return fig


def size_plots(study):
    metrics = pd.read_csv(study["root"]/"metrics.csv")
    effects = pd.read_csv(study["root"]/"paired_seed_effects.csv")
    choice = read_choice(study, "movement_choice")
    models = list(dict.fromkeys(["static", "moving_reference", choice["moving"]["name"], choice["static"]["name"]]))
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    columns = ["gains_cvar50", "gains_cvar05", "cost_mean", "effective_usage", "training_seconds"]
    for ax, column in zip([axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[1, 2]], columns):
        for model in models:
            data = metrics[metrics.model.eq(model)]
            mean = data.groupby("k")[column].mean().sort_index()
            line, = ax.plot(mean.index, mean.values, "o-", label=model)
            for _, seed_data in data.groupby("seed"):
                ax.scatter(seed_data.k, seed_data[column], s=12, color=line.get_color(), alpha=.4)
        ax.set_title(column + (" (continuation only)" if column == "training_seconds" else ""))
        ax.set_xlabel("Prototype count K")
        ax.grid(alpha=.2)
    ax = axes[0, 2]
    for model, static in [("moving_reference", "static"), (choice["moving"]["name"], choice["static"]["name"])]:
        data = effects[effects.moving.eq(model) & effects.static.eq(static)]
        line, = ax.plot(data.groupby("k").cvar50_gap.mean(), "o-", label=f"{model} - {static}")
        for _, row in data.groupby("seed"):
            row = row.sort_values("k")
            ax.plot(row.k, row.cvar50_gap, color=line.get_color(), alpha=.3, lw=.7)
    ax.axhline(0, color="black", lw=.7)
    ax.set_title("Paired CVaR50 gain; thin lines = seeds")
    ax.set_xlabel("Prototype count K")
    axes[0, 0].legend(fontsize=7)
    ax.legend(fontsize=7)
    fig.suptitle("V14 size sweep: four seeds, descriptive development evidence")
    fig.tight_layout()
    fig.savefig(study["root"]/"prototype_size_sweep.png", dpi=160)
    return fig


def seed_sensitivity(study):
    frame = pd.read_csv(study["root"]/"paired_seed_effects.csv")
    rows = []
    for (k, moving, static), group in frame.groupby(["k", "moving", "static"]):
        if group.seed.nunique() != 4:
            raise ValueError("Incomplete four-seed comparison")
        for seed in group.seed:
            retained = group[~group.seed.eq(seed)]
            rows.append(dict(k=k, moving=moving, static=static, omitted_seed=int(seed),
                             retained_mean_cvar50=float(retained.cvar50_gap.mean()),
                             retained_mean_cvar05=float(retained.cvar05_gap.mean())))
    result = pd.DataFrame(rows)
    v9._atomic_csv(result, study["root"]/"leave_one_seed_out.csv")
    return result


def selector_plots(study):
    data = pd.read_csv(study["root"]/"selector_results.csv")
    names = ["always_moving", "volatility_only_risk_grid", "market_ridge_risk_grid", "prototype_ridge_risk_grid"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for precision, marker in [(1, "o"), (5, "D")]:
        for name in names:
            part = data[data.rule.eq(name) & data.precision_batches.eq(precision)]
            axes[0].scatter(part.authorization_rate, part.unsafe_authorization_rate, marker=marker, label=f"{name}, {precision} batches")
            axes[1].scatter(part.authorization_rate, part.pooled_cvar50_gain, marker=marker)
            axes[2].scatter(part.unsafe_authorization_rate, part.possibly_harmful_authorization_rate, marker=marker)
    axes[0].set(xlabel="Authorization", ylabel="Harmful authorization (point labels)")
    axes[1].set(xlabel="Authorization", ylabel="Selected pooled CVaR50 gain")
    axes[2].set(xlabel="Point-label harmful authorization", ylabel="Possibly harmful authorization (MC bound)")
    for ax in axes:
        ax.grid(alpha=.2)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=7)
    fig.suptitle("Separate utility, observed harm, and Monte Carlo uncertainty; no certified guarantee")
    fig.tight_layout(rect=(0, .22, 1, .92))
    fig.savefig(study["root"]/"selector_tradeoffs.png", dpi=160)
    return fig
