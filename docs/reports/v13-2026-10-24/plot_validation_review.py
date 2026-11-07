"""Read-only V13 artifact review; no model evaluation, tuning, or training.

Run with the repository's native-thread limits. Writes review tables/figures
only beside this script. The development holdout is not a new final test set.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd


OUTPUT = Path(__file__).resolve().parent
REPO = OUTPUT.parents[2]
STUDY = REPO / ".deephedging_real_runs/moving_prototypes_v13/large/0f5d1d705ae1"
MODELS = {
    "static": ("Static continuation", "#495867"),
    "moving_reference": ("Reference movement", "#157f82"),
    "behavior_tight": ("Tight behavior limit", "#c46b25"),
    "behavior_trial": ("Tight + trial", "#b54467"),
}


def main():
    metrics = pd.read_csv(STUDY / "metrics.csv")
    records = []
    traces = {}
    for row in metrics.itertuples():
        seed_root = STUDY / "stochastic_volatility" / f"seed_{row.seed}"
        folder = seed_root / "vanilla" if row.model == "vanilla" else seed_root / f"k{row.k}" / row.model
        metadata = json.loads((folder / "metadata.json").read_text())
        trace = pd.read_csv(folder / "training_trace.csv")
        selected = int(metadata["selected_epoch"])
        if selected >= 0:
            saved_score = float(trace.loc[trace.epoch.eq(selected), "validation_cvar50"].iloc[0])
            assert np.isclose(saved_score, metadata["validation_cvar50"], atol=1e-12, rtol=0)
        validation_loss = -float(metadata["validation_cvar50"])
        heldout_loss = -float(row.gains_cvar50)
        records.append({
            "seed": row.seed, "k": row.k, "model": row.model,
            "selected_epoch_zero_based": selected,
            "selected_validation_negative_cvar50": validation_loss,
            "development_holdout_negative_cvar50": heldout_loss,
            "holdout_minus_validation": heldout_loss - validation_loss,
            "final_epoch_validation_negative_cvar50": -float(trace.validation_cvar50.dropna().iloc[-1]),
        })
        traces[(row.seed, row.k, row.model)] = trace

    table = pd.DataFrame(records).sort_values(["k", "model", "seed"])
    table.to_csv(OUTPUT / "validation_holdout_by_seed.csv", index=False)
    columns = ["selected_validation_negative_cvar50", "development_holdout_negative_cvar50", "holdout_minus_validation"]
    aggregate = table.groupby(["k", "model"], as_index=False)[columns].mean()
    aggregate.to_csv(OUTPUT / "validation_holdout_summary.csv", index=False)
    selected = table[table.k.eq(100) & table.model.isin(MODELS)]
    seeds = sorted(selected.seed.unique())

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False})
    figure, axes = plt.subplots(2, len(seeds), figsize=(16, 8.5), sharex=True)
    for col, seed in enumerate(seeds):
        for model, (label, color) in MODELS.items():
            trace = traces[(seed, 100, model)]
            record = selected[selected.seed.eq(seed) & selected.model.eq(model)].iloc[0]
            validation = trace[trace.validation_cvar50.notna()]
            x = np.r_[0, validation.epoch.to_numpy() + 1]
            base_metadata = STUDY / "stochastic_volatility" / f"seed_{seed}" / "k100/base/metadata.json"
            initial = -json.loads(base_metadata.read_text())["validation_cvar50"]
            y = np.r_[initial, -validation.validation_cvar50.to_numpy()]
            axes[0, col].plot(x, y, color=color, lw=1.25, alpha=.85)
            epoch = record.selected_epoch_zero_based + 1
            axes[0, col].scatter(epoch, record.selected_validation_negative_cvar50,
                                 color=color, marker="o", s=60, facecolors="none", zorder=5)
            axes[0, col].scatter(epoch, record.development_holdout_negative_cvar50,
                                 color=color, marker="X", s=65, zorder=6)
            axes[1, col].plot(trace.epoch + 1, trace.batch_loss, color=color, lw=1, alpha=.75)
        axes[0, col].set_title(f"Seed {seed}")
        axes[0, col].set_ylabel("Negative CVaR50 (lower is better)")
        axes[1, col].set_ylabel("Logged minibatch training objective")
        axes[1, col].set_xlabel("Continuation epochs completed (0 = unchanged base)")
        for ax in axes[:, col]:
            ax.grid(alpha=.2)
            ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    legend = [Line2D([0], [0], color=color, label=label) for label, color in MODELS.values()]
    legend += [Line2D([0], [0], color="#222222", marker="o", markerfacecolor="none", ls="none", label="Selected validation"),
               Line2D([0], [0], color="#222222", marker="X", ls="none", label="Selected development holdout")]
    figure.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .945), ncol=3, frameon=False)
    figure.suptitle("V13: validation history and selected-checkpoint holdout loss (K=100)", fontsize=15, y=.99)
    figure.text(.5, .018, "Top: validation curves; holdout is ONE point per fitted policy, not a test-loss curve.\n"
                "Bottom: training objective includes the unhedged utility and regularization; its scale is not comparable to the top row.",
                ha="center", fontsize=10)
    figure.tight_layout(rect=(0, .065, 1, .86))
    figure.savefig(OUTPUT / "validation_training_history.png", dpi=180)
    figure.savefig(OUTPUT / "validation_training_history.pdf")
    plt.close(figure)

    figure, axes = plt.subplots(1, len(seeds), figsize=(15, 4.6), sharey=True)
    for ax, seed in zip(axes, seeds):
        for index, (model, (label, color)) in enumerate(MODELS.items()):
            record = selected[selected.seed.eq(seed) & selected.model.eq(model)].iloc[0]
            val = record.selected_validation_negative_cvar50
            hold = record.development_holdout_negative_cvar50
            ax.plot([index, index], [val, hold], color=color, lw=2)
            ax.scatter(index, val, color=color, marker="o", facecolors="none", s=75)
            ax.scatter(index, hold, color=color, marker="X", s=75)
        ax.set_title(f"Seed {seed}")
        ax.set_xticks(range(len(MODELS)), [v[0] for v in MODELS.values()], rotation=24, ha="right")
        ax.grid(axis="y", alpha=.2)
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    axes[0].set_ylabel("Negative CVaR50 (lower is better)")
    figure.suptitle("Selected checkpoints: validation (circle) versus development holdout (X)")
    figure.tight_layout()
    figure.savefig(OUTPUT / "selected_validation_holdout.png", dpi=180)
    figure.savefig(OUTPUT / "selected_validation_holdout.pdf")
    plt.close(figure)
    print(selected.to_string(index=False))
    print(f"Saved review figures and tables to {OUTPUT}")


if __name__ == "__main__":
    main()
