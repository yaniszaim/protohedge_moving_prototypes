"""Rebuild the progress report's figures/table from completed V13 CSV artifacts.

Read-only with respect to training artifacts. Use native-thread limits before
running; no fitting, checkpoint selection, or model evaluation takes place.
"""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


OUTPUT = Path(__file__).resolve().parent
REPO = OUTPUT.parents[2]
STUDY = REPO / ".deephedging_real_runs/moving_prototypes_v13/large/0f5d1d705ae1"
METHODS = {
    "moving_reference": ("Reference", "#24778d"),
    "behavior_tight": ("Tight cap", "#a86628"),
    "behavior_trial": ("Cap + trial", "#654b73"),
}


def main():
    metrics = pd.read_csv(STUDY / "metrics.csv")
    selector = pd.read_csv(STUDY / "selector_results.csv")
    assert len(metrics) == 45
    assert not metrics.duplicated(["seed", "k", "model"]).any()
    seeds = sorted(metrics.seed.unique())
    assert len(seeds) == 3

    def rows(model, k):
        result = metrics[metrics.model.eq(model) & metrics.k.eq(k)].set_index("seed")
        assert list(result.sort_index().index) == seeds
        return result.loc[seeds]

    static = rows("static", 100)
    differences = {}
    for model in METHODS:
        differences[model] = (rows(model, 100).gains_cvar50 - static.gains_cvar50).to_list()
    ridge = selector[selector.rule.eq("ridge_calibrated")].set_index("seed").loc[seeds]
    always = selector[selector.rule.eq("always_moving")].set_index("seed").loc[seeds]
    assert (ridge.unsafe_authorization_rate == 0).all()

    plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 8,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titlesize": 9, "legend.fontsize": 6.5})
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 2.85))
    for offset, (model, (label, color)) in enumerate(METHODS.items()):
        x = np.arange(3) + (offset - 1) * .17
        axes[0].scatter(x, np.asarray(differences[model]) * 1000, color=color, s=22, label=label)
    axes[0].axhline(0, color="black", lw=.7)
    axes[0].set_xticks(range(3), ["003", "009", "017"])
    axes[0].set_xlabel("Training seed (last three digits)")
    axes[0].set_ylabel(r"Moving $-$ static CVaR50 ($\times 10^{-3}$)")
    axes[0].set_title("One seed drives much of the gain")
    axes[0].legend(frameon=False, loc="upper left")

    for model, label, color, marker, offset in [
        ("static", "Static", "#4f5660", "o", -.05),
        ("behavior_tight", "Tight cap", "#a86628", "D", .05),
    ]:
        means = [rows(model, k).gains_cvar50.mean() for k in [100, 500]]
        axes[1].scatter(np.arange(2) + offset, means, color=color, marker=marker, s=30, label=label)
    axes[1].set_xticks([0, 1], ["100", "500"])
    axes[1].set_xlabel("Number of prototypes")
    axes[1].set_ylabel("Mean CVaR50 (higher is better)")
    axes[1].set_title("The larger static bank is stronger")
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].ticklabel_format(axis="y", style="plain", useOffset=False)

    x = np.arange(3)
    axes[2].bar(x - .18, ridge.authorization_rate * 100, width=.36,
                color="#24778d", label="Calibrated authorization")
    axes[2].bar(x + .18, always.unsafe_authorization_rate * 100, width=.36,
                color="#a86628", label="Always-moving harm")
    axes[2].set_xticks(x, ["003", "009*", "017"])
    axes[2].set_ylim(0, 70)
    axes[2].set_xlabel("Policy pair (*candidate did not move)")
    axes[2].set_ylabel("Percentage of held-out contexts")
    axes[2].set_title("Selection trades opportunity for caution")
    axes[2].legend(frameon=False, loc="upper center")
    for ax in axes:
        ax.grid(axis="y", alpha=.18)
        ax.set_axisbelow(True)
    fig.tight_layout(w_pad=1.3)
    fig.savefig(OUTPUT / "v13_summary_figure.pdf", bbox_inches="tight")
    fig.savefig(OUTPUT / "v13_summary_figure.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    table = [r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
             r"Moving method & $\Delta$CVaR50 & $\Delta$CVaR5 & Wins \\", r"\midrule"]
    table_data = []
    for model, k, label in [
        ("moving_reference", 100, "Reference movement, $K=100$"),
        ("behavior_tight", 100, "Tight action cap, $K=100$"),
        ("behavior_trial", 100, "Tight cap + trial mask, $K=100$"),
        ("trial_only", 100, "Trial mask alone, $K=100$"),
        ("behavior_tight", 500, "Tight action cap, $K=500$"),
    ]:
        delta = rows(model, k)[["gains_cvar50", "gains_cvar05"]] - rows("static", k)[["gains_cvar50", "gains_cvar05"]]
        d50, d5 = delta.mean()
        wins = int(delta.gains_cvar50.gt(0).sum())
        table.append(f"{label} & ${d50:+.6f}$ & ${d5:+.6f}$ & {wins}/3 " + r"\\")
        table_data.append({"model": model, "k": k, "delta_cvar50": d50,
                           "delta_cvar5": d5, "wins": wins})
    table.extend([r"\bottomrule", r"\end{tabular}", ""])
    (OUTPUT / "results_table.tex").write_text("\n".join(table))
    provenance = {
        "source": str(STUDY.relative_to(REPO)),
        "sha256": {name: hashlib.sha256((STUDY / name).read_bytes()).hexdigest()
                   for name in ["metrics.csv", "selector_results.csv"]},
        "seeds": [int(seed) for seed in seeds],
        "table": table_data,
        "per_seed_cvar50_differences": differences,
        "selector_authorization": ridge.authorization_rate.to_list(),
        "selector_pooled_cvar50_gain": ridge.pooled_cvar50_gain.to_list(),
    }
    (OUTPUT / "report_data.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
