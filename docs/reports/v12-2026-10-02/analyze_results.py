"""Reproduce descriptive V12 reporting without training or changing run artifacts."""

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
RUN = ROOT / ".deephedging_real_runs/moving_prototypes_v12/large/c8ce14a90e32"
OUT = Path(__file__).resolve().parent
MOVING = "moving_v12_locked"
STATIC = "proto_static_v12_joint__tail0p10"
WORLD_NAMES = {
    "black_scholes": "Black-Scholes",
    "stochastic_volatility": "Stochastic volatility",
}


def main():
    results = pd.read_csv(RUN / "confirmation/confirmation_results.csv")
    mechanism = pd.read_csv(RUN / "confirmation/mechanism_results.csv")
    contexts = pd.read_csv(RUN / "analysis/paired_inference/paired_inference_contexts.csv")
    claims = pd.read_csv(RUN / "analysis/primary_claim_inference.csv")
    matched = results.loc[results.environment.eq("matched")]
    verification = {
        "duplicate_evaluations": int(
            results.duplicated(["scenario", "environment", "seed", "model"]).sum()
        ),
        "evaluation_rows": len(results),
        "matched_rows_checked": len(matched),
        "state_hashes_checked": 0,
        "state_hash_mismatches": 0,
        "max_cvar_discrepancy": 0.0,
        "all_matched_gains_finite": True,
    }
    for state in (RUN / "confirmation").rglob("gym_state.pt"):
        metadata = json.loads(state.with_name("metadata.json").read_text())
        verification["state_hashes_checked"] += 1
        verification["state_hash_mismatches"] += int(
            hashlib.sha256(state.read_bytes()).hexdigest() != metadata["state_sha256"]
        )
    for row in matched.itertuples():
        with np.load(row.path_file) as payload:
            gains = np.asarray(payload["gains"], dtype=np.float64).reshape(-1)
        verification["all_matched_gains_finite"] &= bool(np.isfinite(gains).all())
        for alpha, metric in [(0.5, "gains_cvar50"), (0.05, "gains_cvar05"), (0.01, "gains_cvar01")]:
            k = int(np.ceil(alpha * len(gains)))
            actual = float(np.partition(gains, k - 1)[:k].mean())
            verification["max_cvar_discrepancy"] = max(
                verification["max_cvar_discrepancy"], abs(actual - getattr(row, metric))
            )
    (OUT / "verification.json").write_text(json.dumps(verification, indent=2) + "\n")

    metrics = ["gains_cvar50", "gains_cvar05", "gains_cvar01", "gains_mean", "cost_mean"]
    matched.groupby(["scenario", "model"])[metrics].mean().to_csv(OUT / "matched_means.csv")
    moving = contexts.loc[contexts.candidate.eq(MOVING)]
    moving.pivot(index=["scenario", "seed"], columns="metric", values="estimate").to_csv(
        OUT / "paired_seed_effects.csv"
    )
    sensitivity = []
    for scenario, frame in moving.loc[moving.metric.eq("gains_cvar05_gap")].groupby("scenario"):
        x = frame.estimate.to_numpy()
        leave_one_out = (x.sum() - x) / (len(x) - 1)
        sensitivity.append({
            "scenario": scenario,
            "mean": x.mean(),
            "median": np.median(x),
            "sd": x.std(ddof=1),
            "leave_one_out_mean_min": leave_one_out.min(),
            "leave_one_out_mean_max": leave_one_out.max(),
            "mean_without_two_largest": np.sort(x)[:-2].mean(),
        })
    pd.DataFrame(sensitivity).to_csv(OUT / "seed_sensitivity.csv", index=False)
    stress = []
    for (scenario, environment), frame in results.groupby(["scenario", "environment"]):
        pivot = frame.pivot(index="seed", columns="model", values="gains_cvar05")
        delta = pivot[MOVING] - pivot[STATIC]
        stress.append({
            "scenario": scenario,
            "environment": environment,
            "mean_cvar05_gap": delta.mean(),
            "median_cvar05_gap": delta.median(),
            "seed_wins": int((delta > 0).sum()),
            "n_seeds": len(delta),
            "minimum_seed_gap": delta.min(),
            "maximum_seed_gap": delta.max(),
            "inference_status": "descriptive; no new confidence intervals",
        })
    pd.DataFrame(stress).to_csv(OUT / "stress_descriptive.csv", index=False)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "figure.dpi": 150})
    colors = {"black_scholes": "#167D8D", "stochastic_volatility": "#C06B22"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, comparison, title in zip(axes, ["original_static_protohedge", "matched_static_continuation"],
                                    ["Against original static baseline", "Against matched static continuation"]):
        for y, (world, label) in enumerate(WORLD_NAMES.items()):
            row = claims.loc[claims.scenario.eq(world) & claims.comparison.eq(comparison)].iloc[0]
            ax.errorbar(row.estimate * 1e4, y,
                        xerr=[[max(0, row.estimate - row.ci_low) * 1e4],
                              [max(0, row.ci_high - row.estimate) * 1e4]],
                        fmt="o", capsize=5, color=colors[world], markersize=7)
            ax.annotate(f"{round(row.seed_win_rate * 16)}/16 seeds improve",
                        (row.estimate * 1e4, y), xytext=(0, 18), textcoords="offset points",
                        ha="center", fontsize=9)
        ax.axvline(0, color="#444444", linewidth=1, linestyle="--")
        ax.set_title(title)
        ax.set_yticks([0, 1], WORLD_NAMES.values())
        ax.set_ylim(-0.5, 1.7)
        ax.set_xlabel("Moving minus static CVaR5 (gain units x 10,000)")
        ax.grid(axis="x", alpha=0.2)
    fig.suptitle("V12: positive total pipeline effect; uncertain incremental movement effect", fontsize=13)
    fig.text(0.5, 0.015, "Reported 95% nested path/seed bootstrap intervals; 16 fresh seeds per world. Higher is better.",
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.07, 1, 0.92])
    for extension in ["png", "pdf"]:
        fig.savefig(OUT / f"cvar5_comparisons.{extension}", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, (world, label) in zip(axes, WORLD_NAMES.items()):
        frame = moving.loc[moving.scenario.eq(world) & moving.metric.eq("gains_cvar05_gap")].sort_values("seed")
        y = np.arange(len(frame))
        ax.barh(y, frame.estimate.to_numpy() * 1e4,
                color=np.where(frame.estimate > 0, "#167D8D", "#B35043"))
        ax.axvline(0, color="#444444", linewidth=1)
        ax.axvline(frame.estimate.mean() * 1e4, color="#111111", linestyle="--", label="Mean across seeds")
        ax.set_yticks(y, frame.seed.astype(str))
        ax.set_title(label)
        ax.set_xlabel("Moving minus matched static CVaR5 (gain units x 10,000)")
        ax.grid(axis="x", alpha=0.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("Confirmation seed")
    fig.suptitle("V12: prototype movement helps some trained models and hurts others", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for extension in ["png", "pdf"]:
        fig.savefig(OUT / f"seed_heterogeneity.{extension}", bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(verification, indent=2))
    print(f"Report artifacts: {OUT}")


if __name__ == "__main__":
    main()
