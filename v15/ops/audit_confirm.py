"""Audit of the Stage 4 (confirmation) results, read-only: training budget and convergence,
train-vs-test (overfitting), Monte Carlo noise, and significance of the main paired comparisons.
Reads arm metadata/curves/eval/per-path files; writes nothing outside stdout."""
import json, pickle, sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path("/Users/yaniszaim/deephedging moveable prototypes/.deephedging_real_runs/v15")
REPS = [f"c{i}" for i in range(1, 9)]
ENV = sys.argv[1] if len(sys.argv) > 1 else "bs"
ARMS = {"bs": ["plain-kmeans-k30-fix", "plain-kmeans-k30-mov-s0.1", "plain-snap-k30-fix", "plain-random-k30-fix",
               "plain-kmeans-k50-fix", "plain-kmeans-k50-mov-s0.1", "plain-snap-k50-fix", "plain-snapw-k50-fix",
               "plain-random-k50-fix", "plain-kmeans-k100-fix", "mlp-kmeans-k50-fix"],
        "sv": ["plain-kmeans-k50-fix", "plain-kmeans-k50-mov-s0.1", "plain-snapw-k50-fix", "plain-random-k50-fix",
               "plain-kmeans-k100-fix", "mlp-kmeans-k50-fix"]}[ENV]


def load(rep, arm):
    d = ROOT / ENV / rep / "arms" / arm
    md = json.load(open(d / "metadata.json"))
    cv = json.load(open(d / "curves.json"))
    ev = json.load(open(d / "eval.json"))["sets"]["confirm"]
    pth = np.load(d / "paths_confirm.npz")
    return dict(md=md, cv=cv, ev=ev, u=pth["utility"].astype(np.float64))


def load_dh(rep):
    d = ROOT / "confirm_dh" / ENV / rep / "dh"
    return dict(md=json.load(open(d / "metadata.json")), cv=json.load(open(d / "curves.json")))


A = {(r, a): load(r, a) for r in REPS for a in ARMS}
D = {r: load_dh(r) for r in REPS}
U_DH = np.mean([A[(r, ARMS[0])]["ev"]["dh"]["mean_utility"] for r in REPS])
M = 0.004 * abs(U_DH)

print(f"===== {ENV.upper()} confirmation, 8 replicates; |U_DH| = {abs(U_DH):.5f}; 1 m = 0.4% = {M:.6f}")
print("\n--- 1. Training budget and convergence (means over 8 replicates)")
print(f"{'model':28s} {'params':>6s} {'epochs':>6s} {'best ep':>8s} {'best@400':>9s} {'best@600':>9s} {'best@800':>9s} {'gain 600->800 (m)':>18s}")
def runbest(tl, e):
    return float(np.min(tl[:e]))
rows = []
for name, getter in [("vanilla DH", lambda r: (D[r]["md"], D[r]["cv"]))] + [
        (a, (lambda a: lambda r: (A[(r, a)]["md"], A[(r, a)]["cv"]))(a)) for a in ARMS]:
    P, BE, b4, b6, b8, ep = [], [], [], [], [], []
    for r in REPS:
        md, cv = getter(r)
        tl = np.asarray(cv["training_loss"])
        P.append(md.get("trainable_weights")); BE.append(md.get("best_epoch")); ep.append(len(tl))
        b4.append(runbest(tl, 400)); b6.append(runbest(tl, 600)); b8.append(runbest(tl, len(tl)))
    print(f"{name:28s} {str(P[0]):>6s} {ep[0]:>6d} {np.median([b for b in BE if b is not None]) if any(b is not None for b in BE) else float('nan'):>8.0f} "
          f"{np.mean(b4):9.5f} {np.mean(b6):9.5f} {np.mean(b8):9.5f} {np.mean(np.array(b6) - np.array(b8)) / M:18.2f}")

print("\n--- 2. Train vs test (loss = -(U + U0), the trainer's loss; test = 100k independent paths)")
print(f"{'model':28s} {'train':>9s} {'test':>9s} {'test-train':>11s} {'vs DH (m)':>10s}")
def test_loss(ev, who):
    return -(ev[who]["mean_utility"] + ev[who]["mean_utility0"])
gg = {}
dh_tr = np.array([runbest(np.asarray(D[r]["cv"]["training_loss"]), 800) for r in REPS])
dh_te = np.array([test_loss(A[(r, ARMS[0])]["ev"], "dh") for r in REPS])
gg["DH"] = dh_te - dh_tr
print(f"{'vanilla DH':28s} {dh_tr.mean():9.5f} {dh_te.mean():9.5f} {(dh_te - dh_tr).mean():11.5f} {0:10.2f}")
for a in ARMS:
    tr = np.array([A[(r, a)]["md"]["best_training_loss"] for r in REPS])
    te = np.array([test_loss(A[(r, a)]["ev"], "ph") for r in REPS])
    gg[a] = te - tr
    print(f"{a:28s} {tr.mean():9.5f} {te.mean():9.5f} {(te - tr).mean():11.5f} {((te - tr) - (dh_te - dh_tr)).mean() / M:10.2f}")

print("\n--- 3. Gap to DH on the confirmation test set, with per-replicate Monte Carlo SE (paired, 100k paths)")
for a in ARMS:
    g = np.array([A[(r, a)]["ev"]["ph_minus_dh"]["mean_utility_diff"] for r in REPS])
    se = np.array([A[(r, a)]["ev"]["ph_minus_dh"]["mean_utility_diff_se"] for r in REPS])
    cg = np.array([A[(r, a)]["ev"]["ph_minus_dh"]["cvar50_diff"] for r in REPS])
    t = stats.ttest_1samp(g, 0.0)
    print(f"{a:28s} gap {100 * g.mean() / abs(U_DH):+6.2f}%  MC se per rep {100 * se.mean() / abs(U_DH):.3f}%  "
          f"across-seed sd {100 * g.std(ddof=1) / abs(U_DH):.3f}%  t-test vs 0 p(two-sided)={t.pvalue:.3g}  "
          f"exact-CVaR50 gap {100 * cg.mean() / abs(U_DH):+6.2f}%")

print("\n--- 4. Main paired comparisons (difference of U, A minus B, per replicate; same test paths)")
CMP = {"bs": [("plain-kmeans-k50-mov-s0.1", "plain-kmeans-k50-fix", "B at K=50 (moving - twin)"),
              ("plain-kmeans-k30-mov-s0.1", "plain-kmeans-k30-fix", "B at K=30"),
              ("plain-snap-k50-fix", "plain-kmeans-k50-fix", "R at K=50 (snap-refit - twin)"),
              ("plain-snap-k30-fix", "plain-kmeans-k30-fix", "R at K=30"),
              ("plain-kmeans-k50-mov-s0.1", "plain-kmeans-k100-fix", "moving K50 - fixed K100"),
              ("plain-snap-k30-fix", "plain-kmeans-k100-fix", "snap-refit K30 - fixed K100"),
              ("plain-kmeans-k50-mov-s0.1", "plain-random-k50-fix", "moving K50 - random K50"),
              ("plain-snap-k30-fix", "plain-random-k30-fix", "snap-refit K30 - random K30")],
       "sv": [("plain-kmeans-k50-mov-s0.1", "plain-kmeans-k50-fix", "B at K=50 (moving - twin)"),
              ("plain-snapw-k50-fix", "plain-kmeans-k50-fix", "R warm at K=50"),
              ("plain-kmeans-k50-mov-s0.1", "plain-kmeans-k100-fix", "moving K50 - fixed K100"),
              ("plain-kmeans-k50-mov-s0.1", "plain-random-k50-fix", "moving K50 - random K50"),
              ("plain-kmeans-k50-mov-s0.1", "mlp-kmeans-k50-fix", "moving K50 - fixed MLP K50")]}[ENV]
pvals = []
for a, b, lab in CMP:
    d = np.array([A[(r, a)]["u"].mean() - A[(r, b)]["u"].mean() for r in REPS])
    mc = np.array([np.std(A[(r, a)]["u"] - A[(r, b)]["u"], ddof=1) / np.sqrt(len(A[(r, a)]["u"])) for r in REPS])
    z = d / mc
    t = stats.ttest_1samp(d, 0.0, alternative="greater")
    npos = int((d > 0).sum())
    sign_p = stats.binomtest(npos, len(d), 0.5, alternative="greater").pvalue
    w = stats.wilcoxon(d, alternative="greater").pvalue
    pvals.append(t.pvalue)
    print(f"{lab:32s} mean {d.mean() / M:+7.2f} m ({100 * d.mean() / abs(U_DH):+6.2f}%)  {npos}/8 positive  "
          f"t p={t.pvalue:.2g}  sign p={sign_p:.3g}  Wilcoxon p={w:.3g}  per-rep MC z: min {z.min():+.1f} median {np.median(z):+.1f}")
k = len(pvals)
order = np.argsort(pvals)
holm = np.empty(k)
run = 0.0
for i, j in enumerate(order):
    run = max(run, min(1.0, (k - i) * pvals[j]))
    holm[j] = run
print("Holm-adjusted one-sided t p-values over these", k, "comparisons:",
      ", ".join(f"{CMP[j][2].split(' (')[0]}: {holm[j]:.2g}" for j in range(k)))
