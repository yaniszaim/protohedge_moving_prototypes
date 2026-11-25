# ProtoHedge reproduction with the authors' TensorFlow code (V15 Stage 0)

Date: 2026-11-13. Runs: 2026-11-11 13:55 to 2026-11-12 04:04 (MLP and weighted arms);
2026-11-12 23:58 to 2026-11-13 12:44 (plain-distance BS arm, section 6).

Code: `protohedge_repro/` (runner `repro.py`, extra layers `repro_variants.py`, summary
`summarize_repro.py`), importing `protohedge-main/` unmodified. Criteria fixed before the
runs: `protohedge_repro/PROTOCOL.md` (one addendum, dated, for the plain arm).
Raw outputs: `.deephedging_real_runs/protohedge_repro_tf/paper800/` (`summary/reproduction_rows.csv`,
`summary/reproduction_summary.json`, per-replicate `evaluation/*.json` and per-path `.npz`).

Paper: Faloughi, Guo & Luk, "ProtoHedge: Interpretable Hedging with Market Prototypes",
ICAIF 2025, Table 2. Metric throughout: mean per-path CVaR@50% utility at the trained OCE
intercept (the paper's), higher is better; gaps are ProtoHedge minus vanilla Deep Hedging on
common paths, with paired standard errors.

## 1. Verdict

| Item | Result |
|---|---|
| Worlds and test sets (R0) | Identical to the notebooks: unhedged CVaR50 BS -0.103868 (notebook -0.10387), SV -0.124612 (-0.12462); BS payoff mean and 2,604/5,000 zero payoffs match exactly. |
| Vanilla Deep Hedging (R1) | Reproduced: DH minus unhedged BS +0.04566 (paper +0.04570), SV +0.03438 (+0.03440); replicate means +0.04566 / +0.03433. Between-seed SD of DH utility on 100,000 paths: 0.00006 (BS), 0.00011 (SV). |
| Headline gap at the authors' seeds | Reproduced in both worlds with the released code: BS -0.00020 +- 0.00009 (paper -0.00023), SV -0.00021 +- 0.00038 (paper -0.00030). |
| Headline gap across 5 replicates (R2, pre-registered) | BS with the released MLP: **not confirmed** (mean -10.8%: 3 replicates within 0.41%, 2 at -23% and -30%). BS with plain distance: **confirmed** (section 6). SV with the released MLP: **partially confirmed** (mean -0.54%, range -0.01% to -1.35%). |
| The paper's similarity (Section 3.3 weighted distance, the layer of the SV Table 2 model) | **Not reproduced**: 0 of 10 fits within 1% of DH (BS -2.7% to -40%, SV -4.2% to -21%). |
| Plain distance (most likely the layer of the BS Table 2 model, section 2) | **Reproduced across seeds**: 5 of 5 BS replicates within 0.15% of DH on 100,000 paths (mean -0.03%, 95% CI -0.17% to +0.10%); authors' seed -0.00012 +- 0.00006 on the paper test set (paper -0.00023). |
| Table 2 "BS" benchmark (R4) | Not a Black-Scholes hedge: -0.0516349 is the mean unhedged payoff. The actual BS delta hedge with costs: -0.05799 on the paper test set, i.e. as good as vanilla DH (-0.05821). |
| BS drift | 0.1 (code default), not Table 1's 0: only drift 0.1 reproduces the notebook test set. |

## 2. Which ProtoHedge produced Table 2

The notebooks log the number of trainable weights of every run:

| Run (notebook, date) | Logged weights | Layer | Best training loss (DH 0.161395 BS / 0.214142 SV) | Test utility |
|---|---|---|---|---|
| BS K=100, trained 2025-05-31 | 100 | plain distance, no encoder | 0.161502 | (not printed; consistent with Table 2) |
| BS K=100 "NEW WEIGHTED SIMILARITY", 2025-07-24 | 103 | trainable feature weights | 0.163174 | -0.05977 (gap -2.8%; not Table 2) |
| SV K=500, 2025-07 | 1005 | trainable feature weights | 0.213738 | -0.09042 (Table 2) |
| released `layers.py` | K*nInst + 227 / 357 | MLP encoder (Dense 32 ReLU -> Dense D) on states and prototypes | - | - |

So the SV Table 2 row comes from the weighted layer, and the BS row most likely from the plain
layer (the only logged BS model consistent with it; a BS model trained outside the released
notebooks cannot be ruled out). The public code is a third layer. All three are run here on the
same vanilla agents, banks and test sets.

## 3. Results

### 3.1 Authors' seeds, paper test sets (5,000 paths)

| | Paper | Released MLP | Weighted distance | Plain distance |
|---|---|---|---|---|
| BS DH - unhedged | +0.04570 | +0.04566 | (same DH) | (same DH) |
| BS PH - unhedged | +0.04547 | +0.04549 | +0.02305 | +0.04555 |
| BS PH - DH | -0.00023 (-0.40%) | -0.00020 +- 0.00009 (-0.34%) | -0.02261 +- 0.00086 (-38.9%) | -0.00012 +- 0.00006 (-0.20%) |
| SV DH - unhedged | +0.03440 | +0.03438 | (same DH) | - |
| SV PH - unhedged | +0.03410 | +0.03417 | +0.01776 | - |
| SV PH - DH | -0.00030 (-0.33%) | -0.00021 +- 0.00038 (-0.23%) | -0.01661 +- 0.00107 (-18.4%) | - |

### 3.2 All replicates, independent 100,000-path test sets (gap, % of |U_DH|)

| World / layer | paper | r1 | r2 | r3 | r4 | mean [95% CI] |
|---|---|---|---|---|---|---|
| BS MLP (released) | -0.00024 (-0.41%) | -0.01358 (-23.3%) | -0.01719 (-29.5%) | -0.00016 (-0.28%) | -0.00014 (-0.25%) | -0.0063 [-0.0167, +0.0042] |
| BS weighted | -0.02226 (-38.3%) | -0.02317 (-39.7%) | -0.01081 (-18.6%) | -0.02225 (-38.2%) | -0.00159 (-2.7%) | -0.0160 [-0.0279, -0.0042] |
| BS plain distance | -0.00008 (-0.14%) | +0.00004 (+0.06%) | -0.00004 (-0.07%) | -0.00008 (-0.13%) | +0.00006 (+0.10%) | -0.00002 [-0.00010, +0.00006] |
| SV MLP (released) | -0.00001 (-0.01%) | -0.00055 (-0.61%) | -0.00040 (-0.45%) | -0.00024 (-0.27%) | -0.00122 (-1.35%) | -0.00048 [-0.00105, +0.00008] |
| SV weighted | -0.01651 (-18.3%) | -0.00377 (-4.2%) | -0.00993 (-11.0%) | -0.01647 (-18.2%) | -0.01889 (-20.9%) | -0.0131 [-0.0208, -0.0054] |

For the released layer, paired SEs on 100,000 paths are at most 0.00002 (BS) and 0.00014 (SV)
(up to 0.00035 for the collapsed weighted fits): test-set noise is negligible next to the
spread between replicates, which is training variability. Between-replicate SD of the gap: BS MLP
0.0084, SV MLP 0.00046 (vs DH SD 0.00006 / 0.00011).

## 4. Findings

1. **The headline reproduces at the authors' configuration, but in BS it is seed-dependent.**
   With the released layer, 3 of 5 BS replicates are within 0.41% of DH and 2 fail by 23-30%.
   Failures are visible in training loss alone (best training loss 0.014-0.017 above DH, almost
   exactly the test gaps), with unstable curves (training loss rising to 0.21-0.27 mid-run; BS
   uses Adam without the clipping used in SV). The authors'-seed run converged late: its
   running-best training loss was still 0.0066 above DH at epoch 600 and reached DH only between
   epochs 700 and 800. The paper's statement that repeated runs give nearly identical utility
   holds for vanilla DH, not for ProtoHedge training in BS.
2. **SV: small, consistent gap, with mild overfitting.** All 5 replicates fit the training
   paths better than DH (training loss 0.0005-0.0019 lower) and generalize slightly worse.
3. **The weighted distance collapses.** In 9 of 10 fits at least one feature weight goes to
   about zero (for example, BS authors' seed: weights [1.66, 0.00, -0.24] on [delta, price,
   time_left], i.e. price ignored; SV authors' seed: both prices and time ignored). Because the
   weight enters squared, w = 0 is close to absorbing once reached. Collapsed models trade little
   (costs 0.00014 vs DH 0.00039 in BS) and plateau within 50 epochs; the SV authors'-seed fit ends
   at -0.1067, about the authors' own K=10 SV model (-0.1076 on their test set). The authors' single SV run kept all five weights non-zero
   ([0.79, 5.56, 1.13, 0.27, 0.20]). Our layer matches their analysis code and weight counts, and
   the prototype extraction is line-for-line theirs, so the most likely explanations are seed
   luck or an unreleased difference (for example, the initial weights: one analysis cell uses
   [1, 1, 5] "to match the time_left weight"). This cannot be settled from the released files.
4. **The BS benchmark row is an artifact.** `plot_bs_hedge.py` evaluates the unhedged payoff
   and `oce_utility` with a zero median returns the mean; the result (-0.0516349) is reproduced
   exactly. A real BS delta hedge (vol 0.2, costs accumulated) has CVaR50 -0.05817 (training world)
   and -0.05799 (paper test set; vanilla DH -0.05820), so "ProtoHedge vs BS -13.1%" is not a
   comparison with a hedge; the correct figure at the authors' seed is about -0.0004 (-0.7%).
   In the BS world the classical hedge is already interpretable and as good as DH.
5. **Weight-level identity is not achievable** (initial losses differ from the logs; TF CPU
   nondeterminism), so all comparisons are on reported utilities and gaps.

## 5. Implications for V15

- The planned "weighted distance" arm is not a usable baseline. The moving-prototype study
  should use the plain-distance layer (the paper's BS layer, reproduced across seeds in section 6)
  as the transparent baseline and the released MLP layer as the flexible-metric contrast.
- Noise is dominated by training failures, not by test sampling: report success counts next to
  means, use paired replicates and a seed-null arm, and identify failures by a pre-registered
  training-loss rule (reported, never excluded).
- The SV world carries the claims; BS is the sanity and mechanism world.

## 6. Plain-distance BS arm (the BS Table 2 layer)

Layer: softmax of minus the squared Euclidean distance between the standardized state and each
of the 100 k-means prototypes, with no encoder and no trainable metric. Its 100 trainable agent
weights (the prototype actions) match the count the notebook logged for the 2025-05-31 BS run.
The gym reports 102, because it also counts the two OCE intercepts; the weighted layer shows the
same +2, with 105 here against 103 logged. Same vanilla agents, banks, data and test sets as the
other arms. All five runs finished by 2026-11-13 12:44. The r3 process was paused (SIGSTOP) from
00:24 to 11:15 to keep within the CPU limit and for smoke tests. Pausing does not change the
computation; it only explains r3's wall time.

| | paper | r1 | r2 | r3 | r4 | mean [95% CI] |
|---|---|---|---|---|---|---|
| Gap on 100,000 paths (% of abs(U_DH)) | -0.00008 (-0.14%) | +0.00004 (+0.06%) | -0.00004 (-0.07%) | -0.00008 (-0.13%) | +0.00006 (+0.10%) | -0.00002 [-0.00010, +0.00006] |
| Best training loss minus DH's | +0.00009 | -0.00002 | +0.00006 | +0.00007 | -0.00001 | |
| Best epoch (DH's) | 773 (773) | 775 (799) | 792 (779) | 794 (681) | 790 (787) | |

Paired SEs on 100,000 paths are 0.000014-0.000018. At the authors' seed on the paper test set
the gap is -0.00012 +- 0.00006 (-0.20%), against the paper's -0.00023 (-0.40%): within 2 SE.

**R2 verdict for `bs/ph_plain` (pre-registered criteria): confirmed.**

- With the layer the notebooks logged for the BS run, the BS headline reproduces across seeds,
  not only at the authors' seed. All 5 replicates are within 0.15% of DH (the paper's standard
  is 0.4%). Two of them (r1, r4) are marginally better than DH.
- Training is well behaved. Every fit ends within 0.0001 of DH's training loss, and the
  between-replicate SD of the gap (0.000065) equals the SD of DH itself (0.00006). The BS
  failures in section 3.2 therefore come from training the released MLP encoder, not from
  ProtoHedge as published.
- For V15 this has two consequences.
  1. The rule fixed in the V15 plan (section 0) is met (5 of 5 within 1%), so plain distance is
     the primary layer.
  2. At K=100 the BS gap is below the negligible margin m = 0.00023 in every replicate, so
     movement has no room to help there. The movement study has to start from smaller banks
     (Stage 1 frontier, Gate 1).
