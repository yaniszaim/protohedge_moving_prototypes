# V15 experiment plan: where prototypes should be, and when moving them helps

Status: DRAFT v2 for review (2026-11-13), revised after Stage 0. Nothing in Stages 1-4 has
been run. Stage 0 (reproduction of the ProtoHedge paper with the authors' TensorFlow code) is in
`protohedge_repro/`; its report is `docs/reports/protohedge-repro-2026-11-13/REPRODUCTION_REPORT.md`.

## 0. What Stage 0 changed in this plan (vs the 2026-11-11 draft)

| Draft v1 | v2 | Reason (Stage 0) |
|---|---|---|
| Transparent metric = trainable weighted distance (paper Section 3.3) | **Plain distance**: softmax(-squared Euclidean distance) in standardized features, no encoder, no trainable metric | The weighted layer collapses (a feature weight goes to ~0 in 9/10 fits; 0/10 fits within 1% of DH). Plain distance is the layer behind the paper's BS row. |
| Released MLP layer as the second metric | unchanged (flexible-metric contrast) | Reproduces the paper's gap at the authors' seeds; 2/5 BS seeds fail. |
| Mean and t-interval over 5 replicates | same, plus median, sign count and success counts; a training-loss failure flag that is reported, never used to exclude | Between-seed SD of the BS gap 0.0084 (failures), against DH SD 0.00006. |
| Both worlds weighted equally | SV carries the claims; BS is the sanity and mechanism world | In BS the classical delta hedge is already as good as DH (CVaR50 -0.05799 vs -0.05820). |
| m from the paper's text | m = 0.4% of the measured abs(U_DH): BS 0.00023, SV 0.00036 | U_DH = -0.0582 (BS), -0.0902 (SV) on 100,000 paths. |

**Decision rule for the primary layer**, fixed before the plain BS arm finishes: if the plain arm
is within 1% of DH in at least 4 of 5 BS replicates at K=100, plain distance is the primary layer.
Otherwise the MLP layer is primary and plain becomes a secondary contrast.

## 1. Why the earlier studies could not show a useful movement effect

| Finding | Evidence |
|---|---|
| Movement was tested where fixed prototypes are already near-optimal | Authors' plain-distance BS frontier (training loss above vanilla DH 0.161395): K=5 +0.0209, K=30 +0.0110, K=50 +0.0014, K=100 +0.0001, K=250 +0.00004, K=500 +0.00002; test utilities K=30 -0.0694, K=50 -0.0595, K=100 -0.0582. V12-V14 used K=100/500, where the whole cost of interpretability is ~0.0002-0.0003. |
| Movement was microscopic | V14 trust radius 0.0025 vs median prototype spacing ~0.6 (K=500) in standardized units; realized displacement ~0.0008. |
| Movement was a late continuation with the encoder frozen | Actions and encoder had already co-adapted to the fixed positions. |
| A learned encoder can substitute for placement | The released layer applies an MLP to states and prototypes and can warp space around fixed prototypes (RBF networks: learning centres matters most when centres are few and the metric is rigid). |
| The PyTorch port did not match the paper | V9 static ProtoHedge trailed DH by 0.0085 (BS) / 0.0022 (SV); the TF code matches the paper at the authors' seeds (Stage 0). |
| Statistics | Optimizer randomness never replicated; 8k validation paths cannot resolve 3e-5 effects. |

## 2. Research questions (one paper, two linked parts)

- **Help.** Does learning prototype positions improve ProtoHedge's interpretability-performance
  frontier: higher CVaR@50% utility at the same number of prototypes, the paper's standard with
  fewer prototypes, or the standard without an opaque encoder, while each prototype stays a real
  (or nearest-real) market state?
- **When.** Is the benefit predictable before training from how badly the fixed, density-based
  bank covers the policy, and does it vanish for dense banks and flexible encoders (which would
  explain V12-V14)?

## 3. Success definitions (grounded in ProtoHedge and Deep Hedging)

Metric: the paper's (mean per-path CVaR@50% utility at the trained intercept), with empirical
CVaR50 alongside; OCE utilities are cash-invariant, so differences are indifference-price
differences. All differences are paired within replicate on common test paths.

- **Negligible margin m = 0.4% of abs(U_DH)** (BS 0.00023, SV 0.00036): what the paper calls
  negligible. Smaller effects are not important by the paper's own standard.
- **Fixed gap G(K) = U_DH - U_fixed(K); benefit B(K) = U_moving(K) - U_fixed(K).**
- **Primary (help):** at the pre-selected K* of a world, mean B(K*) >= max(m, 0.25 G(K*)),
  one-sided 90% lower bound > 0, and at least 4 of 5 development (6 of 8 confirmation)
  replicates positive.
- **Co-primary (efficiency; K is the paper's interpretability knob):** moving at K* is
  non-inferior to fixed at 2K* (margin m, one-sided 90%).
- **Secondary (transparency):** plain distance + moving at K* is non-inferior to the MLP layer +
  fixed at K* (margin m).
- **Interpretability retained:** snapping each moved prototype to its nearest real training state
  keeps at least half of B; displacement is reported relative to the bank's median spacing.
- **Reliability (descriptive):** per arm, the number of replicates within the paper's standard
  (gap no worse than 0.4%) and within 1%. Fits whose best training loss is more than 5m above
  their arm's median are flagged and reported; nothing is excluded.

## 4. Fixed design choices

- Code: the authors' TensorFlow pipeline unmodified (`protohedge-main`): worlds, gym, trainer,
  objective and checkpoint rule as in Stage 0. New layers are subclasses swapped in per process,
  as in `protohedge_repro/repro_variants.py`; the V15 code goes in a new `v15/` module.
- Layers: plain distance (primary, subject to the rule in section 0) and the released MLP layer.
- Moving prototypes: p_k = p_k(0) + s * theta_k with theta initialised at 0, so fixed and moving
  arms start from identical weights. Trained jointly from epoch 0 by the same Adam, with no trust
  radius; in the MLP layer the encoder is applied to the moved prototypes. Readouts: raw, and
  snapped to the nearest real DH-visited training state (the pool k-means uses), actions unchanged.
- Replicate = training-data seed + TensorFlow seed (DH, bank and every ProtoHedge arm redrawn).
  All arms in a replicate share data, DH, bank and seed.
- Splits: 10,000 training paths (fitting, extraction, checkpoint rule); 1,000 validation (logged);
  a new 20,000-path development set (the only data for development choices); the Stage 0
  100,000-path test sets for Stages 1-3; a new 100,000-path test seed and fresh replicates for
  Stage 4.
- Budget per fit: 800 epochs, batch 32, the paper's optimizer settings per world.

## 5. Stages and gates

### Stage 1: fixed-bank frontier and placement sensitivity (no movement)
Reuses the Stage 0 vanilla DH models and test sets of replicates paper, r1, r2; new banks from the
same DH at each K (k-means, random_state 0, nearest real state).

| | BS | SV |
|---|---|---|
| K | 10, 30, 50 (100 from Stage 0) | 50, 100, 250, 500 (MLP 500 from Stage 0) |
| Layers | plain, MLP | plain, MLP |
| Random real states instead of k-means | plain, K=30 | plain, K=100 |

45 fits. Before any training, for every bank: tail-weighted quantization error, and the
distillation gap (fit the bank's actions to the DH policy by least squares on DH-visited states,
then evaluate that policy's utility). These are the pre-registered "when" predictors.

**Gate 1:** K* per world = smallest K whose plain fixed mean gap is between 1% and 10% of
abs(U_DH) (if none, the K closest to 3%). Stop the movement-performance path if every fixed gap is
below m (no room). If random placement equals k-means within m at K* under both layers, stop and
report before continuing.

### Stage 2: movement at K* (development)
2a, mechanics pilot (BS, plain, K*, 2 replicates): step scale s in {1, 0.1}, chosen on the
development set; also checks that prototypes actually move (displacement vs spacing). 4 fits.

2b, main (both worlds, replicates paper and r1-r4):

| Arm | Purpose |
|---|---|
| fixed plain K* | primary comparator |
| moving plain K* | treatment; raw and snapped readouts |
| fixed plain 2K* | efficiency comparator |
| fixed MLP K* | transparency comparator |
| moving MLP K* | does a flexible metric absorb the benefit? (when) |
| fixed plain K*, second TensorFlow seed | optimizer-noise null for every comparison |

About 50 new fits (Stage 1 fits are reused for paper, r1, r2). **Gate 2 (go to confirmation):**
primary criterion met in at least one world, and snapping keeps at least half of B. **Stop**
movement claims if the upper 90% bound of B is below m in both worlds under both layers.

### Stage 3: when does it help (mechanism)
Moving arms (plain and MLP) at the other Stage 1 sizes, 3 replicates: about 36 fits.
Pre-registered tests: (W1) B decreases with K; (W2) B is larger under plain distance than under
the MLP layer; (W3) across the 16 world x K x layer conditions, the fixed bank's distillation gap
predicts B better (rank correlation) than log K. Mechanism readouts: where prototypes move (toward
tail-path or high-sensitivity states of the DH policy?), usage, merging, distance to real states.

### Stage 4: confirmation (frozen, run once)
Fresh replicates c1-c8 (new data and TensorFlow seeds, DH retrained), new 100,000-path test seed;
method, s, K* and analysis frozen. Arms: vanilla DH, fixed plain K*, moving plain K*, fixed plain
2K*, fixed MLP K*. 80 fits.

## 6. Compute

Measured: the running plain BS fits take 6-7 s per epoch on one thread with 8 concurrent jobs,
about 1.5 h per 800-epoch fit (Stage 0 fits under a load of 200+ took 3-3.5 h for BS and 4-7 h
for SV). Estimate per fit with up to 7 concurrent jobs
next to the ProtoRL workers: BS 1.5-2 h, SV 2.5-4 h. Totals: Stage 1 ~110 fit-hours (about 1 day),
Stage 2 ~130 (about 1 day), Stage 3 ~90 (about 15 h), Stage 4 ~200 (about 1.5 days); about 4
days of wall-clock in all, with a review point at each gate. Storage < 3 GB.

## 7. What each outcome supports

| Outcome | Claim |
|---|---|
| Gates 1-2 pass, Stage 4 confirms | Learned placement shifts ProtoHedge's interpretability-performance frontier (fewer prototypes and/or no encoder at the paper's standard), with real-state prototypes; the benefit is predicted by the fixed bank's coverage of the policy and vanishes for dense banks and flexible encoders, which explains the earlier nulls. |
| Placement matters (Stage 1) but movement does not recover it | Static, function-aware placement is the useful lever; report the frontier and the failure of gradient movement. |
| Placement never matters | ProtoHedge's encoder or kernel makes placement irrelevant; movement is redundant in this architecture. Stop the movement-performance path. |

## 8. Constraints kept

No large Cartesian grids and no extra epochs; metrics, K* rule and analysis fixed before each
stage; every replicate reported; no certified guarantees and no PPI; simulated worlds only (no
CRSP/OptionMetrics); V14 code and fingerprints untouched.
