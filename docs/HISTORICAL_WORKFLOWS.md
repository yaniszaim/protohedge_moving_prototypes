# Historical workflows (snapshot before the October 24, 2026 README update)

This preserves earlier run instructions and empirical protocol details. Statements such as "current" below describe the time of the original text, not the latest project status. Use the repository [README](../README.md) for current results and plans. Study-specific protocols and completed artifacts remain authoritative.

# Moving ProtoHedge

PyTorch research code for testing whether ProtoHedge prototypes should remain
fixed or move end-to-end by gradient descent. The primary comparison is an
exact static ProtoHedge control versus anchored trainable prototypes under the
same data, features, objective, optimizer, and initialization.

This repository also retains the original TensorFlow ProtoHedge/Deep Hedging
source as a reference. The empirical method study runs through PyTorch only.

## Latest Simulation Study: V13

Open [the V13 targeted-movement notebook](../notebooks/moving-prototypes-v13-targeted-movement-study.ipynb),
restart the kernel, and Run All. The default runs all five staged experiments:
behavior-limited movement, trial-based prototype selection, matched setback
penalties, 100-versus-500 prototypes, and exploratory context-level deployment
selection. There are 45 hedging fits across three SV seeds, with 20,000 training
paths, 800 base epochs, and 400 continuation epochs. Black-Scholes transfer is
optional and disabled by default.

V13's primary outcome is paired CVaR50 against matched static continuation.
It is a development study, not a confirmed superiority or safety claim. Its
first cells estimate runtime locally; full optimizer checkpoints support
restarting interrupted fits. Keep the notebook's pre-import thread limits.
See [V13 study details](V13_STUDY.md) for comparisons, data separation,
selector limitations, and restart instructions. The empirical protocol below
and historical V1-V12 results are separate from this new simulation study.

## Empirical Contract

The corrected real-data workflow uses one fixed call liability per episode:

- A contract ID, strike, and expiry are selected at episode inception and never
  change within that episode.
- Contract ranking uses inception information once. If that selected contract
  lacks a required future quote, the episode is discarded; the builder never
  searches for a lower-ranked contract using future quote availability.
- There are `T` hedge decisions and `T+1` spot observations.
- Spot is the primary tradable hedge. Fixed-contract option quotes are state
  variables, not a sequence of newly selected tradable options.
- The terminal claim balance is initial option premium minus terminal option
  value (or intrinsic value at expiry).
- Empirical hedge P&L is self-financing:

  `sum_t delta_t * S_t * RET_{t+1} - sum_t cost_t * |delta_t - delta_{t-1}|`,
  with `delta_{-1}=delta_T=0`, so costs include terminal liquidation.

- `RET`/`DlyRet` is CRSP total return, so the held spot position receives cash
  distributions. Price-only CRSP extracts are rejected for paper runs.

- CRSP prices retain raw and cumulatively adjusted values. Direct
  `CFACPR`/`DlyFacPrc` is used when available; otherwise the cumulative series
  is reconstructed backward from `1 + FACPR` period events. Episodes crossing
  an adjustment-factor change are excluded.

Only `protohedge.contract_episode.v3` datasets are accepted. Legacy
rolling-option `.npy` tensors and earlier corrected schemas are rejected by the loader. In particular,
`Data/NEW_PANEL` and `Data/training_paths.npy` are not valid inputs.

## Model Contract

Static ProtoHedge follows the released architecture: training-state medoids,
standardization fit on the training partition, a shared projection MLP,
unweighted squared Euclidean distance, softmax prototype responsibilities, and
bounded trainable prototype actions. Moving ProtoHedge changes only the medoid
positions from buffers to gradient-bearing parameters.

Prototype extraction enforces the requested `K` exactly; it fails rather than
silently returning fewer prototypes when the training bank has too few distinct
states. Logical vector-valued features are expanded to their full numerical
dimension before clustering.

The prototype study contains three preregistered variants:

- `proto_static`: fixed medoids and unit distance weights.
- `moving_joint`: trainable medoids with warm-up, anchoring, and normalized
  diversity regularization.
- `moving_strong_anchor`: smaller prototype learning rate and stronger anchor.

Two secondary structural controls are implemented separately from the frozen
primary comparison: `moving_projection_frozen` freezes the learned projection
when prototype movement begins, and `moving_manifold` constrains every learned
prototype to a local convex hull of training states.

Vanilla Deep Hedging is bounded with the same normalized smooth clip. Cumulative
position bounds are disabled in the primary comparison and reserved for a
separate robustness analysis.

## Evaluation Protocol

Episodes are split chronologically into `train`, `val`, `analysis_train`,
`calibration`, and `test`, with purging at every boundary. Prototype extraction
uses `train` only. Checkpointing uses `val`; model screening uses
`analysis_train`; uncertainty thresholds use `calibration`; `test` is opened
only after the candidate protocol is frozen.

The default calendar boundaries are 2016, 2019, 2022, and 2025. The final test
therefore begins in 2025, which was outside the old processed panel and avoids
reusing its previously inspected 2022-2024 holdout as confirmatory evidence.
Models are trained separately for every ticker and optimization seed; the panel
is not pooled into one network. These paper runs are empirical. Controlled
simulation is implemented as a distinct robustness study.

The WRDS IvyDB US query available for this study ends on August 29, 2025. Before
opening any corrected test outcome, the original round-number requirement of
100 test episodes was prospectively amended to require at least five
observations in the exact empirical CVaR5 tail. This implies at least 81 valid
episodes because `ceil(0.05 * 81) = 5`; XLF contributes 94. The immutable
amendment records that only quote availability and episode counts were viewed,
while every model, metric, seed, and inferential choice remained unchanged.

The frozen primary outcome is the paired moving-minus-static difference in
lower-tail CVaR5. Secondary outcomes are paired mean net gain,
premium-adjusted gross replication-error RMSE, transaction cost, and
trade-bound usage. Confidence intervals use synchronized moving-block
bootstrap samples and recompute each nonlinear CVaR term inside every draw.
Conformal calibration/test analyses use non-overlapping episodes by default.
They report both two-sided interval coverage and the one-sided upper coverage
that directly supports the unsafe-authorization guarantee. Regime specialization
is reported with chance-adjusted mutual information as well as raw NMI.

Artifacts record SHA-256 hashes for the code, corrected dataset, prototype
payload, model configuration, and state dictionary, plus the Git commit. Stale
artifacts are refused rather than silently reused.

## Run

Use Python 3.12 and install the PyTorch research dependencies:

```bash
python -m pip install -r requirements.txt
```

Raw WRDS files are expected under `Data/NEW DATA/` with one `*_crsp.csv` and one
`*_options.csv` file per ticker. They are private inputs and are not part of the
code release. The frozen confirmation requires both sources to extend through
at least August 2025 for SPY, QQQ, IWM, and XLF, and each CRSP extract must
include `RET` or `DlyRet`. When coverage is missing, the
notebook blocks that study before training rather than moving the 2025 test
boundary backward; methodology tests and readiness reporting still run.

The notebook sequence is versioned and retained for provenance:

- `v1`: first gradient-bearing prototype sanity checks.
- `v2`: initial mathematical variant comparison.
- `v3`: corrected method screen.
- `v4`: conformal and PPI feasibility work.
- `v5`: frozen corrected-data confirmation.
- `v6`: post-confirmation controls and uncertainty repair.
- `v7`: convergence, prototype-collapse, count, and matched-checkpoint controls.
- `v8`: large projection, routing, count, matched-checkpoint, and synthetic
  mechanism study.
- `v9`: exact published-protocol simulation reproduction and broad moving-model
  confirmation.
- `v10`: projection-stabilized cloned-checkpoint tuning and fresh two-world
  confirmation.
- `v11`: trust-region, matched alternating, routing-balanced, and local
  convex-hull movement with a multi-seed development gate and untouched
  confirmation seeds.
- `v12`: mechanism-guided CVaR optimization with separate prototype updates,
  sparse tail-relevant movement, gradient consensus, locally scaled trust
  regions, and a hierarchical fresh-seed confirmation gate.

The historical confirmation is
[moving-prototypes-v5-paper-study.ipynb](../notebooks/moving-prototypes-v5-paper-study.ipynb).
It writes the immutable paper
protocol and prospective readiness amendment before opening test data, builds corrected inputs if needed, runs the
methodology tests, and starts the frozen confirmation: four models, SPY/QQQ/IWM/XLF,
four seeds, `K=100`, and 110 epochs. The larger synthetic, rolling-origin,
prototype-count, bound-sensitivity, and ten-ticker stages are separately gated.
The structural projection-frozen/manifold study is also opt-in and checkpoints
to its own output directory, so it cannot change the four-model primary claim.

Its post-confirmation follow-up is
[moving-prototypes-v6-followup-validation.ipynb](../notebooks/moving-prototypes-v6-followup-validation.ipynb).
It adds two prespecified seeds, the projection-frozen and local-convex-hull
controls, seed-clustered moving-block inference, leave-one-context sensitivity,
an outcome-preserving XLF failure audit, explicit conformal eligibility, and a
secondary 2022-2025 evaluation. It targets all ten tickers and automatically
admits newly corrected datasets, but it refuses CRSP files without `RET` or
`DlyRet`; with the current raw exports only SPY, QQQ, IWM, and XLF pass that
gate. The longer window is robustness evidence, not a replacement for the
frozen 2025 primary result.

The V7 diagnostic run is
[moving-prototypes-v7-convergence-controls.ipynb](../notebooks/moving-prototypes-v7-convergence-controls.ipynb).
It never scores calibration or test:
it uses up to 250 epochs with validation-based decay and early stopping, compares
six `K=100` methods on every eligible ticker, screens `K=25/50/100/200`, and
runs adaptive- and frozen-projection continuations from the exact same converged
static checkpoints. Valid artifacts are checkpointed and reused after a restart.

The current large development run is
[moving-prototypes-v8-large-mechanism-study.ipynb](../notebooks/moving-prototypes-v8-large-mechanism-study.ipynb).
Restart the kernel and run it from the top. It retains the empirical outcome
firewall while expanding to six seeds, every eligible ticker, `K=50` and
`K=100`, learned/identity/near-identity projections, two stronger usage
penalties, a temperature control, local-convex-hull movement, and matched
continuations from exact converged static checkpoints. A reduced finalist set
is also evaluated in independent Black--Scholes and stochastic-volatility
worlds. The four expensive stages are separately checkpointed and resumable.

The simulation-first confirmation study is
[moving-prototypes-v9-exact-simulation-study.ipynb](../notebooks/moving-prototypes-v9-exact-simulation-study.ipynb).
It reproduces the published Black--Scholes and stochastic-volatility protocol,
tunes movement on validation simulations only, locks the selected setting before
independent test generation, and compares static, free-moving, projected, and
local-convex-hull prototypes. The default `large` profile uses six paired seeds,
800 confirmation epochs, and 50,000 test paths per environment; `publication`
raises this to eight seeds and 100,000 paths. Fits and evaluations are hashed,
checkpointed, and safe to resume after a kernel restart.

The focused causal follow-up is
[moving-prototypes-v10-projection-stabilized-confirmation.ipynb](../notebooks/moving-prototypes-v10-projection-stabilized-confirmation.ipynb).
It first trains ordinary static ProtoHedge, clones the exact selected checkpoint
into static and moving continuations, and freezes the learned projection in both.
Prototype actions continue training in both branches; only the moving branch has
gradient-bearing prototype positions. Validation-only simulations choose one
anchor/LR/geometry rule jointly for Black--Scholes and stochastic volatility.
The locked rule is then evaluated on eight fresh seeds and 50,000 independent
paths per world in the default `large` profile, with the original paper counts
of 100 and 500 prototypes. The notebook separately tests improvement over an
equally continued static branch and over the original 800-epoch static
checkpoint. It also writes exact-clone, frozen-projection, published-reference,
bootstrap-inference, and case-based interpretability audits. TensorFlow is not
used for final training; published TensorFlow results serve only as reference
values for validating the PyTorch baseline.

The controlled-movement follow-up is
[moving-prototypes-v11-controlled-movement-study.ipynb](../notebooks/moving-prototypes-v11-controlled-movement-study.ipynb).
It preserves V10 as a locked negative confirmation and tests four responses to
that result: hard per-prototype trust regions, action/prototype alternation with
an exactly idled static control, mild routing balance, and local convex-hull
movement. Twelve settings are screened, one representative from each family
plus a runner-up is evaluated on five promotion seeds per world, and fresh
confirmation data is opened only if a candidate clears frozen practical-effect,
seed-win, movement, and integrity gates. The default `large` confirmation uses
eight new seeds, 50,000 paired test paths per seed, the original 100/500
prototype counts, stress environments, paired bootstrap inference, and full
case-based interpretability audits. All artifacts are fingerprinted and
resumable after restarting the kernel.

The current performance-development study is
[moving-prototypes-v12-mechanism-guided-cvar-study.ipynb](../notebooks/moving-prototypes-v12-mechanism-guided-cvar-study.ipynb).
Run it with the `Python (dh)` kernel from the top. The default `large` profile
screens eleven prespecified methods on three new seeds per world, promotes six
settings to six additional seeds, and conditionally evaluates one locked model
on sixteen untouched seeds per world. Its hierarchical claim first tests
CVaR50 superiority; if that fails, it tests CVaR5 superiority subject to CVaR50
noninferiority. Both claims must hold against the matched continuation and the
original static ProtoHedge. Static controls match the objective, paths,
minibatch order, projection freeze, and action-update schedule. The notebook also exports
development contexts for a future uncertainty-controlled fallback, but keeps
confirmation contexts reserved and does not fit a conformal selector.

Synthetic work is split into two designs. The smaller shift study trains in the
base worlds and evaluates distribution shifts. The larger matched-retraining
study retrains each model under every volatility, stochastic-volatility,
regime-shift, transaction-cost, and action-bound condition. Action-bound claims
come only from matched retraining because prototype agents store their training
bounds internally.

The mathematical estimand, convex-hull construction, identifiability limitation,
conformal fallback guarantee, and formal decision to omit PPI are in
[`docs/MATHEMATICAL_METHOD.md`](MATHEMATICAL_METHOD.md).

Command-line verification is faster:

```bash
LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q
LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python smoke_test_torch.py
```

## Active Files

- `panel_data_pipeline.py`: WRDS cleaning and fixed-contract episode schema.
- `world_real_torch.py`: premium-aware self-financing empirical world.
- `agents_torch.py`: vanilla, static, and trainable-prototype agents.
- `gym_torch.py`, `objectives_torch.py`, `trainer_torch.py`: accounting,
  monetary utility, and optimization.
- `prototype_extraction_torch.py`, `prototype_loss_torch.py`: training-only
  medoids and prototype regularizers.
- `moving_prototypes_phase2_utils.py`: blinded screen and confirmation study.
- `moving_prototypes_v7_utils.py`: analysis-only convergence, collapse/count,
  and matched-checkpoint development study.
- `moving_prototypes_v8_utils.py`: large analysis-only projection/routing grid,
  robust decision audit, matched controls, and synthetic mechanism study.
- `moving_prototypes_v9_utils.py`: exact-protocol simulation tuning,
  confirmation, stress evaluation, interpretability audits, and paired inference.
- `moving_prototypes_v10_utils.py`: cloned-checkpoint projection-stabilized
  tuning, fresh two-world confirmation, and claim-level evidence gates.
- `moving_prototypes_v11_utils.py`: controlled-movement model search, matched
  alternating controls, conditional fresh confirmation, and publication gates.
- `moving_prototypes_v12_utils.py`: mixed-CVaR, sparse/consensus-gradient
  development, hierarchical locked confirmation, and uncertainty-ready exports.
- `paper_study_torch.py`: frozen confirmation, paired block inference,
  mechanism analysis, conformal validation, and robustness wrappers.
- `conformal_protohedge_utils.py`: purged splits, diagnostics, and uncertainty.
- `tests/`: executable methodology invariants.

## Provenance

The work extends ProtoHedge and the Deep Hedging implementation by Hans Buehler
and contributors. See `LICENSE` for the MIT license.

