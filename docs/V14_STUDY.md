# V14: controlled movement and conditional deployment

**Completed November 7, 2026:** 140 model fits, 2,400 selector contexts, and 12,000 committed batches. The main notebook contains Parts A-C and the historical disk interruption; the recovery notebook completed D/E. Read the [results review](reports/v14-2026-11-07/RESULTS_INTERPRETATION.md) before planning another run. This remains development evidence, not final confirmation.

For reproduction, open `notebooks/moving-prototypes-v14-controlled-movement-deployment.ipynb`, restart the kernel, and inspect setup/timing before Run All. The default `large` profile runs the full five-part study. A fresh clone has compact result tables but not the local model checkpoints required by the recovery notebook.

## Workload

- Four fresh SV seeds: 141003, 141009, 141017, 141029. A scan of previous saved protocols found no uses of these seeds before implementation.
- Six counts: K=50,100,150,250,350,500; A/B use K=100.
- Per seed: 20,000 training paths, 8,000 validation paths, 100,000 paired development-evaluation paths, and 5,000 explanation-audit paths.
- 800 base epochs and 400 continuation epochs. Validation and restart checkpoints every five epochs. The initial static checkpoint remains eligible; failures/fallbacks are never removed from the seed count.
- 120 hedging fits if the selected method uses ordinary static; 140 if accepted-update controls are required at all sizes. Shared bases and K=100 continuations are reused.
- Four policy pairs, each with 200 predictor-fitting, 200 calibration, and 200 evaluation contexts. Five independent 10,000-future batches give 50,000 paired futures per context: 2,400 contexts and 120 million simulated market futures, evaluated by both policies.

The runtime cell measures this machine before fitting and includes probe-acceptance and context-forward costs in a deliberately broad estimate. It is not a runtime promise. Clustering, bootstrap, behavior checks, disk speed, and thermal throttling add variability. The context stage is substantial even though it trains no new hedging networks. Keep the computer awake, for example by running `caffeinate -i` in a separate terminal while the notebook runs.

A local large-profile throughput probe on October 25 estimated **130-544 continuous hours (approximately 5-23 days)**. It timed minibatches and forward passes, not complete scientific fits, so treat this as a planning range rather than a measured study duration. Run only through the timing cell first if you want to review the estimate before starting Part A. The default Run All proceeds into the full study without a second confirmation prompt.

## Stages and comparisons

| Part | Intervention | Control and selection |
| --- | --- | --- |
| A | Joint prototype-weight JS and trade RMS limits, two budget fractions | Static, reference movement, old tight action-only cap; choose the new budget using four-seed validation |
| B | Exact candidate acceptance/rollback, full step or one half retry | Old tight-plus-trial mask, accepted-static, accepted-moving; choose A/B using each method's matched static comparator |
| C | Six-size curve for the locked new method | Ordinary static, reference movement, and accepted-static where needed; lock selector K using validation before holdout evaluation |
| D | Leave-one-pair-out benefit prediction | Fit on three pairs; calibrate and evaluate on disjoint contexts of the fourth; market-only, prototype, disagreement, and fixed-policy rules |
| E | One-versus-five-batch labels and finite-grid risk calibration | Point rules, residual bounds, and conservative estimated-label risk testing; report authorization and pooled deployed CVaR separately |

Primary objective is CVaR50, not V12's hybrid CVaR50/CVaR5 objective. The anchor weight is 0.01; gradient-derived motion stays within radius 0.0025 of standardized training anchors, with at most 32 simultaneously active prototypes. The shared comparison map is frozen in continuations. The new budgets use the median positive changes from 32 restored training-only proposals; numerical floors and backtracking are logged.

B's transaction covers eight action minibatches and the scheduled prototype step. It tests the actual resulting policy on two independent 2,048-path training-only probes, requiring nonnegative CVaR50 effects on both and a positive pooled effect. A half retry is allowed, with no further search on those probes. Rejection restores policy state and both Adam optimizers. Accepted half steps retain proposal moments; this explicit convention is shared by accepted-static/moving, and does not claim a policy-improvement theorem. Proposed, evaluated, and accepted state hashes are logged.

The old trial-mask arm refreshes a mask rather than committing the evaluated displacement; that difference is intentional. Native financial accounting and the V13 reference implementation are unchanged. Nonpersistent gradient scales remain configured across base loads, with an explicit V14 integrity check.

## Separation and inference

Train paths and newly generated training-only probes drive updates. Validation alone picks checkpoints, movement rules, and K. Paired holdout evaluations occur after locking those choices. Train/validation plots show the same fixed-checkpoint empirical CVaR; raw hedged, unhedged, anchor, and total objectives are also logged. The holdout is a selected-checkpoint point, not a curve used to choose epochs.

Path bootstrap intervals condition on trained models. Four seeds do not justify treating millions of simulated futures as independent fitted-policy evidence. Per-seed results and leave-one-seed-out summaries are exported; final confirmation remains separate.

Selector features exclude hidden simulator parameters and future outcomes. Predictor transfer uses three other policy pairs, but calibration uses the held-out pair's own separate calibration contexts. This is not zero-label transfer. An unchanged candidate is explicitly flagged as static-policy selection, not evidence about beneficial movement.

## Risk statement

The desired target is `P(authorize AND true context CVaR50 disadvantage > tolerance)`, with tolerance zero and target 0.10. It differs from harm conditional on authorization and from pooled portfolio CVaR.

The finite grid uses thresholds fixed from fitting scores, calibration-only simultaneous binomial bounds (Bonferroni across thresholds, predictors, and precision levels), and a conservative label marking a context harmful whenever its bootstrap upper disadvantage bound permits harm. This provides an estimated-label experiment; bootstrap uncertainty is not a finite-sample population-CVaR theorem. Outputs always set `certified_risk_guarantee=False`. The notebook does not manufacture a formal guarantee by clipping unbounded gains or treating noisy labels as exact.

The primary planned selector is prototype-informed ridge with the risk grid. Other predictors are development ablations. Report estimated harmful authorization, possibly harmful authorization, authorization rate, conditional harm, and the actual concatenated-gain strategy CVaR. Do not average context CVaRs as a substitute for pooled strategy CVaR. With too few calibration contexts, conservative rules may authorize nothing; that is explicit, not silently skipped.

## Restart and safety

For the November 6 `No space left on device` interruption in Part D, use
[the D/E recovery notebook](../notebooks/moving-prototypes-v14-resume-selector.ipynb).
Restart or shut down the original kernel to release its study lock, free
5-10 GB if possible, then use a fresh kernel and Run All in the recovery
notebook. It opens the exact existing `large/4544f72040e0` run, not a new
fingerprint. It never calls training or Parts A-C.

The November 6 pre-resumption audit verified 140 model checkpoints, 1,425 completed
contexts, and 7,128 committed batches. The interrupted context is
`selector/seed_141017/calibration/context_0025`, with batches 0, 1, and 2
already saved. The selector resumed from the missing fourth batch. The final
November 7 audit verified all 2,400 contexts and 12,000 committed batches;
there are no unfinished contexts remaining. No completed data was deleted.

The storage-only `moving_prototypes_v14_recovery.py` helper leaves the
scientific source fingerprint unchanged. It checks hashes and room for the
remaining output plus a 2 GiB reserve, and checks free space before new batch
writes. All original configuration, code, cache, and process-lock guards
remain enabled. If other applications fill the disk again, free unrelated
space and rerun the recovery cell; do not delete results or bypass guards.

Recovery verification: 26 tests passed (9 recovery tests and 17 existing V14
tests). A simulated full-disk failure after three saved batches resumed only
the missing batches; saved hashes and timestamps were preserved. The production
scientific code hash still matches its original protocol. The recovery test did
not resume or modify the production run.

Outputs use `.deephedging_real_runs/moving_prototypes_v14/<profile>/<fingerprint>/`. Configuration and relevant source files are hashed. Completed fits validate their request/checkpoint hashes; contexts validate batch hashes. A kernel restart restores current/best parameters, Adam moments, RNG states, calibrated budgets, masks, logs, and checkpoint-selection state. Contexts resume at the last completed 10,000-path batch. A process-level lock prevents simultaneous writers to one root and releases automatically when the process dies.

Run All with unchanged code/configuration to resume. Do not delete artifact roots or change hyperparameters midway. Source changes intentionally produce a new fingerprint and prevent mixing runs. The first cell must run before scientific imports; after a kernel restart it also discovers the repository from the working directory, its parents, `PROTOHEDGE_REPO_ROOT`, or the usual project directory in the user's home.

To exercise engineering only, set `MOVING_PROTOHEDGE_V14_PROFILE=smoke` before launching the kernel. This still visits all four seeds, six sizes, and five stages but uses tiny data/epochs. Smoke results are not research evidence. The preserved notebooks now contain execution outputs and default to `large`.

## Outputs

Main: `metrics.csv`, `summary.csv`, `paired_seed_effects.csv`, `validation_holdout.csv`, `leave_one_seed_out.csv`, `selector_results.csv`, `selector_predictions.csv`, `selector_diagnostics.csv`, `selector_calibration_grid.csv`, `selector_validity.json`.

Per fit: `metadata.json`, `request.json`, `gym_state.pt`, `resume.pt`, `training_trace.csv`, `update_audit.csv`, `budget_calibration.csv`, and old-mask `prototype_trials.csv` where relevant. Figures: `validation_holdout.png`, `prototype_size_sweep.png`, `selector_tradeoffs.png`.

V14 checks are in `tests/test_moving_prototypes_v14.py`. They cover matched loss/budgets, exact proposal identity, rollback, resume, behavior limits, unchanged calibration state, selector isolation, pooled CVaR, conservative small-sample behavior, protocol guards, and notebook validity. The historical V13 test requiring empty notebook outputs is not run by this notebook; historical results are preserved.

## Implementation verification

The October 25 implementation check passed 17 V14 tests and 10 applicable V13 regression tests. A fresh Jupyter kernel, launched from the `notebooks/` directory, completed every notebook cell under the reduced smoke profile: 120 small fits and 96 contexts, including tables and figures. A second fresh-kernel Run All reused the results without training new fits and preserved all 600 model-checkpoint/context-batch hashes. Exact interrupted-fit resumption is tested for the joint-budget, accepted-static, accepted-moving, and historical action-cap branches. The six-size comparison mapping is checked for both possible selected methods.

These implementation checks validate execution and selected invariants, not statistical power, absence of overfitting, or superiority. The full research profile subsequently completed; see the results review. Previously recorded hashes for 105 historical code/notebook and other preserved files were unchanged at the implementation check.
