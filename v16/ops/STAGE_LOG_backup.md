# V16 stage log

Plan: `docs/V16_EXPERIMENT_PLAN.md` (draft v2 of 2026-11-19). Code: `v16/v16.py`, `v16/queue_runner16.py`,
`v16/start_queue16.py`. Artifacts: `.deephedging_real_runs/v16/`. V15 artifacts are read only. Every
heading is timed with `date` before it is written. Each rule is logged before the data it governs
exist.

## 2026-11-19 12:50 - plan approved; resources; rules for every phase

**Approval (user, 2026-11-19).**
- Plan v2 is approved as written.
- 3 cores: at most 3 concurrent compute processes.
- E2 and E3 wait until Phases 0-5 are done. They may then run as a final confirmation, chosen from the
  results of Phases 0-5.
- The runs go continuously until finished. The laptop may sleep at any time, which pauses them.

**Runner** (`start_queue16.py`, `queue_runner16.py`):
- cap of 3;
- the runner is a child of `caffeinate -i`, which prevents idle sleep on battery and on power. Closing
  the lid still sleeps the machine and pauses everything until wake;
- the runner stays alive between phases;
- a job killed by a crash or reboot is marked `interrupted` and rerun from scratch. Its partial arm
  directory is moved to `_interrupted/`; nothing resumes from a trainer cache;
- a job that finished, or failed, is never rerun under the same name.

**Data separation, all phases.**
- **Training:** the replicate's world (10,000 paths). **Validation:** the trainer's clone (1,000
  paths). Its seed is drawn exactly as the authors' code does it, recorded per arm, and checked again
  at evaluation.
- **Training data only:** banks, least-squares labels, own-state pools, the teacher-free pool and the
  lambda selection use training states only. Those are DH-visited, policy-visited or delta-hedge
  states on the training paths.
- **Development decisions** use the dev set: seeds 20261121 (BS) and 20261122 (SV), 20,000 paths.
- **Reported numbers:**
  - Stage 0 test sets (20261111/12) for the development and cost replicates;
  - 20261131/32 for c1-c8;
  - new seeds 20261141/42 for c9-c16, used only in Phase 5.
  - Every evaluation asserts that its seed differs from the replicate's training and validation
    seeds.
- **Weights:** the paper's rule (lowest training loss) is primary. Best-validation weights are a
  readout only, used to measure overfitting.

**Failures and audits.**
- Every failed job is inspected. It is rerun only under a new name, after its cause is found and
  logged.
- A stall (best training loss above the condition median + 5 m) is flagged and reported, never
  excluded.
- An audit runs at every gate and at the end of each phase:
  - failed and missing outputs, NaNs, stalls;
  - train minus test against DH's;
  - seed separation;
  - that banks and labels came from training states;
  - weight-loading checks (labels and scalars exact, positions equal the bank).

**Phase 0.3, faithfulness on c1-c8. Registered before anything is computed on them.**
- **Tests:** the empirical-validation paper's X1a-X1e, with identical definitions
  (`~/deephedging/scripts/revision/rev_faithful.py`). They are re-implemented for the TF models and
  checked against that code on a shared synthetic case. Additions:
  - distance to the nearest real state;
  - labels outside DH's action range;
  - cross-seed agreement of the prototype sets.
- **Rollout-based parts** use the first 20,000 paths of the confirmation test set.
- **Predictions (BS),** each in at least 6 of 8 seeds:
  - **Matched performance,** snap-refit K=30 (V15 `plain-snap-k30-fix`) against fixed K=100
    (`plain-kmeans-k100-fix`):
    - (i) lower X1c self-consistency error;
    - (ii) fewer labels outside DH's action range;
    - (iii) lower X1a top-3 reconstruction error.
  - **Equal K = 50,** snap-refit (`plain-snap-k50-fix`) against fixed (`plain-kmeans-k50-fix`):
    - (iv) lower X1c error;
    - (v) fewer labels outside the range.
  - The warm refit (`plain-snapw-k50-fix`) is reported next to it.
- **SV:** reported only.

**Phase 1** (SV K=50, dev seeds paper and r1-r4):
- **Arms:** {fixed, moving} x {LS init off/on} x {unweighted, learned per-feature weights}. The V15 arms
  are the off/off cell.
- **Variant rule:** the variant with the highest mean moving dev-set gap, among variants whose moving
  arm meets the V15 Gate 2 primary rule against its own fixed twin (dev set).
  - **Tie:** within 0.1 m of the best takes the simpler variant, in the order (std, unw) < (ls, unw) <
    (std, fw) < (ls, fw).
  - **None qualifies:** (std, unw).
- **Gate S:** the chosen moving arm's dev-set gap is at least -1% in at least 4 of 5 seeds.
- **Follow-ups,** with the chosen variant: c1-c8 at K=50, fixed and moving; paper, r1 and r2 at K=100.
  If the chosen variant is V15's, the existing V15 arms are used and nothing is retrained.

**Phase 2** (static placement):
- **Lambda in {0.5, 1, 2},** per world and K: the highest mean distilled dev gap, from the bank
  diagnostic, before any hedging fit. A tie goes to the lambda closest to 1.
- **The better static bank** per (world, K) has the higher mean fixed-arm dev gap; ties go to pak.
  The SV static arms use the Phase 1 variant.
- **Reported, no gate:**
  - snap-refit (k-means start) against the best static bank: superior if lower90 > 0, non-inferior if
    > -m;
  - moving from the static bank against its own twin: V15 Gate 2 primary rule.
- **Interpretation** as in the plan, section 5.

**Phase 3** (BS spot cost 0 and 0.002; replicates k0- and k20- of paper, r1 and r2):
- Same price paths as the base replicates; only the cost changes.
- The resolution diagnostic and the predictions P1-P4 are fixed in a later entry. That entry comes
  before any Phase 3 ProtoHedge fit, which waits on a `p3-predict` job. DH agents and banks may start
  now.

**Phase 4** (BS; SV only if Gate S holds):
- **4a:** own-state warm refit against DH-state warm refit (`snapw`), at K=30 (paper, r1, r2) and K=50
  (paper-r4), dev set. Non-inferior if lower90 of the paired difference > -m at both K. Then Phase 5's
  final real-state model is `own`; otherwise `snapw`.
- **4b:** `tfown` against `snapw`, same rule. If it holds, the teacher-free arms enter Phase 5.

**Phase 5** (c9-c16: world seeds 1209-1216, TF seeds 2209-2216; test seeds 20261141/42):
- Arms as in the plan, section 8.
- Primary per world: the final real-state model against its fixed twin, by the V15 Gate 2 primary rule
  (6 of 8).
- The comparison family and the Holm correction are fixed in a later entry, before any Phase 5 arm is
  evaluated. DH agents and banks may start now.
- Lambda for c9-c16 is the development choice (`select pak5`); nothing is re-selected on c9-c16.

## 2026-11-19 13:00 - Phase 3 diagnostic and predictions P1-P4 (before any Phase 3 data); code checks; launch

**Resolution diagnostic** (`v16.py resdiag`), fixed now:
- R_norm is computed over 5,000 DH-visited training states of the replicate (rng 12345). It is the
  mean of the local DH policy sensitivity times the distance to the nearest prototype, over the SD of
  DH rebalancing trades.
  - The sensitivity is the norm of the slope of a local linear fit of DH's actions on the 256 nearest
    visited states, over all features: V15's `_local_field`.
  - The distance is in standardized units.
- The market-feature version is reported, not used.

**Phase 3 predictions,** registered now. `p3-predict` writes the diagnostic's values and the
predicted order before any Phase 3 ProtoHedge fit, which waits on it.
- **Setting:** cells (cost 0, cost 0.002) x (K=10, K=30). B is moving minus fixed twin on the test set
  (the Stage 0 test seed, with that world's cost), averaged over paper, r1 and r2.
- **P1:** B(K=10) > B(K=30) in each cost world.
- **P2:** the Spearman correlation between the cell means of R_norm and of B over the 4 cells is at
  least 0.8 (at most one adjacent swap). The same statistic for -log K and for the distillation gap is
  reported as a rival.
- **P3:** in each cost world, the mean over seeds of the moving K=10 arm's `frac_sens_market_increased`
  is above 0.5 (`v16.py mech`).
- **P4:** the sign of B(cost 0.002, K=30) - B(cost 0, K=30) equals the sign of the corresponding R_norm
  difference.
- **Also reported:** the delta hedge against DH in each cost world.

**Code checks** (smoke root, 300 paths, 2 epochs; selection rules tested on fabricated rows):
- Every command and arm type ran: new banks, LS init, weighted distance, warm starts, own-state and
  teacher-free banks, c9 and cost-world DH, faithfulness, resdiag, delta, mech.
- **Two bugs found and fixed before any real job:**
  - the Phase 4 selection wrote its file under the wrong name;
  - the faithfulness edits (top-k, drop) were not seen inside the gym's compiled graph. They are now
    graph variables, used only in evaluation; training layers have no edit ops.
- **Verified:**
  - LS labels load to 1e-6;
  - warm starts are exact;
  - V15 weights load into the V16 layer, with the identity check at 7e-7;
  - the cost worlds keep the base replicate's price paths, with cost exactly 0 or 10x;
  - V16's validation paths are identical to V15's.

**Queue at launch:** Phase 0, Phase 2, Phase 1, Phase 4 (BS), the Phase 1/2/4 selections and
follow-ups, Phase 3 and the Phase 5 DH agents and banks. Phase 5 arms are added after their analysis
entry.

## 2026-11-19 13:03 - Phase 5: arms, evaluation and the comparison family (before any Phase 5 fit)

**Arms per replicate, c9-c16.** All train on that replicate's own data and banks, from its own DH
agent.
- **BS:**
  - fixed k-means K=10, 30 and 100;
  - moving k-means K=10 and 30;
  - the final real-state model at K=10 and K=30 (`final` = the Phase 4a selection), on the snap bank
    of that replicate's moving arm;
  - the best static bank at K=30 (Phase 2 selection, with lambda frozen from development by
    `select pak5`);
  - teacher-free moving K=30 and own-state refit, only if Phase 4b passes.
- **SV:** all at the Phase 1 variant unless stated:
  - fixed and moving k-means K=50;
  - the final real-state model at K=50;
  - the best static bank at K=50;
  - fixed plain k-means K=500, unweighted, the paper's SV size;
  - fixed MLP k-means K=100.

**Evaluation:** the `confirm2` set (seeds 20261141 BS and 20261142 SV, 100,000 paths). It has not been
used before.

**Primary per world:** the final real-state model against its fixed k-means twin (BS K=30, SV K=50).
This uses V15's Gate 2 primary rule with 6 of 8.

**Superiority family:** one-sided paired t over the 8 seeds, Holm within each world.
- **BS:**
  - S1: final 30 - fixed 30;
  - S2: final 30 - best static 30;
  - S3: final 30 - fixed 100;
  - S4: moving 10 - fixed 100;
  - S5: final 10 - fixed 10.
- **SV:**
  - S1: final 50 - fixed 50;
  - S2: final 50 - best static 50;
  - S3: final 50 - fixed plain 500.

**Non-inferiority** (lower90 > -m, reported):
- BS: final 30 against fixed 100; final 10 against fixed 100; teacher-free own-state 30 against final
  30, if run.
- SV: final 50 against fixed MLP 100.

**Also reported:**
- within-0.4% counts for every arm;
- the faithfulness predictions (i)-(iii) re-tested on c9-c16 (final K=30 against fixed K=100, at
  least 6 of 8);
- best-validation readouts;
- the audit.

## 2026-11-19 13:06 - queue complete through Phase 5; SV Phase 4 rule; final pre-launch checks

- **Queue:** 640 lines, all phases. Choices that depend on a gate resolve at run time from the
  selection files: `auto` variant, `beststatic`, `final`, and the teacher-free skip.
- **SV Phase 4,** if Gate S holds (known at `p1-select`): SV 4a/4b arms are added then, with an SV
  Phase 4 selection. Phase 5's SV final-bank jobs are made to wait for that selection.
  - If Gate S fails, SV Phase 4 does not run. SV's final real-state model is `snapw`, as in V15.
- **Checks:**
  - **One core per job:** the runner sets OMP/MKL/OpenBLAS/Accelerate to one thread. The first bank
    job had used 5.6 cores through scikit-learn's k-means.
  - **Interruption handling, tested for real:** the runner was stopped and restarted once at 13:01.
    The three running jobs were marked `interrupted` and rerun; finished banks were reused.
  - **Faithfulness smoke-tested on V15 models:** MLP K=50, moving K=30 and SV warm refit, with
    identity checks at 1e-6.

## 2026-11-19 13:48 - Phase 2 lambda selections (registered rule, applied by `select pak`)

The chosen lambda per world and K, with the mean distilled dev gap per lambda (% of abs(U_DH)):

| condition | chosen lambda | 0.5 | 1 | 2 |
|---|---|---|---|---|
| BS K=10 | 2 | -23.51 | -9.37 | -6.86 |
| BS K=30 | 2 | -0.78 | -0.79 | -0.46 |
| BS K=50 | 1 | -0.05 | -0.03 | -0.09 |
| SV K=50 | 2 | -4.10 | -1.69 | -1.46 |
| SV K=100 | 2 | -0.59 | -0.55 | -0.44 |

- **Reading, not a rule:**
  - The policy-aware banks distill far better than V15's k-means banks. At BS K=30 they are at -0.5%,
    against -15% to -23% for k-means. At SV K=50 they are at -1.5%, against -8.2% (replicate paper).
  - The Phase 2 question is therefore a strong test.
- **First fixed fits (BS K=10, test set):** pak -5.26% (paper) and -4.42% (r1); kcenter -27.04%
  (paper). V15 had fixed k-means K=10 at -20.7% and moving K=10 at +0.07% (dev seeds, test set).
- Nothing changes in the queue.

## 2026-11-19 20:50 - Phase 0.3 as registered: all five predictions hold; a sampling flaw found; correction registered before it runs

**As registered** (first 20,000 confirmation paths). `analysis16.py p0` writes
`summary/p0_faithful_c1c8.json`. Each prediction holds in 8 of 8 seeds:

| prediction | metric | snap-refit | fixed | lower in |
|---|---|---|---|---|
| (i) K=30 against fixed K=100 | X1c self-consistency error / s | 1.316 | 5.507 | 8/8 |
| (ii) K=30 against fixed K=100 | labels outside DH's range | 0.088 | 0.453 | 8/8 |
| (iii) K=30 against fixed K=100 | X1a top-3 reconstruction error / s | 0.634 | 2.092 | 8/8 |
| (iv) K=50 against fixed K=50 | X1c self-consistency error / s | 1.476 | 4.971 | 8/8 |
| (v) K=50 against fixed K=50 | labels outside DH's range | 0.078 | 0.270 | 8/8 |

**The flaw.** The simulator sorts paths by terminal spot: the 100,000 confirmation paths are in
ascending order, with first and last terminal spot 0.58 and 1.72. So the registered "first 20,000
paths" are the lowest 20% of outcomes: mean terminal spot 0.83, against 1.00 over all paths.
- **Unaffected:** (ii) and (v), which use DH's action range on the training states.
- **Affected:**
  - (i) and (iv) only through the normalising output SD;
  - (iii), the top-3 rollout and drop-one harms, and X1b and X1e: all state-level and rollout
    readouts.
- **Example:** on these paths fixed k-means K=30 is at -39%, against -18.8% on all 100,000 (c1).
  The code is right: it matches V15's per-path utilities exactly.
- **Not affected:** V15's and V16's performance evaluations always use complete sets.

**Correction, registered now, before it runs.**
- Every Phase 0 faithfulness readout is rerun on a uniformly random 20,000 confirmation paths: seed
  20261119, without replacement, the same paths for every arm. Jobs `p0r-faithful-*`; output
  `faithful/<arm>_rand.json`.
- Predictions (i)-(v) are re-tested with the same rule.
- **Both versions are reported.** The random-subsample version is the one the paper uses; the
  as-registered version is disclosed next to it.
- **Phase 5's** faithfulness readouts use the random subsample (now the default), decided before any
  Phase 5 data.


## 2026-11-19 22:22 - Phase 0.3 corrected (random 20,000 paths): all five predictions hold, 8 of 8

The random subsample is representative. Its gaps match the full confirmation set: fixed k-means
K=30 is at -17.85%, against -17.91% on 100,000 paths; moving K=50 at +0.23%, against +0.24%.
`analysis16.py p0 rand` writes `summary/p0_faithful_c1c8_rand.json`.

| prediction | metric | snap-refit | fixed | lower in |
|---|---|---|---|---|
| (i) K=30 against fixed K=100 | X1c self-consistency error / s | 1.245 | 5.200 | 8/8 |
| (ii) K=30 against fixed K=100 | labels outside DH's range | 0.088 | 0.453 | 8/8 |
| (iii) K=30 against fixed K=100 | X1a top-3 reconstruction error / s | 0.701 | 2.728 | 8/8 |
| (iv) K=50 against fixed K=50 | X1c self-consistency error / s | 1.396 | 4.744 | 8/8 |
| (v) K=50 against fixed K=50 | labels outside DH's range | 0.078 | 0.270 | 8/8 |

**Also reported** (BS, means over c1-c8; no prediction attached). Fixed K=100 first, then snap-refit
K=30:
- top-3 weight share: 0.24 against 0.59;
- effective prototypes per decision: 31.7 against 8.9;
- top-3 rollout, relative change in utility: 1.06 against 0.16. Three prototypes alone do not
  reproduce the fixed model's hedge;
- top-1 unchanged under 10% market noise: 0.76 against 0.86;
- usage-harm Spearman (necessity): 0.43 against 0.39. Both pass "the most-used prototype hurts most
  when dropped" in 8 of 8.

**Random static banks** show the same failure as fixed k-means at K>=50: self-consistency error
5.2-6.0 and 36-39% of labels outside DH's range.

**The MLP layer (BS K=50)** has plausible labels (0.3% outside) and a low self-consistency error
(0.67). It fails similarity, though: its top-weighted prototype is the nearest in visible features in
only 32% of decisions. That agrees with the empirical-validation paper. Its mean gap here is -10.3%,
driven by training failures.

**SV:** reported only.
- The warm refit's self-consistency (1.25) is no better than fixed K=50's (1.10). Moving is at 0.86.
- About 40% of labels fall outside DH's range for every SV model. This metric does not discriminate
  in SV, as expected with two instruments.

**Reading:**
- Claim B holds on held-out seeds in BS, with large margins.
- Fixed ProtoHedge at the paper's size reaches its performance through implausible, cancelling labels.
  Learned placement reaches the same performance with real-state prototypes whose labels are the
  trades they explain.
- SV shows no faithfulness gain.


## 2026-11-20 15:51 - Phase 1 decision (registered rule, `select p1` at 15:35): V15 variant; Gate S fails

**Rule outcome** (dev set, SV K=50, 5 seeds; B is moving minus its own fixed twin, in m):

| variant | moving meets the primary rule | B | lower90 | positive | moving mean dev gap | within 1% |
|---|---|---|---|---|---|---|
| (std, unw), V15 | yes | +7.36 | +4.76 | 5/5 | -1.31% | 1/5 |
| (ls, unw) | yes | +4.92 | +1.02 | 4/5 | -1.49% | 2/5 |
| (std, fw) | no | +0.77 | -4.38 | 3/5 | -3.50% | 3/5 |
| (ls, fw) | no | -0.56 | -1.94 | 2/5 | -0.96% | 3/5 |

- **Choice: (std, unw).** It has the best moving gap among the variants that meet the rule. **Gate S
  fails:** 1 of 5 seeds is within 1%.
- **Consequences, as registered:**
  - The Phase 1 follow-ups and the Phase 2 SV static arms use V15's variant. The c1-c8 and K=100
    follow-ups are V15 arms already, so nothing is retrained.
  - SV Phase 4 does not run. SV's Phase 5 final real-state model is `snapw`.
  - SV is reported as a relative gain with a stated limitation.

**Test-set readout** (descriptive; mean over 5 dev seeds, % of abs(U_DH)):
- fixed: -4.63 (V15), -3.99 (ls), -4.22 (fw), **-1.06 (ls, fw)**;
- moving: -1.56 (V15), -1.84 (ls), -3.57 (fw), -1.33 (ls, fw).

**Reading, not a rule:**
- The best transparent SV model is **fixed** with LS init and learned feature weights (-1.06%; 2 of 5
  within 1%, 1 within 0.4%). Moving adds nothing on top of it.
- A learned (transparent) metric buys what movement buys. This agrees with W2 and the resolution
  account.
- Learned weights without LS init are unstable: replicate paper is at -12% (fixed) and -16% (moving).
- **Feature weights learned, means:**
  - the second instrument's holding is up-weighted (2.0-18.1);
  - its price is down-weighted (0.1-0.4);
  - so the kernel learns that the variance hedge's position matters and its price hardly does.


## 2026-11-20 22:53 - Phase 4 decision (registered rule, `select p4` at 22:43): own-state and teacher-free both pass

Dev set, BS; paired differences in m (0.4% of abs(U_DH)). Non-inferior if lower90 > -1 m:

| test | K | mean | lower90 | positive | non-inferior |
|---|---|---|---|---|---|
| own-state refit - DH-state warm refit (snapw) | 30 | -0.16 | -0.18 | 0/3 | yes |
| own-state refit - snapw | 50 | +0.01 | -0.01 | 4/5 | yes |
| teacher-free own-state refit (tfown) - snapw | 30 | -0.14 | -0.26 | 0/3 | yes |
| tfown - snapw | 50 | -0.03 | -0.05 | 1/5 | yes |

**Outcomes, as registered:**
- 4a passes, so Phase 5's BS final real-state model is `own`: prototypes snapped to states the
  hedger itself visits.
- 4b passes, so the teacher-free arms enter Phase 5.
- SV final stays `snapw` (Gate S failed).

**Test set, descriptive** (dev seeds; % of abs(U_DH); within 0.4%):

| model | K=30 | K=50 |
|---|---|---|
| own-state refit | +0.11 (3/3) | +0.21 (5/5) |
| teacher-free: fixed tfk bank | -18.1 (0/3) | -2.4 (0/5) |
| teacher-free: moving | +0.17 (3/3) | +0.20 |
| teacher-free: own-state refit | +0.12 (3/3) | +0.18 |

**Reading:** the DH-dependence of ProtoHedge's prototype pipeline is not needed in BS. Starting from
the delta hedge's states, movement and own-state snapping reach the same level as the DH-seeded
pipeline, within 0.3 m. The differences that remain are small and mostly negative at K=30.


## 2026-11-21 03:27 - Phase 2 complete (registered rules; `select p2static` at 2026-11-20 23:14, `analysis16 p2` at 2026-11-21 03:24)

**Static bank choice** (mean fixed-arm dev gap, % of abs(U_DH); the higher one wins, ties go to pak):

| condition | pak | kcenter | choice |
|---|---|---|---|
| BS K=10 | -5.26 | -28.61 | pak |
| BS K=30 | -0.45 | -0.68 | pak |
| BS K=50 | -0.03 | +0.07 | kcenter |
| SV K=50 | -5.39 | -11.53 | pak |
| SV K=100 | -1.94 | -6.08 | pak |

**(a) Snap-refit (warm, k-means start) minus the best static bank.** In m, as mean (lower90, positive
seeds). Superior if lower90 > 0; non-inferior if lower90 > -m.

| condition | dev | test | verdict (dev and test) |
|---|---|---|---|
| BS K=10 | +10.65 (+7.67, 3/3) | +11.02 (+7.77, 3/3) | superior |
| BS K=30 | +1.45 (+1.13, 3/3) | +1.39 (+1.08, 3/3) | superior |
| BS K=50 | +0.29 (+0.18, 5/5) | +0.40 (+0.26, 5/5) | superior |
| SV K=50 | +9.38 (-3.71, 3/5) | +10.04 (-3.78, 4/5) | neither |
| SV K=100 | -1.36 (-5.43, 1/3) | -0.68 (-3.96, 1/3) | neither |

- The cold snap-refit gives the same verdicts in BS.
- In SV the cold snap-refit is at -3.15 m (dev) and -3.06 m (test) at K=50, neither. At K=100 it is
  non-inferior: +0.65 m (lower90 -0.45) on dev and +0.54 m (lower90 -0.39) on test.

**(b) Moving from the best static bank minus the same bank fixed** (V15 Gate 2 primary rule):

| condition | dev | test | primary rule (dev / test) |
|---|---|---|---|
| BS K=30 (pak) | +1.62 (+1.26, 3/3) | +1.51 (+1.16, 3/3) | met / met |
| BS K=50 (kcenter) | -0.07 (-0.19, 3/5) | +0.20 (+0.09, 4/5) | not met / not met (mean below m) |
| SV K=50 (pak) | +11.94 (+0.27, 5/5) | +12.98 (+0.26, 5/5) | met / met |

**Within 0.4% of DH** (test; count and mean gap):

| condition | best static | snap-refit (warm) | moving (k-means) | moving (from static) |
|---|---|---|---|---|
| BS K=10 | 0/3 (-5.31%) | 1/3 (-0.90%) | 3/3 (+0.07%) | not run |
| BS K=30 | 2/3 (-0.40%) | 3/3 (+0.16%) | 3/3 (+0.19%) | 3/3 (+0.21%) |
| BS K=50 | 5/5 (+0.05%) | 5/5 (+0.21%) | 5/5 (+0.22%) | 5/5 (+0.13%) |
| SV K=50 | 0/5 (-5.93%) | 0/5 (-1.91%) | 1/5 (-1.56%) | 1/5 (-0.73%) |
| SV K=100 | 1/3 (-2.24%) | 1/3 (-2.52%) | 0/3 (-1.57%) | not run |

**Interpretation, as registered (plan, section 5):**
- **BS:** snap-refit is superior to the best static placement at K = 10, 30 and 50, on both dev and
  test. **Claim A stands as stated.**
- **SV:** neither superior nor non-inferior at K=50 or K=100. SV was already a relative-gain result
  with a stated limitation (Gate S failed), so this changes no claim.

**Audit (2026-11-21 03:24, 113 V16 arms):**
- No FAILED jobs and no non-finite metrics.
- No leakage: every evaluation seed differs from the arm's training and validation seeds.
- Stalls flagged against each seed's own DH training loss now include `sv/r4/plain-pak-k50-fix`,
  `sv/r4/plain-kcenter-k50-fix` and `sv/r1/plain-pak-k100-fix`. They stay in every registered
  analysis.
- **Train-to-test drop beyond DH's** (`overfit_m`):
  - BS Phase 2 arms: between -1.2 and +1.6 m.
  - SV fixed static arms: +0.4 to +8.3 m.
  - SV moving-from-pak arms: +2.9 to +9.7 m.
  - Every comparison above is on held-out paths, so all of them already include this.

**Reading, not a rule:**
- **BS margin shrinks with K:** +11.0, +1.4 and +0.4 m at K = 10, 30 and 50. This matches the
  resolution account.
  - At K=50 the best static bank already meets the 0.4% standard in 5 of 5 seeds; learned placement
    adds about 0.16% of abs(U_DH).
  - Movement from a good static bank adds nothing at K=50 (+0.20 m on test, below m).
- **SV seed r4 stalls.** Every fixed fit on a bank of real or policy-aware states stalls at r4 (test):
  pak -19.6%, kcenter -31.1%, cold snap -28.3%.
  - The fixed k-means fit (-3.5%) and every warm-started or moving fit (-1.2% to -1.7%) do not stall.
  - This seed drives most of the SV snap-refit mean.
  - Sensitivity without r4 (test, not a rule): snapw minus pak fixed is +1.10 m (lower90 -1.31, 3/4);
    moving from pak minus pak fixed is +4.73 m (lower90 +2.90, 4/4).
- **Moving from the pak bank is the best transparent SV model so far:**
  - -0.73% test mean; 3/5 within 1% (4/5 on dev);
  - ahead of snapw by +2.95 m on test (lower90 +0.77, 5/5);
  - ahead of Phase 1's fixed (ls, fw) arm at -1.06%.

  Gate S was registered on the Phase 1 arm and is not re-decided, so this enters no rule.
- **Nothing changes in the queue.** SV Phase 5 keeps `snapw` as registered.


## 2026-11-21 03:32 - analysis code for Phases 3 and 5 fixed (before any Phase 3 or Phase 5 fit has started)

No Phase 3 ProtoHedge fit and no Phase 5 arm has started (status file checked). `p3-predict` has not
run. Two points the earlier entries left open are fixed now:

- **Phase 3, unit of B** (`analysis16.py p3`):
  - B is moving minus its fixed twin divided by that replicate's abs(U_DH). This is the unit of V15's
    W analyses, which the "when" account was fitted on. The cell value is the mean over paper, r1 and
    r2.
  - B in m (lower90, positives) and the snap-refit K=30 and fixed K=100 arms are reported next to it.
  - The rivals for P2 use V15 W3's orientation: -log K, and the distillation shortfall
    (-distill_gap_rel_dev).
  - Exploratory, not registered: the same Spearman over 6 cells, adding the default-cost world (V15
    arms of paper, r1 and r2 on their own test set).
- **Phase 5, significance** (`analysis16.py p5`):
  - The superiority family uses a one-sided paired t over the 8 seeds, Holm-adjusted within each
    world, significant at 0.05. Sign-test and Wilcoxon p-values are reported next to it, as in V15's
    Stage 4 audit.
  - The primary rule and the non-inferiority tests are unchanged: V15 Gate 2 with 6 of 8, and
    lower90 > -m.
- Both scripts were checked on fabricated rows in the scratchpad; nothing was written under the run
  root.


## 2026-11-21 03:54 - Phase 3 predictions written by `p3-predict` (2026-11-21 03:47:02), before any Phase 3 ProtoHedge fit

No Phase 3 ProtoHedge fit has started (status file checked). From `summary/p3_predictions.json`, with
cell means over paper, r1 and r2:

| cell (cost:K) | R_norm | distillation shortfall | -log K |
|---|---|---|---|
| k0:10 | 2.253 | 0.241 | -2.30 |
| k20:10 | 2.232 | 0.192 | -2.30 |
| k0:30 | 1.450 | 0.179 | -3.40 |
| k20:30 | 1.422 | 0.156 | -3.40 |

**Predictions, as the registered procedure gives them:**
- **P1:** B(K=10) > B(K=30) in each cost world.
- **P2:** B ordered high to low as k0:10 > k20:10 > k0:30 > k20:30. Holds if the
  Spearman correlation of the cell means of R_norm and B is at least 0.8.
- **P3:** the moving K=10 arms' mean `frac_sens_market_increased` is above 0.5 in each cost world.
- **P4:** B(cost 0.002, K=30) - B(cost 0, K=30) is **negative** (sign -1).

**Reading, not a rule:**
- **The R_norm differences between cost worlds are small,** -0.9% at K=10 and -1.9% at K=30. Going
  from K=10 to K=30 lowers R_norm by about 36%.
  - At the default cost (0.0002) R_norm is 2.284 (K=10) and 1.456 (K=30): above both
    new worlds, so R_norm does not move monotonically with cost.
  - P4 is therefore a weak test: it rests on a difference near the diagnostic's own noise.
- **The rivals:**
  - The distillation shortfall gives the same order as R_norm in all 4 cells.
  - -log K cannot separate the cost worlds; its Spearman correlation with B is at most 0.89, because of
    the ties.
  - So P2 can tell R_norm apart from -log K, but not from the distillation shortfall.


## 2026-11-21 13:12 - Phase 3 results: P1-P4 hold (`analysis16 p3`; one code fix, stated below)

**Code fix, stated in full.**
- The first run (13:11) printed P2 as failing, with rho = 0.7999999999999999.
- The registered rule is "at least 0.8 (at most one adjacent swap)". The observed order has exactly
  one adjacent swap, and its Spearman correlation is exactly 1 - 6 x 2/60 = 0.8.
- scipy computes the correlation as a Pearson correlation on ranks, which returns 0.7999999999999999.
- The check now uses the exact rank arithmetic (sum of squared rank differences = 2; tolerance 1e-9).
  Nothing else changed.

**Cells** (test set). B is moving minus its fixed twin, in % of each replicate's abs(U_DH); mean over
paper, r1 and r2, with lower90 and positive seeds.

| cell | B | B in m | R_norm | distillation shortfall | fixed gap | moving gap |
|---|---|---|---|---|---|---|
| k0:10 | +21.25% (+21.21, 3/3) | +53.1 | 2.253 | 0.241 | -21.34% | -0.09% |
| k0:30 | +18.48% (+16.66, 3/3) | +46.2 | 1.450 | 0.179 | -18.35% | +0.13% |
| k20:10 | +17.11% (+16.84, 3/3) | +42.8 | 2.232 | 0.192 | -17.02% | +0.08% |
| k20:30 | +15.40% (+15.07, 3/3) | +38.5 | 1.422 | 0.156 | -15.18% | +0.22% |

**Registered verdicts:**
- **P1 holds.** B(K=10) > B(K=30) in both cost worlds: 21.25 vs 18.48 at cost 0, and 17.11 vs 15.40 at
  cost 0.002.
- **P2 holds, at the boundary.**
  - Observed: k0:10 > k0:30 > k20:10 > k20:30. Predicted: k0:10 > k20:10 > k0:30 > k20:30.
  - That is one adjacent swap, so rho = 0.8.
  - Rivals: -log K gives 0.45. The distillation shortfall gives 0.80; it predicted the same order as
    R_norm.
- **P3 holds.**
  - Mean `frac_sens_market_increased` is 0.60 at cost 0 (seeds 0.8, 0.5, 0.5) and 0.73 at cost 0.002
    (0.8, 0.6, 0.8).
  - The prototypes' market-sensitivity percentile rises from 0.41 to 0.62 at cost 0 and from 0.44 to
    0.72 at cost 0.002 (means over seeds).
- **P4 holds.** B(k20, K=30) - B(k0, K=30) = -3.08% of abs(U_DH), negative as predicted.

**Also reported** (test set, 3 seeds per world):
- **Within 0.4% of DH:** moving K=10 and K=30, snap-refit K=30 and fixed K=100 in 3/3 in both worlds.
  Fixed K=10 and K=30 in 0/3.
- **Against fixed K=100** (m, as mean (lower90, positives); cost 0, then cost 0.002). All are
  non-inferior:
  - moving K=30: +0.59 (+0.37, 3/3) and +0.55 (+0.48, 3/3);
  - snap-refit K=30: +0.38 (-0.03, 2/3) and +0.45 (+0.32, 3/3);
  - moving K=10: +0.03 (-0.12, 2/3) and +0.20 (-0.13, 2/3).
- **Delta hedge minus DH** (test): +0.09%, +0.25% and +0.14% at cost 0; -0.13%, -0.01% and -0.19% at
  cost 0.002.
- **Exploratory, 6 cells** (adding the default cost): rho is 0.77 for R_norm, 0.49 for -log K and
  0.83 for the distillation shortfall.

**Audit** (13:11, 149 V16 arms):
- No FAILED jobs, no leakage, no non-finite metrics. No Phase 3 arm is flagged as a stall.
- **Train-to-test drop beyond DH's:**
  - moving and snap-refit arms: -0.2 to +0.4 m;
  - fixed K=100: -0.2 to +0.1 m;
  - fixed K=10 and K=30: -0.8 to +3.4 m, on gaps of -15% to -21%.

**Reading, not a rule:**
- **B is almost exactly the fixed bank's deficit.** The moving arms are within 0.25% of DH in every
  cell, so B tracks how far the fixed bank falls short.
- **The cost effect on B is larger than R_norm predicted.**
  - B is 3.9-4.4% lower at cost 0.002 than at cost 0 at K=10, and 1.5-3.9% lower at K=30 (3/3 seeds
    each). R_norm moves by only 1-2% between the two worlds.
  - So the diagnostic gets the direction of the cost effect right (P4) but not its size. That is why
    k0:30 and k20:10 swap.
  - The swap is not consistent across seeds: B(k0:30) - B(k20:10) is -0.58% (paper), +2.76% (r1) and
    +1.94% (r2).
- **R_norm and the distillation shortfall are not separated.** The shortfall does as well as R_norm on
  the 4 registered cells and slightly better on the exploratory 6. Both beat -log K.
  - By the plan's outcome table, P1 and P2 hold, so the "when" account is supported out of sample.
  - The stated limitation: a simpler pre-training statistic predicts as well.
- **Compact hedges carry over to both cost worlds.** Snap-refit K=30 and moving K=10 stay within 0.4%
  of DH in every seed.


## 2026-11-22 01:07 - Interim descriptive look at Phase 5 (user status request); nothing changed

For a user status update, a read-only script (`v16/ops/p5_interim.py`; writes nothing under `summary/`) read the Phase 5 arms finished so far on confirm2: BS c9-c11 complete plus the c12 fixed, moving and best-static arms; no SV arm yet (SV DH agents and banks only). It uses the same arm resolution, set, readout and m as `analysis16.cmd_p5`. The registered rules (2026-11-19 12:50 and 13:03; analysis code fixed 2026-11-21 03:32) need all 8 seeds and were not applied. This look changes no rule, queue entry or code; Phase 5 verdicts come only from `analysis16 p5` on c9-c16.

Descriptive (m = 0.4% of |U_DH|; n = 3 unless stated):
- Primary final30 (own) - fixed30: +43.68 m (lower90 +41.89), 3/3.
- S2 final30 - best static (pak): +1.81 m (+1.19), 3/3. S3 final30 - fixed100: +0.92 m (+0.03), 3/3. S4 moving10 - fixed100 (n=4): +0.64 m (-0.02), 3/4. S5 final10 - fixed10: +49.93 m (+46.91), 3/3.
- Non-inferiority: final10 - fixed100 -1.47 m (lower90 -4.45; 1/3; c9 -4.47 m), so currently NOT non-inferior. tfown30 - final30 +0.04 m (+0.01), 3/3.
- Descriptive: moving30 - fixed100 (n=4) +1.02 m (+0.43), 4/4; final30 - moving30 -0.10 m (-0.18), 0/3.
- Within 0.4% of DH: moving10 4/4, moving30 4/4, final30 3/3, tfmoving30 3/3, tfown30 3/3, fixed100 3/4, final10 1/3 (c9 -1.89%), best static 1/4, fixed10 0/4, fixed30 0/4.
- Faithfulness (i)-(iii), final30 vs fixed100: final30 lower in 3/3 on each.
- The best-validation readout has the same sign as the main readout for every comparison above.

Audit 2026-11-22 01:05 (`audit_20261122-010521.json`): 0 FAILED, 0 issues (seed separation, non-finite values); 3 interruption events in total, each since re-run to completion. No Phase 5 arm stalls against its own DH loss. The raw cross-seed rule flags 8 c10 arms: c10's training sample sits higher for every model, DH included (DH best loss 0.1622 against 0.1607-0.1609 on c9, c11, c12), and c10's held-out results match c9 and c11. Overfitting beyond DH's own: moving, own, tfk and tfown arms at most +0.51 m; the only Phase 5 arm over 2 m is the fixed k-means K=30 baseline on c12 (+3.16 m).


## 2026-11-22 03:31 - Paper draft written with interim Phase 5 numbers (user request); nothing changed

At the user's request a preliminary paper draft was written: `paper/moving_protohedge_draft.tex` (PDF next to it). Its Phase 5 numbers come from a second read-only run of `v16/ops/p5_interim.py` at about 01:21, after c12's final arms finished: BS c9-c12, teacher-free c9-c11, no SV. The draft marks them as interim (blue).
- Changes since the 01:07 look: primary final30 - fixed30 +45.43 m (lower90 +42.33, 4/4); S2 +1.70 (+1.28, 4/4); S3 +0.93 (+0.38, 4/4); S4 unchanged (n=4); S5 +49.92 (+48.07, 4/4).
- final10 - fixed100 is -1.43 m (lower90 -3.26, 1/4), still not non-inferior. final30 is within 0.4% in 4/4 (+0.09%); final10 in 1/4 (-0.85%).
- Faithfulness (i)-(iii): final30 lower than fixed100 in 4/4 on each.
- No rule, queue entry or code changed. Phase 5 verdicts still come only from `analysis16 p5` on c9-c16.


## 2026-11-22 11:45 - Interim descriptive look at Phase 5, BS c9-c16 (user status request); nothing changed

For a user status update, `v16/ops/p5_interim.py` (read only; writes nothing under `summary/`) was run again at about 11:38. All BS Phase 5 arms on c9-c16 had finished except tfown30 on c16, which was running. SV: c9 fixed and moving K=50 had finished; everything else in SV was running or pending. Queue: 699/776 done (Phase 5: 172/249), 3 running, 0 FAILED. The registered rules need all 8 seeds of both worlds and were not applied; Phase 5 verdicts come only from `analysis16 p5`.

Descriptive (m = 0.4% of |U_DH|; n = 8 unless stated):
- Primary final30 (own) - fixed30: +45.49 m (lower90 +43.88), 8/8.
- S2 final30 - best static (pak): +1.60 m (+1.34), 8/8. S3 final30 - fixed100: +0.68 m (+0.42), 8/8. S4 moving10 - fixed100: +0.41 m (+0.12), 7/8. S5 final10 - fixed10: +50.00 m (+49.15), 8/8.
- Non-inferiority: final10 - fixed100 -1.56 m (lower90 -2.40; 1/8), not non-inferior. tfown30 - final30 (n = 7): -0.03 m (-0.10), 4/7, non-inferior.
- Within 0.4% of DH: moving10 8/8, moving30 8/8, final30 8/8, tfmoving30 8/8, tfown30 7/7, fixed100 7/8 (c11 -0.74%), final10 3/8, best static 3/8, fixed10 0/8, fixed30 0/8.
- Faithfulness, final30 vs fixed100 (registered threshold: final30 lower in at least 6 of 8): (i) X1c 8/8 (means 1.44 vs 5.22); (ii) labels outside DH's range 6/8 (0.042 vs 0.291; on c14 and c15 both models are at 0.000, a tie); (iii) X1a top-3 8/8 (0.81 vs 2.76).
- The best-validation readout has the same sign as the main readout for every comparison above.
- SV, c9 only (one seed): fixed K=50 -7.07%, moving K=50 -1.46%.

Audit 2026-11-22 11:39 (`audit_20261122-113939.json`): 0 FAILED, 0 issues; still 3 interruption events in total (all on 2026-11-19, each re-run). Stalls against the arm's own DH loss: 9, the same 9 as at 01:05, none in Phase 5. Raw cross-seed rule: 22 flags; the one new flag is the fixed K=10 baseline on c13, whose gap (-20.8%) matches the other seeds' fixed K=10. Overfitting beyond DH's own: BS learned-placement arms on c9-c16 at most +0.51 m (55 arms); over 2 m only the fixed K=30 baseline on c12 (+3.16 m) and c14 (+3.33 m). SV c9: fixed K=50 +3.09 m and moving K=50 +2.67 m. Their best-validation readouts are 0.41 m and 0.48 m below the main readout, so stopping on validation would not have helped. Development SV arms show the same pattern (up to +13 m), so this is how plain PH behaves in SV, not a change in Phase 5. To be re-checked when SV finishes.

No rule, queue entry or code changed.


## 2026-11-22 17:18 - Paper revised as a working paper (user request), with all eight BS Confirmation II replicates read descriptively; nothing changed

At the user's request the draft `paper/moving_protohedge_draft.tex` was revised for CV use; the earlier version is kept as `paper/moving_protohedge_draft_v1.tex`. Its numbers were re-checked against this log, the V15 log, the summary files and the code. No number in the earlier draft was wrong; the revision changes presentation, naming and qualifications.

Read-only inputs used:
- `v16/ops/p5_interim.py` at about 16:55, after the last BS Phase 5 arm (`arm-bs-c16-plain-tfown-k30-fix`, done 11:44:45). Every BS arm now has n = 8. New since 11:45: tfown30 is within 0.4% in 8/8 (+0.16%), and tfown30 - final30 is -0.02 m (lower90 -0.08), 5/8, non-inferior. All other BS values are unchanged from the 11:45 entry.
- `v15/ops/audit_confirm.py bs|sv` (writes nothing): Confirmation I Holm-adjusted one-sided t p-values. BS: all 8 comparisons <= 0.00093. SV: B 0.083, warm refit 0.09, moving 50 - fixed 100 0.04. In the paper these are labelled post hoc, because V15 did not register Holm.
- Faithfulness `_rand.json` files for c1-c16 and Phase 2 arm rows (descriptive): fixed K=30 and K=50 are reported next to fixed K=100, and k-center next to policy-aware banks.

The paper labels every Confirmation II number "preliminary". The registered Phase 5 verdicts still come only from `analysis16 p5`, after SV finishes. No rule, queue entry or code changed.


## 2026-11-23 03:30 – Phase 5 (Confirmation II) complete: final p5 analysis and audit; nothing changed

Queue 776/776 done, 0 FAILED (3 interrupted events, all resumed). `analysis16.py p5` -> `.deephedging_real_runs/v16/summary/p5_confirm.json`; `analysis16.py audit` -> `summary/audit_20261123-032612.json`, issues 0.

BS (c9-c16): final30 (own/warm) +0.17%, 8/8 within 0.4%. PRIMARY final30-fixed30 +45.49 m (lo90 +43.88, 8/8), G 45.05 m -> MET. Holm: S1 3.1e-09, S2 (vs best static) 7.8e-05, S3 (vs fixed100) 0.0077, S4 (moving10 vs fixed100) 0.043, S5 2.4e-11. tfown30 +0.16%, NI vs final30 (-0.02 m, lo90 -0.08). Faithfulness (i), (ii), (iii) HOLD (8/8, 6/8, 8/8).
SV (c9-c16): final50 (DH/warm) -3.79% (median -2.36%), 0/8 within. PRIMARY final50-fixed50 +7.65 m (lo90 +3.91, 8/8), G 17.13 m -> MET. Holm: S1 0.03, S2 (vs best static) 0.03, S3 (vs fixed500) 0.03. mlp100 encoder beats final50 by 3.74 m (2/8).
Audit flags, descriptive: 26 stalls vs own DH loss (mostly SV, all arms incl. fixed); 75 runs with train-test gap > 2 m beyond DH's (mostly SV, all arms incl. fixed). All comparisons use held-out test paths, so these are generalization notes, not leakage. To be reported, not acted on.


## 2026-11-23 08:42 – E2, E3, training-budget controls and a fresh-path retest: design, rules and analysis, registered before any of their fits (user go-ahead; 4 cores)

**Request (user, 2026-11-23).** Verify the comparison is fair: leakage, overfitting, unequal training
or tuning, extra information, selection. Check that results replicate on new trajectories. Run E2 and
E3 as the final confirmation, on up to 4 cores if they are free.

**Read-only checks, run first (scratchpad scripts; nothing changed).**
- Seeds: every Phase 5 evaluation seed (20261141/42) differs from the arm's world and validation
  seeds. There is one test seed per world; the world seeds are 1209-1216.
- Weights: the authors' trainer keeps the weights with the lowest full-training-set loss
  (`protohedge-main/trainer.py`, `TrainingProgressData`). Validation loss never selects weights.
- Selections were all made on the dev set, before the first c9-c16 job (`p5-dh-bs-c9`, 11-21 03:09):
  - `select_pak` (11-19);
  - `select_p1` (11-20 15:35);
  - `select_p4` (11-20 22:43);
  - `select_p2static` (11-20 23:14).

  s = 0.1 was frozen on 2026-11-14 08:58 (V15, dev).
- Best-validation readout: every Phase 5 comparison keeps its sign. Changes are at most 0.05% of
  |U_DH| in BS and 0.18% in SV.
- Overfitting, measured as each arm's own train minus test, in % of |U_DH|:
  - BS: at most 0.15% for every learned arm (DH 0.05%, fixed30 0.50%).
  - SV: every PH arm 0.9-2.6% (final50 1.47, fixed50 1.11, moving50 2.46, fixed500 2.63; DH 0.13).
- Test-sampling standard error of the gap to DH: 0.02-0.04% for BS arms within 1% of DH; 0.10-0.20%
  in SV.
- **Training budget.**
  - Epochs: real-state arms train 800 (moving) + 800 (warm refit) = 1,600 epochs. Fixed, moving and
    DH arms train 800.
  - Snapped readout without a refit: BS K=30 -1.33% (1/8 within 0.4%); SV K=50 -17.6%.
  - moving30 (800 epochs) minus fixed100: +0.30% (lo90 +0.19%, 8/8).
  - Training-utility gain over the last 200 epochs: fixed30 0.30%, fixed100 0.08%, beststatic30
    0.05%, SV fixed50 0.33%, final30 0.004%.

**Design (frozen now).**
- Code: `v16/e23.py` (new; it imports V16 and V15 unchanged).
- Seeds: everything runs on c9-c16, evaluated on the Phase 5 test sets (confirm2, 20261141/42).
- Evaluation and faithfulness use the unchanged `v16.py evaluate` and `faithful`.
- No E2, E3 or control setting uses confirm2 data.

- **E2, one-stage real-state PH (800 epochs, the fixed arms' budget).**
  - Arms: BS K=30 with the own-state pool; SV K=50 with the DH-state pool, each as that world's
    final model.
  - Schedule: move 600 epochs from the k-means bank (s = 0.1; same bank and initialization as the
    Phase 5 moving arms); push (snap); warm refit for 200 epochs (labels and the two scalars,
    positions fixed). Duplicates are kept, as in Phase 5.
  - The 600/200 split comes from development training curves only:
    - BS dev own-state refits are within 0.004-0.038% of their best after 200 epochs;
    - stopping movement at 600 costs the dev moving arms 0.02-0.055%;
    - in SV dev, 600/200 has the smallest summed shortfall of 400/400, 500/300 and 600/200.
  - One push, not periodic. This deviates from the plan's wording ("periodic snapping"); periodic
    pushes are untested.
- **E3, automatic bank size (BS).**
  - Start: as E2, from K0=100 (fixed K=100's bank).
  - At the push:
    1. merge duplicates (label = mean);
    2. remove prototypes in increasing order of their drop-one training-loss cost, re-measuring the
       training loss after each removal;
    3. stop while the cumulative cost is at most 0.5 m (m = 0.4% of DH's |U| on the training paths),
       keeping at least 4.
  - Then a warm refit for 200 epochs. Total 800 epochs.
- **Budget controls (`cont`).** The fixed k-means arm, warm-started from its own best weights, trains
  800 more epochs (1,600 in total): BS K=30 and K=100, SV K=50.
- **Retest.** The Phase 5 models (no retraining) and DH, on a fresh 100,000-path test set per world.
  Seeds 20261151 (BS) and 20261152 (SV), never used before.

**Registered analysis (`e23.py analyze`).**
- Conventions: m = 0.4% of mean |U_DH|; one-sided paired t over the 8 seeds; Holm within each family
  and world.
- **E2 primary (per world):** E2 minus its fixed twin (BS fixed30, SV fixed50), under the V15 Gate 2
  primary rule (mean >= max(m, G/4), lower90 > 0, at least 6 of 8).
- **E2 family:**
  - BS: {E2 - fixed30, E2 - fixed100};
  - SV: {E2 - fixed50, E2 - fixed500};
  - NI (lower90 > -m): E2 - final (BS final30, SV final50).
- **Budget family (equal 1,600 epochs):**
  - BS: {B1 final30 - cont30, B2 final30 - cont100};
  - SV: {B1 final50 - cont50};
  - superiority means Holm p < 0.05 plus the paired rule (lower90 > 0, at least 6 of 8);
  - cont - fixed is reported descriptively.
- **E3:**
  - success: within 0.4% of DH in at least 6 of 8 AND K_final <= 50 in at least 6 of 8;
  - NI: E3 - final30;
  - E3 - fixed100: one-sided t.
- **Faithfulness:** BS, random subsample, lower is better, holds in at least 6 of 8. Measures:
  (i) self-consistency, (ii) outside DH range, (iii) top-3 reconstruction. Pairs: E2 vs fixed100,
  E3 vs fixed100, final30 vs cont100.
- **Retest:** the Phase 5 primary rule, the S family with Holm and the within counts, recomputed on
  the fresh paths. Replication means the same verdicts.

**Interpretation, fixed now.**
- **E2 is NI to the two-stage model:** the Phase 5 result does not depend on the extra run, and the
  paper reports E2 as the equal-budget real-state check.
- **E2 is not NI:** the second run is a cost of the method, and the paper states it.
- **B1 is superior (BS and SV):** the fixed baselines' shortfall is not a training-budget artifact.
- **B2 fails:** the paper drops "real-state PH beats fixed K=100" and keeps "matches DH with 30
  prototypes instead of 100".
- **E3 succeeds:** the bank size can be chosen automatically in BS. Otherwise it is reported as a
  negative result.
- **Retest verdicts differ:** this is reported, and the paper states both.

**Smoke test** (scratch root, 300 paths, 2-3 epochs). Every path passed:
- E2 BS and SV: move, push, refit, evaluate, faithful;
- the warm starts and the cont start are exact (0.0);
- E3 merge and prune: the rebuilt bank reproduces the masked policy (difference 3e-10);
- retest and analyze.

One fix was made before this registration: E3 keeps at least 4 prototypes, because v16 faithful's
top-3 and drop-3 tests need K > 3.

**Runner.**
- `queue_runner16.py` COMPUTE and `start_queue16.py` V16_JOB now also count `e23.py
  move|push|refit|cont|retest|analyze`. The originals are in `v16/ops/`.
- Cap 4 (user, 2026-11-23).
- 113 jobs are appended in this order: E2 BS, cont BS K=100, E2 SV, cont SV K=50, E3 BS, cont BS
  K=30, retest, analyze.


## 2026-11-23 08:49 – Paper updated with the final Confirmation II analysis and the training-budget disclosure (user request); no experiment, rule or code changed

`paper/moving_protohedge_draft.tex` and its PDF (10 pages; compiles with no errors, no overfull boxes
and no undefined references).

What changed in the paper:
- Confirmation II numbers now come from `summary/p5_confirm.json`, with the registered Holm values
  (BS: S1, S2, S5 < 0.001, S3 0.008, S4 0.043; SV: S1-S3 0.03). SV Confirmation II is added to the
  text and to Tables V and VI. "Preliminary" is removed throughout.
- The training budget is disclosed in the Table I note and in III-D, IV, V-A and VI: real-state is
  1,600 epochs, every other model 800. The paper reports the cost of projecting without a refit (BS
  -1.3%, SV -17.6%) and the equal-budget evidence (moving30 - fixed100 +0.30%, 8/8).
- The text says the budget-matched runs are in progress.

Earlier versions kept: `paper/moving_protohedge_draft_v1.tex` and `paper/moving_protohedge_draft_2026-11-22.tex/.pdf`.


## 2026-11-24 10:38 – Paper rewritten as the CV working paper (user request); no experiment, rule or code changed

`paper/moving_protohedge_draft.tex` and its PDF (11 pages: main text and references on pp. 1-8,
appendix on pp. 9-11). No errors, overfull boxes, or undefined references or citations. The previous
version is saved as `paper/moving_protohedge_draft_2026-11-23.tex/.pdf`.

What changed:
- The paper now opens with the placement problem and three steps (choose, optimize, project and refit).
- "Real-state PH" is now "projected PH" (visited simulated states).
- The abstract states one main result (Confirmation II, BS, 8/8) and one boundary (SV).
- The explanation questions are defined before the measures.
- The budget section separates same-budget comparisons from those of the complete procedure.
- Tables of variants, static placements and the prediction ledger, and the development sweep figure
  (now labeled "Development replicates"), moved to the appendix.

New figures, from `paper/figdata/make_figdata.py` (read-only):
- Fig. 1: replicate c9, BS, K=30. Bank positions before movement, after movement and after
  projection, read from the Phase 5 faithful npz files, plus the visited spot range per date from
  the replicate's training world.
  - A = prototype 23 (projection distance nearest the median); B = prototype 6 (largest projection).
- Fig. 2: per-replicate Confirmation II gaps from each Phase 5 arm's eval.json.
- The E2/E3/cont files in the same folders were not read.

Corrections (no verdict changes):
- final30 - fixed30: +18.20 -> +18.19 (registered over_m * 0.4 = 18.194).
- SV moving50 - fixed50: +3.58 -> +3.57 (3.574).
- Encoder PH, top-1 = nearest: 32% -> 30%. 32% was the first-20,000 (sorted) subsample; every other
  reported explanation number uses the registered random subsample.
- Test-path standard error, worded precisely (mean over replicates, Confirmation II):
  - BS models within 1% of DH: 0.02-0.04%, at most 0.09% in any replicate;
  - fixed K=10/30: about 0.2%;
  - SV: 0.10-0.20%.

New descriptive numbers, computed from registered artifacts (not registered tests):
- moving30 - beststatic30: +0.67% (lo90 +0.57%, 8/8; equal budget).
- Confirmation II fixed30 explanation measures:
  - self-consistency 1.62;
  - outside DH's range 3%;
  - effective prototypes 9.6;
  - top-3 residual 0.55;
  - top-3-only utility change 26%.
- Final BS K=30 model:
  - stores 126 numbers (90 coordinates, 30 trades, 6 scaler statistics);
  - the refit trains 32 parameters (30 trades + 2 OCE intercepts: utility y and utility0 y);
  - the moving stage trains 122.
- DH: 941 network weights + 2 intercepts = 943.

Budget controls (registered 2026-11-23 08:42): not complete at writing.
- 864/889 jobs done; cont-bs-k30 c9-c16, retest and analyze are pending.
- The paper states the remaining uncertainty without progress language. It is to be replaced by the
  registered e23 analysis.


## 2026-11-24 16:04 – E2, E3, budget controls and retest: registered analysis, registered interpretation applied, audit; paper updated (user request); nothing re-run, no rule or code changed

**Completion.**
- Queue: 889 of 889 jobs done, 0 FAILED. The last jobs were `cont-bs-c16-k30` (13:04:23) and
  `e23-analyze` (13:04:48).
- The registered analysis is `summary/e23.json` (made 2026-11-24 13:04:24, set confirm2, nothing
  missing).
- Epochs, checked in each arm's metadata.json for all 8 replicates:
  - E2 and E3 arms: 600 (move) + 200 (refit);
  - cont arms: 800 more after the fixed arm's 800.

**Audit** (`analysis16.py audit` -> `summary/audit_20261124-154731.json`). 0 issues: no leakage,
warm starts exact, no non-finite metrics.
- New stall flags (vs own DH loss) appear only in replicates flagged before: BS c12 cont30; SV c9,
  c12 and c15 (E2 and cont).
- Train-minus-test beyond DH's, new BS arms: at most 0.18% of |U_DH|, except E3's K=100 models
  (moving stage 0.31%, pruned 0.26%).

**Registered results** (confirm2 test paths; % of |U_DH|; lower 90% bound in parentheses).

*BS*
- E2 primary e2_30 - fixed30: +18.17 (+17.53), 8/8, MET.
- E2 family:
  - E2a Holm p 1.5e-9;
  - E2b e2_30 - fixed100 +0.25 (+0.14), 8/8, Holm 0.0079.
- NI e2_30 - final30: -0.03 (-0.04), NI. e2_30 within 8/8, mean +0.15.
- Budget family, both superior (Holm < 0.05, lo90 > 0, >= 6/8):
  - B1 final30 - cont30: +17.22 (+16.34), 8/8, Holm 2.0e-8;
  - B2 final30 - cont100: +0.17 (+0.07), 8/8, Holm 0.027.
- cont30 -17.04 (0/8); cont100 -0.00 (7/8).
- Descriptive:
  - cont30 - fixed30: +0.98 (+0.66);
  - cont100 - fixed100: +0.10 (+0.09).
- E3:
  - within 8/8, mean +0.20;
  - K_final [72, 90, 86, 95, 83, 92, 97, 91], so <= 50 in 0/8: success = False;
  - merges 1-4, prunes 2-24;
  - NI e3 - final30: +0.03 (+0.005), NI;
  - E3a e3 - fixed100: +0.30 (+0.19), 8/8, t p 0.0035.
- Faithfulness: all 9 registered comparisons hold (E2, E3 and final30 vs cont100 on measures i,
  ii and iii; lower in 8, 6 and 8; 8, 6 and 8; and 8, 7 and 8 of 8).

*SV*
- E2 primary e2_50 - fixed50: +2.79 (+1.18), 8/8, MET.
- E2a and E2b Holm 0.044. E2b e2_50 - fixed500: +5.57 (+2.10), 7/8.
- NI e2_50 - final50: -0.26 (-0.57): NOT NI.
- B1 final50 - cont50: +2.81 (+1.27), 8/8, Holm 0.018: superior.
- cont50 -6.60. cont50 - fixed50: +0.25 (+0.09), descriptive.

*Retest* (fresh 100,000 paths; seeds 20261151 and 20261152)
- BS: primary MET (+17.92, lo +17.31). S1-S5 Holm 2.6e-9, 4.9e-5, 0.005, 0.030, 2.1e-11.
- SV: primary MET (+2.98, lo +1.55). S1-S3 Holm 0.032.
- Within-0.4% counts are identical to Confirmation II for every model in both worlds.

**Registered interpretation (08:42 rules), applied.**
- E2 NI in BS: the Phase 5 result does not depend on the extra run. The paper reports E2 as the
  equal-budget check.
- E2 not NI in SV: the second run is a cost of the method in SV. The paper states this (V-B, VI,
  VII).
- B1 superior in BS and SV: the fixed baselines' shortfall is not a training-budget artifact.
- B2 does not fail: the paper keeps "projected PH beats fixed K=100", now at equal budgets. It is
  stated as small (+0.17 to +0.25; lower bounds +0.07 to +0.14) and not shown at convergence.
- E3 fails: reported as a negative result (V-C, Conclusion).
- Retest verdicts identical: reported as replicated (V-A, App. B).

**Descriptive checks** (not registered; read-only scratchpad scripts). Each is labeled in the
paper.
- e2_30 - beststatic30 (both 800 epochs): +0.61 (+0.51), 8/8. Reproduced with the e23 machinery;
  the check against registered B2 and E2b matches exactly.
- Best-validation readout of every registered e23 comparison: no sign change.
  - Largest change: 0.044 in BS, 0.277 in SV.
  - B2 becomes +0.14 (+0.04), 7/8.
- Best training-loss epoch of the extended runs (of 800 extra):
  - BS cont30 757-795 and cont100 702-793, so all 16 fall in the last 100;
  - SV cont50 483-790.
- SV c15: fixed50 -14.77, and cont50 -14.85 (the stall persists with 800 more epochs).

**Paper** (`paper/moving_protohedge_draft.tex` and its PDF): 11 pages. Main text and references
are on pp. 1-8, the appendix on pp. 9-11. No errors, overfull boxes or undefined references.
- **Abstract:** one sentence that the comparisons held at equal epochs and on fresh test paths
  (227 words).
- **Introduction:** a training-time sentence.
- **Contributions:** controls and retest added; E3 added as a shortfall.
- **Section IV:** the controls and the retest defined.
- **Fig. 2(a):** new row with the cont100 per-replicate gaps (open squares). The data come from
  `paper/figdata/make_figdata.py`, extended with FIG2_CONTROLS. The regenerated `figdata.json`
  keeps Fig. 1 and the earlier Fig. 2 entries identical.
- **Table I:** budget-control rows.
- **V-A:** retest sentence.
- **V-B:** rewritten around three questions: equal-budget movement; whether the second run is
  needed; whether fixed banks catch up. It then states the confidence. The "in progress" text is
  removed.
- **V-C:** E3 negative result.
- **V-D:** faithfulness of the controls.
- **V-G:** SV c15 stall persists.
- **VI and VII:** updated.
- **Appendix A:** variants table with control rows; audit paragraph.
- **Appendix B:** Table IV gains a Retest column and control rows; new Table VI (tab:controls).
- **Appendix C:** control faithfulness numbers.
- Floats Table VIII and Fig. 3 are now defined after Table VII, so the appendix fits on 3 pages.
  App F gets a pointer sentence.
- Two rounding slips were caught before installing: SV e2_50 - final50 is -0.26, not -0.27; the
  e2_50 - fixed500 lower bound is +2.10, not +2.11.
- The previous (10:38) version is kept as `paper/moving_protohedge_draft_2026-11-24.tex/.pdf`.
