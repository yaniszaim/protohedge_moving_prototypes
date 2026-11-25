# V16 experiment plan: compact, faithful and self-contained prototype hedges

Status: **DRAFT v2 for review (2026-11-19). Nothing is queued.**
- V15 finished on 2026-11-19 at 01:14: 661 jobs, no failures. Its log is
  `docs/reports/v15-2026-11-13/STAGE_LOG.md`.
- Every rule below goes into a new V16 stage log, under a `date`-stamped heading, before the data it
  governs exist.

**Target:** one IEEE IJCNN paper showing that learned prototype placement makes ProtoHedge compact
and more faithful while keeping real-state prototypes. The paper also shows when the gain appears,
and that the pipeline can do without a Deep Hedging teacher.
- Simulated worlds only.
- The success standard is the ProtoHedge paper's own: within 0.4% of vanilla Deep Hedging's CVaR50
  utility.

## 1. Claims, evidence and gaps

| Claim | Evidence after V15 | Missing | Phase |
|---|---|---|---|
| **A. Compact real-state hedges.** Learned placement reaches DH-level utility with 3-10x fewer prototypes. | BS, 8 fresh seeds: moving and snap-refit K=30 at +0.21-0.24% of DH (8/8 within 0.4%); fixed K=30 at -17.9% (0/8). Snap-refit K=30 beats fixed K=100 8/8 (Holm p < 0.001). Moving K=10 at +0.07% (dev seeds, test set). Refit keeps 98-100% of the gain. | A strong static placement baseline. SV at the standard (moving -1.6% dev; the encoder at +0.04%). Confirmation at K=10. | 1, 2, 5 |
| **B. Placement repairs faithfulness**, measured with the empirical paper's tests. | Exploratory (dev): fixed K=100 has 45% of labels outside DH's trade range and labels 7.2 SD from its own policy at the prototype. Snap-refit K=30, at equal performance: 10% and 2.0 SD. | Held-out measurement with the standard tests. | 0, 5 |
| **C. When.** The gain follows the bank's resolution relative to how fast the hedge changes. | W1 (plain, both worlds), W2 (pooled, SV), W4 (both) and M2-M3 hold. At K=10 prototypes move to more policy-sensitive states (percentile 0.41 -> 0.72). | W3 failed. No out-of-sample test. Only 2 worlds; in plain BS the delta hedge is already as good as DH. | 0, 3 |
| **D. Self-contained ProtoHedge.** Prototypes are the hedger's own states, and no DH teacher picks them. | Hint: moving from random states reaches the same level as from k-means (BS K=30: +0.18% against +0.19%). | Everything. | 4 |

## 2. Boundary with the empirical-validation paper

The empirical-validation paper (`~/deephedging`: real data, fixed ProtoHedge) owns these findings.
This paper cites them and does not re-claim them:
- the reproduction of the original paper, including the encoder stalls, the feature-weight layer and
  the "BS" row of Table 2;
- ProtoHedge's heavier tails than DH;
- the BS delta hedge matching DH in simulation;
- the faithfulness tests (X1a-X1e, X2) and their outcome for fixed ProtoHedge;
- which layer gives faithful explanations;
- all real-data results.

This paper owns A-D. It reports only *changes* caused by learned placement, measured with the empirical
paper's test definitions.

**Naming:** "plain distance" here is unweighted Euclidean distance. The empirical code's
`PlainPHPolicy` appears to learn per-feature weights by default. The two papers must name their
layers consistently.

## 3. Phase 0: consolidate and measure (no training)

- **0.1 V15 results report,** tables only: `docs/reports/v15-2026-11-13/RESULTS.md`.
- **0.2 Delta hedge reference rows** (BS, vol 0.2, with costs) on every V15 test set. Evaluation only;
  the observation itself is cited from the empirical paper.
- **0.3 Faithfulness on c1-c8, held out.** Mechanism readouts were never run on the 136 confirmation
  arms, so their faithfulness has never been looked at.
  - **Tests:** the empirical paper's X1 tests, with identical definitions (`rev_faithful.py`),
    re-implemented for the TF models and checked against its code on a shared synthetic case.
    - X1a sufficiency: top-1/3/5 weight share, top-k reconstruction error over the output SD, effective
      prototypes, and a top-3 rollout.
    - X1b similarity: reported only; unweighted distance satisfies it by construction.
    - X1c self-consistency: the policy at each prototype against its attached action.
    - X1d necessity: drop the heaviest against the lightest 3; outcome-level drop-one.
    - X1e stability: 10% feature noise.
    - Rollout-based parts use a fixed 20,000-path subsample of the confirmation test set.
  - **Additions owned here:**
    - distance from each prototype to the nearest real state;
    - fraction of labels outside DH's action range;
    - cross-seed agreement of prototype sets, as matched distance.
  - **Registered BS predictions**, each in at least 6 of 8 seeds:
    - at matched performance (snap-refit K=30 against fixed K=100): lower X1c error, fewer
      out-of-range labels, lower top-3 reconstruction error;
    - at equal K=50 (snap-refit against fixed): lower X1c error and fewer out-of-range labels.
    - SV is reported only.
  - **Cost:** 136 readout jobs through the queue, after a smoke test.
- **0.4 Training diagnostics:** train-versus-test for every arm; SV stall characterization.
- **0.5 Resolution diagnostic.**
  - **Definition:** the mean over visited states of local DH policy sensitivity times the distance to
    the nearest prototype.
  - **On V15:** computed for all banks, correlated with B over the 18 V15 conditions (post hoc and
    labelled so), then registered for Phase 3.
- **0.6 Tails and costs:** the change in CVaR5, CVaR1 and trading cost caused by movement (moving
  minus its twin).
- **0.7 Own-state gap,** which motivates Phase 4: the distance from the DH-visited prototypes to the
  states the ProtoHedge policy itself visits.
- **0.8 Theory note** (math only). Argue that a normalized-kernel policy's error is set by local policy
  variation against kernel resolution. Movement and a learned metric are two ways to buy resolution;
  only movement keeps similarity transparent. This explains W1, W2 and W4.

## 4. Phase 1: a reliable, transparent ProtoHedge in SV (52 fits)

- **Interventions,** each inside ProtoHedge's design:
  - **LS init:** labels start from the bounded least-squares fit to DH's actions on the bank, instead
    of random normal.
  - **Weighted plain distance:** learned positive per-feature weights, exp-parameterized. This covers
    the kernel width and lets the layer weight the five SV features differently. It uses the
    empirical code's parameterization, to be confirmed. The weights are reported as feature
    importance.
- **Design:** SV K=50, dev seeds paper and r1-r4. Arms are {fixed, moving} x {LS init off/on} x
  {unweighted, weighted}; the V15 arms cover unweighted with no LS, so 6 new arms x 5 = **30 fits**.
- **Variant rule, registered:** the variant with the highest mean moving gap on the *development* set,
  provided its moving arm meets the Gate 2 primary rule against its own fixed twin. On a tie, the
  simpler variant.
- **Then:**
  - **stall check:** the chosen variant, fixed and moving, at c1-c8 K=50: **16 fits**. These seeds
    become development seeds;
  - **K=100 check:** **6 fits**.
- **Free readout:** a trainer callback also keeps the best-validation weights. The paper's
  best-training-loss rule stays primary.
- **Gate S:** if the chosen moving arm is within 1% of DH in at least 4 of 5 dev seeds, SV joins the
  headline. Otherwise SV is reported as a relative gain with a stated limitation.

## 5. Phase 2: movement against the best fixed placement (51 fits)

- **Static banks of real states:**
  - **Policy-aware k-means:** on [state, lambda x DH action]. Lambda in {0.5, 1, 2} is chosen by the
    bank's distillation gap on the dev set, a pre-training computation.
  - **k-center coverage:** farthest-point selection, teacher-free.
- **Fixed fits:** BS K=10 and 30 (3 seeds), BS K=50 (5); SV K=50 (5), SV K=100 (3). That is 19 per
  bank, **38 fits**. The SV arms use the Phase 1 variant and run after it.
- **Moving fits** from the better static bank at BS K=30, BS K=50 and SV K=50: **13 fits**.
- **Registered:** snap-refit (k-means start) against the best static bank, superiority and
  non-inferiority at m; moving from the static bank against its own twin.
- **Interpretation, fixed now:**
  - **Superior:** claim A stands as stated.
  - **Equal:** the headline becomes "placement is the lever, and movement finds it from the hedging
    objective".
  - **Static better:** A is reframed around task-aware placement.

## 6. Phase 3: "when", out of sample (42 fits)

- **New conditions:** BS with spot cost `cost_s` = 0 and 0.002 (the default is 0.0002). Costs turn
  smooth delta tracking into a no-trade band with sharp edges. At 0.002 the delta hedge should fall
  behind DH, which gives the BS family practical weight.
- **Seeds:** paper, r1, r2.
- **Per seed** (7 fits): DH; fixed and moving at K=10 and 30; snap-refit K=30; fixed K=100. That is
  2 x 3 x 7 = **42 fits**. The delta hedge is evaluated too.
- **Registered after the banks and diagnostics, before any fit:**
  - **P1:** B decreases with K in each new condition.
  - **P2:** the Phase 0.5 diagnostic, through a monotone fit on V15, orders B over the 4 new cells (at
    least 3 of 4). K and the distillation gap are reported as rivals.
  - **P3:** at small K, moved prototypes go to higher-sensitivity states, toward the band edges.
  - **P4:** the direction of the cost effect on B at K=30, stated from the diagnostic.

## 7. Phase 4: self-contained ProtoHedge (32 BS fits; +20 SV if Gate S passes)

- **4a Own-state prototypes (E1).**
  - **Method:** snap the moved prototypes to the nearest state visited by *that* moving policy on its
    own training paths, not DH's, then refit with a warm start.
  - **Fits:** BS K=30 (3 seeds) and K=50 (5): **8**. SV K=50 (5), conditional.
  - **Rule:** non-inferior (-m) to DH-state snap-refit at the same K -> it becomes the final model's
    snap target in Phase 5.
- **4b Teacher-free start (E4).**
  - **Method:** the initial bank is k-means on states visited by the BS delta hedge on the training
    paths; no DH anywhere in the pipeline. Arms: fixed, moving, own-state refit.
  - **Fits:** BS K=30 (3 seeds) and K=50 (5): **24**. SV K=50, conditional (15; the simple hedge is the
    spot delta hedge).
  - **Rule:** the teacher-free own-state refit non-inferior (-m) to the DH-seeded snap-refit at the
    same K -> teacher-free enters Phase 5.

## 8. Phase 5: frozen confirmation (fresh seeds c9-c16; about 128 fits)

- **Seeds:** world 1209-1216, TF 2209-2216, new test seeds (for example 20261141/42), own DH agents.
  Everything is frozen before any fit.
- **BS:** DH; fixed K=30 and K=100; moving K=30; the final real-state K=30; the best static K=30;
  moving and final real-state K=10; teacher-free K=30 if 4b passes. That is 8 plus 64.
- **SV:** DH; fixed K=50 (variant); moving K=50; final real-state K=50; best static K=50; fixed plain
  K=500; fixed MLP K=100. That is 8 plus 48.
- **Registered analysis:**
  - **Primary per world:** the final real-state model against its fixed twin, 6 of 8.
  - **Comparisons:** against the best static bank, against fixed K=100 (BS) and K=500 (SV), against the
    encoder (SV), and teacher-free against DH-seeded.
  - **Also:** within-0.4% counts, the Phase 0.3 faithfulness predictions, and Holm across the primary
    family.

## 9. Optional (not scheduled; each needs a go-ahead)

- **E2 One-stage real-state training:** periodic snapping during training (ProtoPNet's push step)
  instead of a second run.
- **E3 Automatic explanation budget:** prune and merge unused prototypes during movement.
- **Not for this paper:** the per-context selector (V13-V14), real data (the empirical paper's
  territory) and general RL (ProtoRL).

## 10. Compute and order

- **Cap:** 4 concurrent processes, as now. At low load a BS fit takes about 45-65 min and an SV fit
  1-3 h.
- **Order:** Phase 0 first. Then one queue holds, in priority order: Phase 2 BS, Phase 1, Phase 4 BS,
  Phase 3. Phase 2 SV and the Phase 1 follow-ups come after the variant rule. Phase 5 comes last.

| Phase | Fits | Estimate |
|---|---|---|
| 0 | 0 (136 readout jobs) | 3-4 h |
| 1 | 52 | about 20 h |
| 2 | 51 | about 14 h |
| 3 | 42 | about 10 h |
| 4 | 32 (+20 SV) | about 8 h (+8 h) |
| 5 | about 128 | about 40 h |
| **Total** | **about 305-325** | **4.5-5 days of compute; 2-3 weeks with review points** |

## 11. What each outcome supports

| Outcome | Paper |
|---|---|
| **Minimum publishable set:** Phase 0.3 + 2 + 3 + 5 (BS) positive | Compact real-state hedges that beat the best static placement, with measured faithfulness gains and an out-of-sample "when" account. |
| + Gate S passes | SV joins the headline. |
| + Phase 4 passes | "ProtoHedge without a black box": prototypes are the hedger's own situations, chosen without DH. |
| Phase 2: static equal | Headline: placement is the lever, and movement finds it from the hedging objective. |
| Phase 0.3 predictions fail | B is dropped; the claim is real-state prototypes with retained performance. |
| P1-P2 fail | "When" is descriptive (V15 W1, W2, W4). |

## 12. Rules carried over from V15

- At most 4 compute processes, all through the queue.
- Simulated worlds only, with the paper's metric and standard.
- Rules are logged before their data. Seeds are never dropped and metrics never switched.
- No large grids and no "just more epochs".
- No certified guarantees.
- Scripts, not notebooks. New code goes in `v16/`, importing V15 unchanged, with root
  `.deephedging_real_runs/v16` and its own queue. Smoke tests come first.
- V15 artifacts are preserved.
- Nothing is changed in `~/deephedging`. Its test definitions are re-implemented here.
