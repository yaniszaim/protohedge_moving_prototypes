# V14 completed-study review

Reviewed November 7, 2026. This report reads the completed artifacts; it does not change models, selections, notebooks, or experimental results.

## 1. Main finding

V14 provides a specific lead, not a general victory for moving prototypes. The accepted-update moving model with **500 prototypes** improves held-out CVaR50 over its matched accepted-update static control in all four seeds. However, the average improvement is small, uncertainty across training seeds still includes zero, and this size is a lead identified from the development results rather than the size selected in advance for deployment testing.

The deployment experiment used **250 prototypes**, chosen using validation results before selector evaluation. That moving model subsequently lost to its matched static control in all four standard held-out comparisons. Predictors trained on other fitted model pairs did not reliably identify its useful market contexts. The primary calibrated rule chose static everywhere: it avoided harmful authorizations but generated no improvement over simply using static ProtoHedge.

The most useful new hypothesis is therefore: **movement's usefulness depends on the particular trained policy as well as market conditions**. A market rule that works for one trained pair may reverse for another. This is an exploratory diagnosis, not yet a validated selection method.

We made progress on developing and diagnosing controlled movement. We did not establish the proposed combined publication claim that a calibrated selector captures movement's benefits for new fitted policies.

## 2. What completed, and what the recovery notebook did

The main notebook completed Parts A-C and their held-out model evaluations. Its saved Part D output still contains the historical disk-space error. The resume notebook completed Part D, Part E, and final reporting against the same run directory. These are complementary parts of one study, not two independent experiments.

The recovery audit verified 140 completed fitted-model checkpoints, 2,400 completed selector contexts, and 12,000 committed context batches. No incomplete contexts, missing committed batches, or temporary recovery files remained. The historical error does not mean the final study is incomplete. A constant-prediction warning in selector reporting means a rank correlation is undefined; it is not a failed model fit.

| Component | Completed design |
| --- | --- |
| Environment | Stochastic volatility only; no new Black-Scholes or empirical-ticker results |
| Training seeds | 141003, 141009, 141017, 141029 |
| Data per seed | 20,000 fitting paths and 8,000 checkpoint-validation paths |
| Training | 800 base epochs; 400 continuation epochs; validation selects checkpoints |
| Held-out evaluation | 100,000 shared evaluation paths per seed, plus separate explanation audits |
| Prototype sizes | 50, 100, 150, 250, 350, 500 |
| Neural-network fits | 140, including bases, controls, continuations, and four vanilla models |
| Selector contexts | 200 fitting, 200 calibration, and 200 test contexts per fitted pair |
| Context labels | Five batches of 10,000 futures per context; 120 million simulated futures total |

The 140 fits logged about 237.8 aggregate training hours. That is not total elapsed calendar time and excludes selector work and any interrupted work not represented in the saved timings. This was a substantial development study, not a smoke test. Nevertheless, it contains only **four training seeds**, not 140 independent replications of the same method. Large simulation samples do not remove variation between fitted policies.

## 3. What was optimized and what counts as a fair improvement

The financial target was **CVaR50 of gains**, meaning the average gain in the worst half of outcomes. Higher is better. CVaR5, the average in the worst 5%, remained secondary. Differences below are normalized gain units, not percentage investment returns.

The hedged-policy training loss has the threshold form

\[
L_{\mathrm{hedge}}(\theta,y)
=y+\frac{2}{N}\sum_{i=1}^{N}[-G_i(\theta)-y]_+.
\]

Optimizing the threshold gives negative empirical CVaR50. Moving branches also use a small anchor penalty. The implementation includes a separate unhedged threshold term that does not differentiate through policy parameters; consequently, the logged total training loss is not directly interchangeable with negative empirical CVaR50. Checkpoint selection and the comparisons here use empirical CVaR50, not the raw total loss.

Continuations froze the similarity projection and allowed at most 32 prototype locations to move, with small prototype learning rates and a 0.0025 standardized-coordinate radius around the original reference states. The behavioral limits and acceptance checks change how updates are made, not the primary financial objective. This is not the earlier CVaR50/CVaR5 hybrid-loss experiment.

The crucial comparison is

\[
\Delta_K=\operatorname{CVaR}_{50}(G_{\mathrm{accepted\ moving},K})
-\operatorname{CVaR}_{50}(G_{\mathrm{accepted\ static},K}).
\]

Both branches receive the extra update-checking procedure. Comparing the moving branch only with an ordinary static continuation would incorrectly credit movement for improvements available from better action training alone.

## 4. Part A: Do limits on decision changes improve movement?

**Problem.** A tiny coordinate movement can cause a disproportionate change in prototype weights or trades. A coordinate radius alone may not control those effects.

**Test.** At K=100, compare ordinary static continuation, reference movement, the historical action-only cap, and new joint limits on changes in routing weights and actions. The new limits use restored training-only trial updates to set their scale, rather than one potentially unrepresentative first step. The joint budgets were 0.25 and 1.0 times that scale.

| Moving method, relative to ordinary static | Mean held-out CVaR50 change | Seeds improved |
| --- | ---: | ---: |
| Reference movement | +0.00004191 | 3/4 |
| Historical tight action-only cap | +0.00004404 | 2/4 |
| Joint tight cap | -0.00003013 | 2/4 |
| Joint looser cap | +0.00006661 | 3/4 |

Validation selected the **joint tight cap**, but it did not produce the best held-out result. The looser cap's favorable mean is sensitive to one seed: removing that seed changes its mean effect to approximately -0.00001606. All four methods have negative mean CVaR5 changes against ordinary static in this comparison.

**Answer.** We implemented a more direct way to control local decision changes, but did not show that this alone improves financial performance or eliminates instability. Large pre-clipping gradients remain, sometimes much larger than for reference movement. Keeping changes small on a training-state bank does not guarantee improvement over an entire hedging trajectory.

## 5. Part B: Does accepting the exact tested update help?

**Problem.** Earlier trials could approve a prototype identity without retaining the exact coordinates that had been evaluated. A later optimizer step could then behave differently.

**Test.** Propose the actual update, evaluate full hedging trajectories on two independent training-only probe batches, and retain it only when both estimated CVaR50 changes are nonnegative and their pooled change is positive. Allow one half-step retry; otherwise restore parameters and optimizer state. The transaction includes an action-update block and the scheduled prototype update. The matched static branch receives the same action-block acceptance checks and probe budget.

At K=100:

| Comparison | Mean held-out CVaR50 change |
| --- | ---: |
| Accepted moving minus ordinary static | +0.00021683 |
| Accepted static minus ordinary static | +0.00021825 |
| Accepted moving minus accepted static | -0.00000142 |

**Answer.** Checking actual updates improves the training procedure in this comparison, but essentially all of that benefit is available without moving prototypes. The moving branch wins only one of four matched K=100 comparisons.

There is genuine implementation progress: all 24 accepted-moving checkpoints across the six sizes retained movement, rather than silently falling back to unchanged prototypes. Approximately 69-74% of proposed update blocks were rejected, depending on size. Thus, the rule filters aggressively but does not simply prevent all learning. It remains a training heuristic, not a statistical guarantee of improvement on new paths.

The additional checking is costly. At K=500, mean continuation time was about 4.76 hours for accepted moving, 4.00 hours for accepted static, 1.64 hours for reference movement, and 1.32 hours for ordinary static. A publication should discuss this cost alongside the small performance differences.

## 6. Part C: Which prototype-bank sizes help?

**Problem.** Earlier size comparisons were too sparse to establish whether movement benefits a small bank, a large bank, or neither. A moving small model also needs comparison with a strong larger static model.

**Test.** Fit ordinary static, reference movement, accepted static, and accepted moving at all six sizes, with shared training data within each seed and matched initial bases within each size.

| K | Accepted moving minus accepted static: mean CVaR50 | Median CVaR50 change | Seeds improved | Mean CVaR5 change |
| ---: | ---: | ---: | ---: | ---: |
| 50 | -0.00000300 | +0.00000635 | 2/4 | +0.00017960 |
| 100 | -0.00000142 | -0.00000613 | 1/4 | +0.00010921 |
| 150 | +0.00014430 | -0.00000898 | 1/4 | +0.00165466 |
| 250 | -0.00007391 | -0.00007076 | 0/4 | -0.00019006 |
| 350 | -0.00012345 | -0.00003581 | 0/4 | +0.00022118 |
| 500 | +0.00003027 | +0.00003441 | 4/4 | +0.00005338 |

### The most consistent lead is K=500

Its four CVaR50 improvements are approximately +0.00003827, +0.00000194, +0.00005033, and +0.00003054. Removing any one seed leaves a positive mean. Mean absolute CVaR50 changes from -0.090152 for accepted static to -0.090122 for accepted moving.

This is promising because the control receives the same accepted-update machinery. It is more directly movement-specific than the large-looking K=100 comparison with ordinary static.

However, the gain is small. An exploratory Student-t interval across the four seed effects is approximately **[-0.00000246, +0.00006300]**. This is a descriptive calculation using three degrees of freedom, not a multiplicity-adjusted or preregistered confirmation interval. Only one of the four individual path-bootstrap intervals lies wholly above zero. Four favorable signs are encouraging, not sufficient proof of reproducible superiority, especially after exploring many settings.

CVaR50 and CVaR5 do not improve uniformly together. One K=500 seed has a clearly negative CVaR5 difference against accepted static. Compared with ordinary static rather than accepted static, K=500 accepted moving has mean CVaR50 improvement +0.00003578 but mean CVaR5 deterioration -0.00027383. We cannot call it uniformly safer.

Vanilla Deep Hedging remains stronger on average CVaR50: approximately -0.089618, versus -0.090122 for accepted-moving K=500. Beating vanilla is not required for a useful interpretable method, but the gap must be disclosed.

### The largest mean is not the strongest evidence

At K=150, one seed gains about +0.00061257 while the other three lose slightly. Removing the favorable seed changes the mean to -0.00001180. Its exploratory across-seed interval is approximately [-0.00035257, +0.00064116]. The large mean CVaR5 improvement is also heavily influenced by that seed. This is a heterogeneous result, not a reliable winner.

Reference movement at K=350 is a secondary lead: mean CVaR50 improvement +0.00011119 over ordinary static, three positive seeds and one almost exact tie. All leave-one-seed-out means remain positive, but the across-seed interval still includes zero. Its absolute performance is worse than K=500. Keeping this cheaper reference as a control is sensible; claiming the complex accepted-update method is uniformly superior is not.

### Smaller banks did not resolve the problem

There is no convincing smaller-is-better curve. K=500 has the best mean absolute CVaR50 among the prototype continuations, although size effects are not monotonic and seed variability is large.

The old description that a 500-prototype model effectively uses only about nine cases does **not** describe the current K=500 average. Accepted moving has mean effective usage about 63.3 and tail effective usage about 38.4, close to its matched static control. These are concentration-based effective counts, not literal numbers of prototypes ever used. This change also cautions against assuming the V12 redundancy diagnosis applies unchanged to V14.

## 7. Validation did not identify the held-out winner

The selector's method and K were fixed using validation, before looking at selector results. The ranking selected accepted movement at **K=250**, because it had the largest median validation improvement over its matched control. It improved validation CVaR50 in all four seeds, but lost on the standard 100,000-path holdout in all four.

For comparability, the following are negative empirical CVaR50 losses; lower is better. All scores use the selected checkpoint, not a training average over changing parameters.

| Seed | Moving train loss | Moving validation loss | Moving holdout loss | Static validation loss | Static holdout loss |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 141003 | 0.088520 | 0.088726 | 0.090391 | 0.088790 | 0.090302 |
| 141009 | 0.093044 | 0.093167 | 0.093407 | 0.093346 | 0.093256 |
| 141017 | 0.089938 | 0.089557 | 0.090669 | 0.089581 | 0.090666 |
| 141029 | 0.088769 | 0.089464 | 0.090329 | 0.089582 | 0.090277 |

This is evidence that the present selection procedure is not reliably resolving very small movement effects. It is compatible with finite-sample validation noise, selecting among many checkpoints/configurations, and unstable optimization. These tables alone do not identify the exact cause, prove data leakage, or establish that fitting the training data too closely is the sole problem.

More epochs are not an obvious fix. For accepted-moving K=500, the selected continuation checkpoints occur after approximately 340, 15, 50, and 5 epochs out of 400. Training longer was already available and usually did not produce the selected model.

We must not replace K=250 with K=500 retrospectively and describe the existing selector experiment as a test of K=500. A selector built for K=500 would be a new development experiment.

## 8. Part D: Can we predict when movement helps another trained policy?

**Problem.** Detecting patterns separately for a known model pair is easier than transferring a rule to a newly trained pair. We wanted to test that harder, more useful task and determine whether prototype information improves on simple market features.

**Test.** In each fold, fit the predictor on 600 training contexts from the other three fitted pairs. Calibrate on 200 separate contexts from the held-out pair, then evaluate on its 200 test contexts. Inputs include observable volatility, transaction costs, prototype concentration, distance to reference cases, and action disagreement. Outcomes and hidden future simulator information are not selector inputs.

This is cross-pair predictor transfer with **pair-specific calibration**, not deployment to an entirely unseen pair without any labeled calibration data. It is also development evaluation: architecture and K were selected using the four pairs' policy-validation results.

At the more precise 50,000-future label setting:

| Rule | Movement authorized | Estimated unsafe authorizations, out of all contexts | Mean pair-level pooled CVaR50 improvement |
| --- | ---: | ---: | ---: |
| Always static | 0% | 0% | 0 |
| Always moving | 100% | 69.5% | -0.00015837 |
| Choose by policy validation | 100% | 69.5% | -0.00015837 |
| Uncalibrated prototype-feature predictor | 69.5% | 60.625% | -0.00017529 |
| Primary calibrated prototype-feature rule | 0% | 0% | 0 |

There are 800 test contexts in total. The uncalibrated prototype predictor authorized movement in 556; estimated CVaR50 was worse in 485 of those, approximately **87.2% of authorizations**. These harm counts use Monte Carlo point labels, so they are not counts of perfectly known population outcomes.

The reported financial gain is the average of four pair-level pooled comparisons. Each pair's strategy CVaR is recomputed from the selected policies' gain distributions across contexts; it is not an average of context CVaRs. These quantities can disagree. No evaluated selector delivered a positive mean pair-level pooled CVaR50 gain over always static.

Prototype features did not demonstrate added predictive value. The prototype-augmented ridge model had worse prediction error than the market-only ridge model in all four held-out pairs. Its rank correlations with estimated moving disadvantage were approximately -0.88, -0.64, +0.39, and -0.83. In three pairs it often ranked favorable and unfavorable contexts in the wrong order, rather than merely being slightly inaccurate.

### A useful clue: the relationship can reverse across trained pairs

An exploratory calculation using only the saved **training contexts** gives the following Spearman correlations between initial implied volatility and moving disadvantage. Positive disadvantage means moving performs worse than static.

| Trained pair | Volatility versus movement disadvantage |
| ---: | ---: |
| 141003 | +0.94 |
| 141009 | -0.64 |
| 141017 | +0.52 |
| 141029 | -0.86 |

In plain terms, higher volatility is associated with worse relative movement performance for two fitted pairs, but better relative movement performance for the other two. Routing concentration shows a similar sign reversal. These are associations across varying contexts, not isolated causal effects of volatility.

**Answer.** We found evidence of model-specific structure, but not a transferable rule for exploiting it. A simple statement such as "use moving prototypes when volatility is high" is not supported. A selector may need information about the particular trained policy's response, or a small amount of pair-specific adaptation data, rather than market conditions alone.

This result concerns the selected K=250 pair family. It does not establish that all possible moving models or deployment rules fail.

## 9. Part E: Does better label precision make cautious selection useful?

**Problem.** The true CVaR advantage in a context is not directly observed. It is estimated from simulated futures, and small effects can be overwhelmed by that estimation noise. Calibration may then become too conservative to authorize anything useful.

**Test.** Compare labels based on 10,000 futures with labels based on 50,000 futures. Test residual calibration and a finite grid of authorization thresholds with explicit multiplicity handling. Ambiguous calibration outcomes count as potentially harmful rather than being treated as safe.

The extra simulation improved measurement:

| Diagnostic, across 800 test contexts | Result |
| --- | ---: |
| Contexts whose label interval includes zero, 10,000 futures | 75.75% |
| Contexts whose label interval includes zero, 50,000 futures | 43.875% |
| Point-label signs that change between the two precision levels | 16.875% |
| 50,000-future intervals entirely favoring movement | 11.75% |
| 50,000-future intervals entirely favoring static | 44.375% |

The interval widths fell by roughly 55%. These are pointwise bootstrap classifications, not simultaneous certification of every context's true CVaR advantage.

However, the primary prototype-feature risk-grid rule authorized **zero** test contexts for every pair, at both precision levels. The residual-calibrated prototype rule also authorized none. The procedure fell back to static, avoiding exposure to a generally weak selected moving candidate, but did not outperform an always-static policy. Other rules occasionally authorized small numbers of contexts without producing positive average financial value.

There are at least three distinct obstacles: small or rare benefits for the selected candidate, noisy labels, and poor transfer of predictor scores. More futures addressed the second but did not fix the first or third. In some calibration folds even the most restrictive finite-grid candidate authorized many contexts because score distributions shifted between fitted pairs. This is worth diagnosing, but thresholds should not simply be relaxed after seeing test results to force nonzero authorization.

The intended risk is the joint probability of authorizing movement **and** suffering a context-level CVaR50 disadvantage. It is not the harm probability conditional on authorization, and it is not the pooled portfolio CVaR. The artifacts explicitly mark `certified_risk_guarantee=false`: bootstrap bounds on noisy Monte Carlo labels do not establish a theorem for true population CVaR under unbounded simulated gains.

**Answer.** Label precision improved substantially, but useful calibrated deployment did not emerge. Zero observed harm from never moving is a functioning fallback, not the desired publication result.

## 10. Interpretability and numerical stability

All **136 prototype-model checkpoints passed the implemented explanation audit**; the four vanilla models are not applicable. Prototype-weighted reference trades reconstructed the reported model action to numerical precision. Prototype locations remained within the prescribed neighborhood of training reference states, with maximum nearest-state distance approximately 0.00250011, within numerical tolerance of the 0.0025 limit.

This supports the claim that the tested models retain their reference-based decision structure and local proximity to real training states. It does not prove that every learned reference is an exact observed state, that explanations are causal, or that a human would find them understandable without further analysis.

All accepted-moving selected checkpoints actually moved. At K=500 all 32 eligible prototypes moved in each seed; the mean of the four maximum-displacement measurements was about 0.000826. This was constrained but genuine learning of locations.

Numerical stability is improved only selectively. K=500 accepted movement has less extreme logged pre-clipping gradients than its accepted-static counterpart in these four seeds, but other settings still exhibit very large gradient spikes. Local behavioral checks did not uniformly remove instability. We should not equate finite completed training with a solved optimization problem.

## 11. What this means for the two paper directions

| Intended contribution | V14 evidence | Current assessment |
| --- | --- | --- |
| Better controlled movement | Exact evaluated updates are retained; all accepted models move; K=500 gains in 4/4 seeds | A concrete development lead, not established superiority |
| Smaller interpretable model with comparable performance | Six-size sweep completed; K=500 remains strongest on mean absolute prototype CVaR50 | No demonstrated compactness advantage |
| Preserved reference-based explanations | All 136 prototype checkpoints pass current audit | Supported within the scope of this audit |
| Learn transferable benefit conditions | Strong pair-specific associations, but cross-pair prediction often reverses the ordering | Useful diagnosis, unsuccessful deployment predictor |
| Calibrated selection improves hedging | Primary rule always falls back to static; uncalibrated rule is harmful on average | Not demonstrated |
| Valid population-risk guarantee | No certified guarantee asserted in artifacts | Still theoretical and statistical work to do |

The performance route currently has the clearer actionable lead: accepted movement at K=500. The conditional-deployment route remains interesting, but V14 makes the need for policy-specific information or adaptation more concrete. It does not support adding a generic selector to the current model and claiming the combined method works.

The supervisor's methodological framing permits a valuable result without universally beating benchmarks. Nevertheless, negative findings alone do not automatically make a strong paper. A convincing submission needs a sufficiently novel method, a rigorous characterization of the observed behavior, or an effective selection procedure with clearly scoped evidence and assumptions.

## 12. Recommended next steps

1. **Diagnose selection reliability using the saved results before launching another large grid.** Compare validation rankings, checkpoint trajectories, and independent path-level uncertainty. Determine whether movement effects are below the resolution of the current selection procedure. Develop replicated validation or a stability-aware selection criterion without choosing it against the existing holdout and calling that confirmation. Success means validation choices predict held-out relative performance more reliably, not merely better-looking validation scores.

2. **Carry forward K=500 accepted movement as the primary candidate, with its accepted-static comparator and ordinary static control.** Retain K=350 reference movement as a cheaper secondary mechanism control. Do not broaden to all failed caps, penalties, and sizes. First decide what improvement is practically meaningful and whether the current tiny effect could justify its training cost. A later frozen confirmation needs enough independent seeds for that effect, not simply more futures for the same four models.

3. **Separate within-pair learning, cross-pair transfer, and adaptation.** On development contexts compare a predictor trained within a known pair, the current predictor transferred from other pairs, and transfer plus a small fixed budget such as 20/50/100 labeled training contexts from the new pair. Keep these adaptation contexts separate from calibration. This directly tests whether pair-specific offset or slope differences explain failure. A simple adapted predictor should be tried before a larger neural selector.

4. **Evaluate selection on a genuinely promising candidate family.** The current selector tested K=250, not the stronger K=500 lead. A new K=500 context experiment can test whether a better candidate creates useful selection opportunities. Compare always static, always moving, validation-only choice, market-only selection, and prototype-informed selection. The selector must improve actual pooled CVaR beyond those controls, not merely classify estimated context signs better.

5. **Use additional simulations where label uncertainty matters.** Consider a prespecified precision-escalation rule for ambiguous fitting/calibration contexts instead of multiplying all contexts uniformly. Account for adaptive estimation if making inferential claims. Choose any nonzero practical harm tolerance in advance, not to rescue the present test results. Increasing precision cannot compensate for a predictor that ranks contexts backward.

6. **Develop the risk statement with the supervisor.** Specify whether the goal is joint unsafe-authorization probability, conditional harm, or another risk; distinguish this from the financial CVaR objective. Work out the assumptions and treatment of estimated labels before asserting a conformal guarantee. Useful authorization and better financial outcomes must be measured alongside risk.

7. **Confirm the final method only after development.** New fitted policies and untouched contexts are needed after choosing the movement and adaptation procedures. Preserve all seeds, report effect magnitude and uncertainty, retain CVaR5 safeguards, and repeat the explanation audit. Black-Scholes and empirical studies can then test the scope of the claim; they do not need to be added to every immediate diagnostic experiment.

The immediate goal should not be "make a confidence interval positive somehow." It should be to resolve two specific bottlenecks: selecting a genuinely better moving policy, and learning a benefit rule that accounts for which policy was actually trained. A useful next result would combine a meaningful matched movement effect with nontrivial, beneficial deployment choices. V14 has not delivered that combination yet.

## Evidence and reading guide

- [Main V14 notebook](../../../notebooks/moving-prototypes-v14-controlled-movement-deployment.ipynb): Parts A-C, plots, and historical Part D interruption.
- [V14 recovery notebook](../../../notebooks/moving-prototypes-v14-resume-selector.ipynb): completed D/E and final completion checks.
- [Prespecified study design](../../V14_STUDY_PLAN.md): comparisons, loss conventions, selection rules, and validity limits.
- [Matched summary](tables/summary.csv) and [per-seed effects](tables/paired_seed_effects.csv).
- [Model metrics](tables/metrics.csv), [validation/holdout scores](tables/validation_holdout.csv), and [size-selection ranking](tables/selector_pair_ranking.csv).
- [Selector results](tables/selector_results.csv), [predictor diagnostics](tables/selector_diagnostics.csv), [context labels](tables/selector_contexts.csv), and [validity statement](tables/selector_validity.json).
- Figures: [prototype-size sweep](figures/prototype_size_sweep.png), [validation versus holdout](figures/validation_holdout.png), and [selector tradeoffs](figures/selector_tradeoffs.png).

These compact exports are included for readers without the local run cache.
[The export manifest](export_manifest.json) records source and destination hashes.
All copied tables/figures retain their original content except `selector_contexts.csv`,
which omits the machine-specific `path` column; all scientific columns are retained.
Raw paths, fitted checkpoints, and per-context outcome batches remain local.

Run directory: `.deephedging_real_runs/moving_prototypes_v14/large/4544f72040e0`. The exploratory across-seed intervals use mean +/- t(0.975, 3) times the sample standard deviation divided by sqrt(4). The feature correlations above are descriptive calculations from fitting contexts only. Neither is presented as a new preregistered confirmatory analysis.
