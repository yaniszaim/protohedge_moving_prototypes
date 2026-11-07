# V12 completed study: results, interpretation, and next decisions

Reviewed October 2, 2026. Source run: `.deephedging_real_runs/moving_prototypes_v12/large/c8ce14a90e32`.

## 1. The result in plain language

V12 successfully completed a substantial controlled study. The complete moving-model training procedure improves extreme-tail hedging over the original-style static PyTorch ProtoHedge baseline in both simulation worlds. Those two CVaR5 comparisons have positive reported 95% confidence intervals.

However, a static model given the same additional training, frozen projection, and tail-focused objective also improves. Comparing movement against that stronger control leaves a small negative average effect in Black-Scholes and a small positive but uncertain effect in stochastic volatility. Neither movement-specific CVaR5 interval excludes zero. The prespecified two-world performance claim failed.

The interpretation checks passed, the paired branches began identically, and prototype movement actually occurred in 30 of the 32 selected moving checkpoints. V12 therefore establishes that controlled movement can be implemented while preserving the tested explanation structure. It does not establish that movement itself improves population CVaR5 in either world.

The most defensible next performance direction is a narrower stochastic-volatility study with better conditioning and a controlled prototype-count comparison. The methodological direction is also viable as a research question: can we predict and control when authorizing a moving model is harmful? V12 supplies evidence of heterogeneous effects, but it has not implemented or validated that authorization rule.

![CVaR5 comparison](cvar5_comparisons.png)

## 2. What ran and what was verified

| Stage | Design | Completed neural fits |
|---|---|---:|
| Screening | 11 movement settings, 3 seeds per world, 100 prototypes | 108 |
| Promotion | 6 retained settings, 6 new seeds per world, 100/500 prototypes | 120 |
| Confirmation | One locked setting, 16 new seeds per world, 4 neural models | 128 |
| Total | 50 world/seed contexts across all stages | 356 |

Promotion has fewer fits than the notebook's upper bound because multiple candidates share the same static control. There are no missing promotion fits implied by that upper-bound counter.

Each context used 12,000 simulated training paths and 3,000 validation paths. Vanilla Deep Hedging and the static prototype base each trained for 800 epochs. Each continuation trained for 350 epochs, using validation checkpoint selection. Repeating epochs reuses the training sample; it does not create 800 independent datasets. The 20 simulation steps use `dt=0.02`; these should not be described as 20 daily empirical observations.

Confirmation used 100,000 test paths per world/seed/environment and a separate 5,000-path interpretation audit. Black-Scholes has six evaluation environments and six strategies including analytical delta and unhedged baselines. Stochastic volatility has nine environments and five strategies. This produced 1,296 evaluation rows. The 32 matched-distribution test batches contain 3.2 million paths shared by the compared strategies. Stress environments reuse seed structure and are not independent extra model replications.

Verification performed for this interpretation:

- All 128 confirmation state files match their recorded SHA-256 hashes.
- All 176 matched-distribution strategy evaluations have finite saved gains.
- CVaR50, CVaR5, and CVaR1 recomputed from those gains agree with the result table; maximum absolute discrepancy is below `1e-16`.
- No duplicated world/environment/seed/model evaluation rows were found.
- All 32 branch integrity checks pass, with zero initial-loss discrepancy, zero projection change during continuation, and zero movement of inactive prototypes.
- Confirmation, summary, and artifact-inventory notebook cells completed; the saved notebook contains no error outputs.

This verifies completion, artifact consistency, metric reconstruction, and recorded branch controls. It is not a new proof of every simulator or baseline formula, or of numerical parity with the original TensorFlow implementation.

## 3. What V12 changed

The eleven screened settings belonged to five groups:

| Group | Intended improvement | Promotion outcome |
|---|---|---|
| V11 reference settings | Joint or alternating movement with the original objective | One joint setting promoted; no final gate pass |
| Separate prototype optimizer | Isolate prototype clipping and optimization; remove outward momentum at the movement boundary | Promoted; no final gate pass |
| Hybrid tail objective | Mix the original CVaR50 objective with empirical CVaR5 at weights 0.10 or 0.25 | A 0.10 setting promoted; no final gate pass |
| Sparse movement | Move 16 or 32 training-tail-relevant prototypes, with optional gradient filtering or alternation | Sparse 32 was the only final viable setting |
| Local movement bounds | Set prototype radii using nearest-prototype geometry, plus gradient filtering | Promoted; no final gate pass |

The selected model was `hybrid10_sparse32`. Its design is:

1. Train the original-style static prototype base and select its validation checkpoint.
2. Evaluate that base on training paths to identify prototypes associated with the worst 5% of outcomes. Freeze a mask selecting 32 prototypes.
3. Clone the identical checkpoint into a static continuation and a moving continuation.
4. Freeze the projection in both branches. Continue training their prototype actions using the same minibatch order and the same hybrid hedging objective.
5. In the moving branch, additionally update only the 32 selected prototype positions, using a separate Adam optimizer at learning rate `1e-5`, compared with `1e-3` for the base parameters.
6. Average prototype gradients over eight minibatches, apply usage scaling and clipping, and constrain each prototype to stay within radius `0.0025` of its initial standardized feature position. Add anchor regularization with weight `0.01` and remove outward optimizer momentum at the radius boundary.

The 32-prototype mask is fixed from training data. It is not a learned rule that decides whether movement is safe at deployment. The full bank still contains 100 prototypes in Black-Scholes and 500 in stochastic volatility. The winner uses a fixed radius and no consensus filter; adaptive-radius and consensus variants were tested but were not the selected model. The diagnostic agreement value of 1 for this winner is the implementation default when filtering is disabled, not measured perfect gradient agreement.

Writing standardized features as `x`, the relevant policy form remains

\[
w_k(x)=\frac{\exp(-\|f_\theta(x)-f_\theta(p_k)\|^2/\tau)}
{\sum_j\exp(-\|f_\theta(x)-f_\theta(p_j)\|^2/\tau)},
\qquad a(x)=\sum_k w_k(x)u_k.
\]

Here `u_k` is the reference trade vector. Movement changes `p_k`, which changes which reference trades a state resembles. In continuation, `theta` is frozen and the actions `u_k` remain trainable. For active prototypes, `||p_k-p_k^0|| <= 0.0025`; the others stay exactly fixed. The architecture still produces actions as a weighted sum of prototype actions.

For policy parameters, the hedging component of the selected objective is approximately

\[
L_{\rm hedge}=0.9L_{50}+0.1L_{5}.
\]

The implementation also fits the unhedged utility offset and adds the moving branch's anchor penalty. The empirical CVaR5 term selects the worst paths within each minibatch. Eight accumulated batches provide roughly 100 tail contributions, but this is not identical to selecting the worst 5% of one pooled 2,048-path batch. This distinction matters for future conditioning experiments.

## 4. How to read the outcomes

Gains include the short-option payoff, trading P&L, and transaction costs, without adding an option premium. CVaR5 is the average gain in the worst 5% of paths. Higher, or less negative, is better. A positive gap means the moving model did better. These numbers are normalized gain units, not percentage returns on invested capital.

The reported intervals come from 1,000 nested bootstrap replicates: paths are paired within a seed, and results are aggregated while resampling seeds. The estimand is the average of the per-seed CVaR differences, rather than the CVaR of a pooled collection of all seeds. Having many test paths reduces evaluation noise, but cannot eliminate variation across independently trained models. Here each seed also changes training data and model optimization, so those two sources of variation have not been separated.

| World | Comparator | Moving CVaR5 gap | Reported 95% interval | Seed wins |
|---|---|---:|---|---:|
| Black-Scholes | Original static base | +0.001266 | [+0.000620, +0.002038] | 14/16 |
| Stochastic volatility | Original static base | +0.002832 | [+0.001653, +0.004203] | 13/16 |
| Black-Scholes | Matched static continuation | -0.000102 | [-0.000295, +0.000042] | 8/16 |
| Stochastic volatility | Matched static continuation | +0.000240 | [-0.000103, +0.000679] | 9/16 |

The original-static comparisons are real positive findings. The whole selected training procedure reduces the magnitude of the negative baseline CVaR5 by approximately 1.37% in Black-Scholes and 1.61% in stochastic volatility. The statement supported is about this complete procedure relative to this baseline implementation.

The matched comparison isolates the incremental controlled-movement procedure. It shows no established advantage in either world. The stochastic-volatility point estimate is about 0.14% of the magnitude of the matched static model's CVaR5, considerably smaller than the total original-baseline gain.

The arithmetic makes the source of the total improvement clear:

| World | Static continuation minus original static | Moving minus static continuation | Moving minus original static |
|---|---:|---:|---:|
| Black-Scholes | +0.001368 | -0.000102 | +0.001266 |
| Stochastic volatility | +0.002592 | +0.000240 | +0.002832 |

Thus, most of the improvement is already available without moving prototypes. V12 does not fully separate the effects of additional action training, the new tail objective, and freezing the projection, because all are part of continuation. A static continuation with the original objective is needed alongside the hybrid static continuation for that further attribution.

The frozen claim also required preserving CVaR50 within a tolerance of `0.0001`. Against matched static continuation:

- Black-Scholes CVaR50 gap is approximately `-0.000076`, with interval `[-0.000168, -0.000001]`. Its lower endpoint violates the tolerance. The upper endpoint is close to zero, so avoid overstating this secondary finding as a robust large degradation.
- Stochastic-volatility CVaR50 gap is approximately `+0.000014`, with interval `[-0.000035, +0.000061]`. This clears the noninferiority threshold, but does not show superiority.

The primary confirmation rule required positive CVaR5 intervals and at least 12/16 seed wins in both worlds and against both static comparators, together with the safeguard and audit checks. Matched superiority and the Black-Scholes safeguard failed. Consequently, `paper_claim_supported=false` correctly describes the prespecified claim. It is not a verdict that no paper can be written.

## 5. What the seed results tell us

![Effects by confirmation seed](seed_heterogeneity.png)

Black-Scholes has a median movement effect of about `-0.00000068`, essentially zero, alongside several larger losses. Removing any one seed leaves its mean effect negative. This is not a promising basis for predicting a robust Black-Scholes movement improvement from a longer run of the same method.

Stochastic volatility has a positive median of `+0.000162`. Removing any one seed leaves the mean positive, between approximately `+0.000105` and `+0.000327`. That is more encouraging than an average that depends entirely on one seed. However, removing the two largest improvements reduces the mean to approximately `+0.000027`. The effect is strongly influenced by a few trained models, and the spread is large relative to its mean.

Examples in stochastic volatility:

- Seed 83009 improves by `+0.002259` against matched static.
- Seed 83011 improves by `+0.001195`.
- Seed 83071 improves by `+0.000999`.
- Seed 83017 loses `-0.000972`.
- Seed 83047 loses `-0.001072`.

These examples demonstrate heterogeneity, not a deployable selection rule. Choosing seeds after looking at their test outcomes is not evidence that future good cases can be identified. The leave-one-out and top-two-exclusion calculations are descriptive sensitivity checks, not alternative primary tests.

The promotion results explain why this model was selected: it showed average CVaR5 improvements of about `+0.000429` in Black-Scholes and `+0.000290` in stochastic volatility, with 4/6 seed wins in each. Black-Scholes' median improvement was only `+0.000007`. Confirmation reversed the Black-Scholes mean and revealed that the stochastic-volatility improvement remained uncertain. This is exactly the kind of development optimism the fresh-seed confirmation stage was meant to detect.

## 6. Interpretability and mechanism evidence

All 32 selected moving models pass the current audit. Specifically:

- Maximum action-reconstruction error is about `5.77e-7`. The saved decisions can be reconstructed from prototype weights and reference actions to floating-point precision.
- The maximum nearest-training-state distance is at most approximately `0.0025` in standardized feature coordinates, consistent with the tight movement bound.
- Both branches' projection parameters remain unchanged during continuation, so the measured contrast is not caused by one branch learning a different projection.
- Inactive prototypes do not move. The 32 allowed prototypes move in 30/32 selected checkpoints.
- Routing depends on the current state and used prototype actions are nonconstant.
- Black-Scholes hedge positions have mean correlation approximately 0.972 with analytical delta, although weaker seeds have materially larger hedge errors.

Two moving runs selected epoch -1, the initial checkpoint: Black-Scholes seed 83033 and stochastic-volatility seed 83003. Both completed their requested training, but validation preferred the starting state. They are legitimate outcomes of the prescribed selection procedure and should remain in the aggregate. They also mean it would be inaccurate to claim that every deployed checkpoint has moved prototypes.

Average drift over the entire bank is `0.000348` in Black-Scholes and `0.000065` in stochastic volatility. This difference is partly mechanical: only 32/100 versus 32/500 prototypes can move. Restricting the average to allowed prototypes gives approximately `0.00109` and `0.00102`, respectively. Reporting whole-bank drift alone would misleadingly suggest much less active-prototype movement in stochastic volatility.

The effective number of prototypes is `1 / sum_k usage_k^2`. It is a concentration measure, not a count of all prototypes that are ever used:

| Moving model | Bank size | Mean effective number | Median effective number | Mean largest usage share |
|---|---:|---:|---:|---:|
| Black-Scholes | 100 | 66.17 | 80.07 | 7.9% |
| Stochastic volatility | 500 | 8.66 | 3.42 | 38.5% |

Matched static stochastic volatility already has a similarly low mean effective count of 8.36. Movement did not create this concentration, and did not substantially resolve it. This motivates a prototype-count and routing-geometry study, but does not prove that unused or rarely used prototypes can be discarded without hurting tails.

The current audit establishes exact attribution and small displacement relative to a training-state bank. It does not establish human interpretability, a global financial-state manifold guarantee, or semantic stability under every stress environment. The realism thresholds for moving models are heuristic; the small reported distances are stronger evidence than the Boolean alone. Financial-coherence testing is implemented against analytical delta in Black-Scholes; it is automatically accepted for stochastic volatility and is not an independent stochastic-volatility financial-coherence result. Interpretation audits were performed on matched-distribution audit paths, not every stress distribution.

## 7. Training stability and benchmark performance

All saved confirmation traces have finite gradient diagnostics, but large pre-clipping gradients remain. The largest recorded epoch-average prototype-gradient norms in moving continuation are around `4.13e6` in Black-Scholes and `3.08e4` in stochastic volatility. These are measurements before clipping, not the size of the executed parameter steps.

The original static base is particularly fragile: projection-gradient diagnostics reach approximately `1.8e13` and `4.6e14` in the respective worlds. Fifteen of sixteen stochastic-volatility static-base runs have at least one recorded epoch-average gradient norm above 1,000. Their median selected epoch is 258 despite 800 completed epochs, and final validation loss is often substantially worse than the best checkpoint. More epochs at the same settings are therefore not an obvious solution. A development-only learning-rate/conditioning audit is justified, applied symmetrically to static and moving comparisons.

The whole-bank movement radius is tiny, but the learned projection can amplify small coordinate changes into large changes in distances, routing, and later positions. Raw feature distance alone is therefore not a complete stability control. This is a mechanism hypothesis supported by the architecture and diagnostics, not a causal result established by V12.

Average matched CVaR5 values are:

| Strategy | Black-Scholes | Stochastic volatility |
|---|---:|---:|
| Analytical Black-Scholes hedge | -0.073379 | Not available |
| Vanilla Deep Hedging | -0.075147 | -0.166026 |
| Original static ProtoHedge | -0.092069 | -0.175421 |
| Matched static continuation | -0.090701 | -0.172829 |
| Moving V12 | -0.090803 | -0.172589 |

The moving model does not close the average gap to vanilla. Several weak Black-Scholes prototype seeds heavily affect its average; most static seeds are much closer to the vanilla benchmark. A fair account must retain those weak seeds and investigate why training produces them.

Moving continuation has slightly lower average transaction costs than matched static: approximately `0.00000324` lower in Black-Scholes and `0.00001187` lower in stochastic volatility. These are descriptive means; this report has not constructed cost confidence intervals. All prototype strategies have zero reported trade-bound occupancy on the matched tests. There is therefore no observed bound-usage problem for V12 movement to fix in these tests.

The saved gross hedge-error metrics omit the premium and trading costs, while gains include costs but omit the premium. Negative average gains and near-certain negative terminal gains should not be described as near-certain premium-adjusted hedge failure. Also, `expected_training_utility` reports the learned original monetary utility component, not the entire hybrid training loss.

## 8. Stress tests: evidence of conditional behavior, not a validated selector

These are mean CVaR5 differences against matched static. Formal saved primary inference covers only the matched environments.

| World and stress | Mean gap | Median gap | Wins |
|---|---:|---:|---:|
| Black-Scholes, high volatility | +0.000973 | +0.000015 | 8/16 |
| Black-Scholes, midpoint volatility shift | +0.000615 | -0.000006 | 7/16 |
| Black-Scholes, low volatility | -0.000203 | -0.000002 | 7/16 |
| Stochastic volatility, high initial volatility | -0.005329 | -0.001536 | 6/16 |
| Stochastic volatility, midpoint volatility shift | +0.001352 | -0.000451 | 6/16 |
| Stochastic volatility, low volatility of volatility | +0.000295 | +0.000141 | 10/16 |
| Stochastic volatility, weak leverage | +0.000315 | +0.000050 | 10/16 |

The large loss at high initial volatility is a material robustness concern. The positive mean after a midpoint shift is not consistent success: most seeds lose and a few large gains pull the average upward. Large stress means alone should not motivate a claim of robust superiority. These tests suggest where conditional deployment might matter, while fresh data are required to test a rule designed after seeing them.

## 9. Path 1: a realistic next performance study

The original two-world claim is currently unsupported. Your revised aim of a convincing effect in either world is reasonable, but must become a new, explicitly narrower hypothesis before another confirmation set is opened. Stochastic volatility is the stronger candidate. The evidence does not justify treating a Black-Scholes improvement as equally likely.

First use existing artifacts to diagnose failures, with no new model fitting: compare training/validation features, projection sensitivity, active-tail mass, clipping frequency, and held-out effects. Investigate whether the static base already has poor routing before movement begins. Separate hypotheses inferred from these diagnostics from actual confirmation results.

A bounded development experiment could use four arms at `K=100` and `K=500`, across four fresh stochastic-volatility seeds: original-objective static continuation, hybrid-objective static continuation, the present sparse-32 movement, and one new movement method with a constraint on routing or action change. That is 32 continuations, eight static-base fits, and four reusable vanilla source fits, or 44 neural fits. Keep the current training budgets initially so model size and movement method remain interpretable comparisons. Add `K=50` only if the first count comparison warrants it.

For the new method, retain raw-state anchoring for case realism, but constrain the change in the actual routing function over a fixed training-state bank. One possible design is

\[
\frac{1}{|B|}\sum_{x\in B}
D_{\mathrm{KL}}\big(w_{\theta,P_0}(x)\;\|\;w_{\theta,P}(x)\big)\leq\eta.
\]

Here the projection is frozen in both terms. An action-change penalty is an alternative. This directly controls the decision mechanism affected by movement; its hyperparameters still require development-only tuning. Raw-state and functional constraints serve different purposes and can be used together.

Before expensive confirmation, check whether gains survive more than one initialization for the same simulated training set. A crossed dataset-seed and optimizer-seed diagnostic would distinguish sensitivity to sampled paths from sensitivity to optimization, which V12's single seed per context cannot do.

Improve development selection using an independent, larger tail-evaluation set or multiple validation draws, and a prespecified checkpoint rule. A 3,000-path validation set contains only about 150 CVaR5 tail paths, and many epochs and candidates are compared on it. The V12 test split remained separate, but a noisy validation selection process can promote unreliable candidates.

Only promote a model that shows a practically meaningful effect, acceptable lower-tail robustness, and sufficient seed consistency. Estimate the fresh confirmation sample size from development variability and a prespecified meaningful effect, not from how many extra seeds might make V12 significant. An illustrative normal calculation using V12's stochastic-volatility effect and seed spread suggests roughly 90 seeds for 80% power at that small effect; this is not a reliable power design because the effect is estimated noisily and the bootstrap/selection setting is more complex. It illustrates why reducing variability or obtaining a larger effect is preferable to simply doubling the run.

If development fails, stop the performance branch under a fixed compute budget. If it succeeds, freeze one setting, one primary world, one primary metric, controls, and sample sizes, then run new confirmation seeds. Keep Black-Scholes as a secondary generalization test if appropriate. Do not retroactively reinterpret V12 as a successful one-world trial: neither movement-specific CVaR5 interval is currently positive.

## 10. Path 2: make conditional deployment a real method

Professor Banerjee's point that benchmark superiority is not mandatory remains applicable. The stronger methodological question is whether we can authorize a moving policy in useful cases while limiting harmful authorizations. Heterogeneity alone is insufficient: a proposed selector must use information available before the decision and must outperform always using static at a useful authorization rate.

V12 exported 138 development rows, but these come from only 18 world/seed contexts, with multiple related candidates per context. They are not 138 independent calibration observations. The confirmation export contains metric/comparator rows from only 32 model contexts. No selector was fitted, no threshold was calibrated, and no unsafe-authorization guarantee was evaluated. Splits for a future selector must group shared seeds and models, and data used to design that selector cannot also be described as untouched final evaluation.

Two different targets must not be conflated:

1. **Episode target:** Does the moving policy incur more loss than static by a tolerance on this episode? Define `D=L_moving-L_static`, authorize with decision `A`, and control `P(A=1 and D>epsilon)` while reporting `P(A=1)` and `P(D>epsilon | A=1)` separately. The joint risk and the conditional risk have different denominators and different guarantees.
2. **Model/context target:** Does the moving policy have worse population CVaR5 than static in this deployment context? One labeled unit is a model/context pair with enough independent simulation to estimate the CVaR difference. A path-level label or a four-metric row cannot serve as an independent context-level label. Simulation error in the estimated CVaR labels must be accounted for.

The model/context target connects most directly to the present performance claim. The episode target is cheaper to study with fixed trained models, but requires a genuinely informative decision context. Many V12 episodes begin with essentially the same observable state, so one cannot assume a useful episode-start gate can distinguish their later outcomes. Introduce observable varying contexts, or use past history at a later decision time and evaluate the resulting sequential policy explicitly. Future realized volatility, terminal returns, and hindsight regime labels cannot be decision features.

For an episode-level rule, a one-sided conformal upper bound `U(X)` on excess loss and authorization only when `U(X)<=epsilon` can imply a marginal joint unsafe-event bound through the miscoverage event, under the required exchangeability assumptions. It does not automatically bound the error rate among authorized cases, give conditional coverage for every regime, or control population CVaR degradation. Controlling the latter quantities requires an appropriate risk-calibration construction and its own assumptions. Ordinary conformal risk control addresses expected monotone losses; Learn then Test offers a framework for choosing thresholds using valid risk tests. These are starting points for a derivation, not guarantees already inherited by our hedging selector. See [Conformal Risk Control](https://arxiv.org/abs/2208.02814) and [Learn then Test](https://arxiv.org/abs/2110.01052).

A concrete workflow is: freeze the prediction target and tolerances; train a simple score on development contexts; select a threshold on separate calibration contexts with valid risk testing; evaluate once on fresh contexts; report unsafe risk, conditional false-safe rate, authorization rate, whole-policy CVaR, and performance by regime. Compare with always static, always moving, and a simple validation-based selection rule. An oracle chosen from test outcomes may appear only as a labeled unattainable upper benchmark.

The guarantee should first be tested under a specified simulation distribution of deployment contexts. Stress shifts outside that distribution require separate testing or additional assumptions. Marginal calibration does not certify arbitrary distribution shift. A gate that always falls back has low unsafe risk but supplies no useful deployment benefit; an authorization-rate requirement is essential.

PPI need not be forced into this experiment. The current simulation already supplies outcomes for all evaluated paths. A later PPI application requires a credible costly gold-label/inexpensive-proxy distinction and a clearly stated estimand.

## 11. Where this leaves the paper

Relative to the project's start, we now have a working moving-prototype architecture, multiple constrained alternatives, empirical exploration, a corrected evaluation pipeline, simulation comparisons, objective/schedule-matched controls, explicit prototype diagnostics, and a completed fresh-seed confirmation test. V12 strengthens the evidence that the training procedure can improve tails while retaining the tested prototype explanation, and sharpens the evidence that the incremental movement effect is small and inconsistent.

Defensible current wording is: "A sparse, constrained moving-prototype procedure preserves the tested action-decomposition and training-state proximity properties and improves CVaR5 relative to the original-style static baseline. Objective-matched static continuation explains most of that improvement, and we do not establish an incremental movement advantage across training seeds."

A stronger performance paper needs a new, independently confirmed movement advantage against a strong static control in a clearly declared setting, ablations identifying the mechanism, stable baseline training, meaningful effect sizes, and adequate interpretation and stress evidence. Demonstrating both worlds is desirable, but a coherent one-world contribution with explicit failure conditions can still be worth pursuing. Relevance and novelty need a literature comparison; statistical significance alone does not establish publication quality.

A stronger methodological paper needs a selector that controls a precisely defined harmful-deployment risk at a useful authorization rate, an appropriate mathematical argument, calibration validated over repeated independent trials, and a systematic account of failure under changed distributions. Adding standard conformal intervals to a negative result is not by itself a substantial contribution.

The immediate recommendation is a limited stochastic-volatility mechanism study alongside the design of the conditional-deployment target with Professor Banerjee. Do not spend another large run solely on more epochs. Use the next computation to resolve a specific mechanism or guarantee question, then decide which publication claim the evidence can sustain.

## Reproducing this report's descriptive calculations

Run `python docs/reports/v12-2026-10-02/analyze_results.py` from an environment with NumPy, pandas, and matplotlib. It reads existing artifacts, verifies saved gains and state hashes, and regenerates the comparison figures and descriptive CSVs in this directory. It performs no training or new bootstrap confirmation and does not modify the V12 run directory.
