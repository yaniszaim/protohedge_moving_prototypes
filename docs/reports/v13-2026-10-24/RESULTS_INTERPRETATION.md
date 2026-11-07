# V13 results: targeted movement and conditional deployment

Review date: October 24, 2026.

Study: `.deephedging_real_runs/moving_prototypes_v13/large/0f5d1d705ae1`.

## 1. Executive conclusion

V13 completed its intended development program. It tested five ideas with substantial training, not just smoke tests. It found genuine improvements for some fitted moving models and implemented an initial way to choose between moving and static policies using observable market information. It did **not** establish a reliably superior moving-prototype training method across seeds, nor a statistically certified deployment-safety guarantee.

The clearest performance improvement comes from one of three training seeds. Several moving variants improve both CVaR50 and CVaR5 in that seed, but the strongest average CVaR50 result comes from the existing reference movement method, not a new V13 component. The smaller prototype bank gives movement more room to help, but its absolute performance is worse on average than the larger static bank. This is an important limitation of the apparent success.

The conditional-deployment results are a useful new development: on separately generated test contexts, simple predictors can distinguish many favorable and unfavorable comparisons. Conservative calibration greatly reduces observed harmful authorizations, but sometimes rejects movement everywhere, or discards most of its available benefit. One of the three candidate "moving" policies actually selected its unchanged starting checkpoint, so that part of the selector evidence concerns choosing between two static policies, not identifying benefits caused by movement.

The most defensible next direction is a combined paper: a specific controlled-moving method, an explanation of its dependence on the starting policy and market conditions, and an independently evaluated rule for choosing whether to deploy it. V13 is evidence that this is worth investigating, not a completed demonstration of that paper's main claims.

## 2. What ran, and what was checked

### Completed workload

| Component | Completed workload |
| --- | --- |
| Environment | Stochastic volatility; no Black-Scholes transfer or empirical-ticker experiment in this run |
| Training seeds | 131003, 131009, 131017 |
| Training/validation paths | 20,000 / 8,000 per seed, shared within the relevant comparisons |
| Base training | 800 epochs for vanilla Deep Hedging and each static prototype base |
| Continuation training | 400 epochs per branch, with validation checkpoint selection |
| Prototype counts | 100 and 500 |
| Completed hedging fits | 45: nine source/base fits and 36 continuations |
| Main evaluation | 100,000 common evaluation paths per seed; each compared policy uses the same paths |
| Explanation audit | 5,000 separate paths per seed |
| Selector data | 100 training, 100 calibration, and 100 test contexts for each of three fixed policy pairs |
| Selector labels | 10,000 paired simulated futures per context, or nine million futures across all 900 contexts |
| Logged training time | Approximately 44.1 hours, excluding evaluation and other overhead |

The 45 policy evaluations do not constitute 45 independent sets of market evidence: paths are intentionally paired. Likewise, 900 selector contexts do not constitute 900 independently trained policies. There are still only three training seeds. This was explicitly a development study, not a frozen final confirmation study.

All bases and branches trained for their full scheduled budgets. Validation selected the checkpoint used for evaluation; it did not necessarily select the final epoch. For continuations, the unchanged starting checkpoint was eligible and is recorded as epoch `-1`.

### Review checks

- All 45 fits have completed metadata and finite, 100,000-path evaluation arrays. The saved notebook contains no recorded error outputs.
- Independently recomputing mean gain, CVaR50, and CVaR5 from those arrays reproduced the metrics table to within approximately `1e-16`.
- All 45 checkpoint hashes match their reported evaluation checkpoints. The current study-code fingerprint matches the saved protocol.
- All 36 continuation checkpoints were checked against their base: the projection remained unchanged, all static branches retained their prototype positions, and the recorded starting-checkpoint hashes match.
- All 900 selector context records are present, with 100 records in each split for each seed.

These checks support the consistency of the completed artifacts. They are not a new end-to-end verification of every financial-model assumption, a reproduction of every number in the original ProtoHedge paper, or a rerun of training.

### What the comparisons mean

The primary metric is **CVaR50 of gains**: average gain among the worst half of simulated outcomes. CVaR5 averages the worst 5%. Higher is better for both. Differences below are moving minus matched static, in normalized gain units, not percentage investment returns.

V13 uses the CVaR50 objective throughout its main comparison. It does not reproduce V12's selected 90% CVaR50 / 10% CVaR5 hybrid objective. The reference movement method retains earlier movement mechanics but is trained under V13's objective and data budget.

The static comparator receives the same continuation budget and starts from the same base as its moving counterpart. Both can adjust reference actions while keeping the learned similarity projection fixed. Therefore, unlike comparison only with the original base checkpoint, these comparisons control for the benefit of extra action-layer training.

The reported 95% bootstrap intervals resample paired evaluation paths for a **fixed fitted model pair**. They measure simulation uncertainty for that pair. They do not provide a confidence interval for performance across new training seeds, and the many exploratory comparisons were not a multiplicity-adjusted final hypothesis test.

## 3. Main performance results

### Across the three seeds

| Moving method | K | Mean CVaR50 change | Median CVaR50 change | Seeds improved | Mean CVaR5 change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference movement | 100 | +0.000572 | +0.000029 | 2/3 | +0.002072 |
| Tight decision-change limit | 100 | +0.000312 | +0.000033 | 2/3 | +0.001209 |
| Loose decision-change limit | 100 | +0.000439 | +0.000029 | 2/3 | -0.000973 |
| Trial selection only | 100 | -0.000090 | -0.000102 | 0/3 | +0.000090 |
| Tight limit plus trial selection | 100 | +0.000444 | +0.000033 | 2/3 | +0.002581 |
| Moving plus setback penalty 0.1 | 100 | +0.000136 | 0.000000 | 1/3 | -0.002137 |
| Moving plus setback penalty 1.0 | 100 | -0.000021 | -0.000003 | 1/3 | +0.000911 |
| Tight decision-change limit | 500 | +0.000012 | +0.000002 | 2/3 | -0.000146 |

Penalty rows compare moving against a static branch with the same penalty. Other rows compare against ordinary static continuation at the same K. A zero effect is not counted as an improvement.

### Why the positive means are not enough

| Seed | Reference: CVaR50 change | Tight limit: CVaR50 change | Tight + trial: CVaR50 change |
| --- | ---: | ---: | ---: |
| 131003 | +0.000029 | +0.000033 | +0.000033 |
| 131009 | -0.000133 | -0.000133 | -0.000133 |
| 131017 | +0.001821 | +0.001037 | +0.001431 |

The third seed supplies most of the positive average. If that seed is omitted as a descriptive sensitivity check, reference movement averages approximately -0.000052 and the tight-limit method approximately -0.000050. This is not a reason to exclude the successful seed; it shows why three runs cannot establish robustness.

There is nonetheless a real result for the successful fitted pair. For seed 131017, reference movement has CVaR50 change **+0.001821**, with a path-bootstrap interval of approximately **[+0.001682, +0.001962]**. Its CVaR5 change is **+0.005754**. Thus the observed improvement for that pair is not merely imprecise simulation noise. What remains uncertain is whether the training procedure reproducibly produces such a pair.

Conversely, seed 131009's selected reference, tight, loose, and trial variants all have CVaR50 change **-0.000133**, with interval approximately **[-0.000228, -0.000056]**. Their identical results are not five independent failures: all selected the same unchanged base checkpoint. Static continuation selected a different, improved checkpoint.

The tight-limit result for seed 131003 has a barely positive path interval, approximately [0.00000089, 0.00007097]. Given the small magnitude, exploratory comparisons, and 300 bootstrap replicates, it should not be presented as decisive general evidence.

## 4. The five experiments: questions, changes, answers

### A. Limit how much movement changes a decision

**Question:** Can prototype positions move usefully without making the policy's trades change abruptly?

The underlying policy remains a weighted combination of reference trades:

\[
a(x)=\sum_{k=1}^{K}w_k(x;p_k)u_k.
\]

The moving positions receive gradient-based updates, subject to a small distance from their original training-state anchors. V13 adds a local check on each proposed prototype update: with the reference trades held fixed, measure the normalized RMS change in actions on a bank of training states. Halve the prototype step until that change falls below a fixed cap. Test tight and loose caps. This is a constraint on sampled states and prototype-only updates, not a global guarantee that full future trading behavior cannot change.

**Answer:** The tight limit is a viable conservative variant, but it did not beat reference movement on average CVaR50. Both improved in two seeds and failed in one. The reference method has mean change +0.000572; the tight method +0.000312. The loose version improved CVaR50 on average but worsened CVaR5, with a particularly unfavorable worst-tail result in seed 131017: CVaR5 change -0.003381.

The tight rule genuinely backtracked updates. At K=100 its mean accepted step fractions across the full training runs were approximately 0.95, 0.95, and 0.91; no update exhausted all backtracking attempts. The loose cap was rarely binding. This suggests that the loose variant often behaves almost like reference movement, rather than testing a substantially different mechanism.

**Interpretation:** Small input-coordinate movement can matter, and controlling its effect on actions is implementable. But the current cap is not established as a performance improvement or a cure for instability. It is calibrated from the first proposed update, which may be a poor scale for an entire training run. Future development should test whether a more meaningful action-change budget improves the tradeoff, rather than simply making the existing cap tighter.

### B. Move only prototypes whose trial changes look helpful

**Question:** Instead of permitting a fixed set of prototypes to move, can we identify which prototypes currently offer a useful improvement?

Every 25 epochs, after an initial period, the algorithm proposes small changes to eight candidate prototypes. Each proposal must improve empirical CVaR50 on two independent training-only probe sets. The accepted proposals are also checked jointly. The actual trial positions are then restored; successful prototype indices become the temporary set allowed to move during subsequent gradient updates.

**Answer:** Trial selection alone was not successful: CVaR50 fell in all three seeds, averaging -0.000090. Combining it with the tight decision-change limit was more promising: mean CVaR50 +0.000444 and mean CVaR5 +0.002581, the strongest average CVaR5 improvement among the tested methods.

However, the apparent three-seed result contains much less evidence about trial selection than it first appears:

- Seed 131003 selected epoch 4, before the first trial selection at epoch 25. Its saved combined policy is identical to the tight-only policy.
- Seed 131009 selected epoch -1, before any continuation training. Its saved policy did not move.
- Seed 131017 selected epoch 134, after trial selection had operated. Here the combination improved CVaR50 by +0.001431 and CVaR5 by +0.007361 versus static. It also improved both metrics relative to tight-only in this seed.

**Interpretation:** There is one encouraging trained example for the combination, not three independent demonstrations that the trial mechanism works. The standalone trial rule should not be a leading candidate in its present form.

A concrete weakness is that the algorithm tests one normalized gradient proposal, but then authorizes later Adam updates on other minibatches. A successful probe does not validate those subsequent updates. A useful redesign would test the actual proposed optimizer step, or retain a bounded validated step, instead of only retaining a mask of prototype identities. This would require its own controlled experiment and must not reuse validation or test outcomes as training acceptance criteria.

### C. Penalize setbacks relative to a fixed reference

**Question:** Can an additional loss discourage changes that make individual paths worse, while still allowing useful CVaR improvements?

Both static and moving branches received the same additional term:

\[
L=L_{\mathrm{CVaR50}}+\lambda\,\mathbb{E}\big[(G_{\mathrm{base}}-G_{\mathrm{candidate}})_+\big],
\qquad \lambda\in\{0.1,1.0\}.
\]

The base reference was frozen. Its gains were computed on the same market paths using its own trading decisions. Checkpoint selection still used unpenalized validation CVaR50.

**Answer:** Neither tested penalty yielded a consistent movement-specific benefit. Weight 0.1 gave mean CVaR50 change +0.000136 against its penalized static comparator, but worsened mean CVaR5 by -0.002137. Weight 1.0 gave mean CVaR50 change -0.000021, with mixed seed results.

The positive weight-0.1 result for seed 131017 also needs context: its penalized static comparator performed worse than ordinary static continuation. The moving penalized model still underperformed ordinary static on CVaR50. Beating a weakened penalized comparator is not evidence that the whole method is better than the original continuation method.

The stronger penalty did not uniformly reduce held-out average setbacks either. For example, for seed 131009 its moving model's average positive setback relative to the base was about 0.003783, versus 0.002860 for ordinary static continuation. A penalty encourages a behavior during optimization; it does not guarantee it out of sample, especially when checkpoint selection optimizes a different criterion.

**Interpretation:** These two formulations are not strong candidates for the main improvement claim. The idea is not disproven in general, but a different risk-aligned constraint would need a clear rationale. Do not describe this loss as guaranteed safe improvement, a direct CVaR5 optimization, or a successful fallback mechanism.

### D. Compare 100 and 500 prototypes

**Question:** Does a smaller prototype bank make movement more useful, particularly when a large bank uses only a few prototypes effectively?

The tight-limit method, chosen using median validation improvement, was tested at both sizes with matched static continuations.

**Answer:** Movement adds much more CVaR50 at K=100: +0.000312 on average, versus only +0.000012 at K=500. But the larger bank is substantially stronger in absolute performance on average.

| Model | Mean CVaR50 | Mean CVaR5 |
| --- | ---: | ---: |
| Vanilla Deep Hedging | -0.089683 | -0.166052 |
| Static continuation, K=100 | -0.094384 | -0.184628 |
| Reference moving, K=100 | -0.093812 | -0.182556 |
| Tight moving, K=100 | -0.094072 | -0.183419 |
| Tight + trial, K=100 | -0.093941 | -0.182047 |
| Static continuation, K=500 | -0.090252 | -0.174715 |
| Tight moving, K=500 | -0.090240 | -0.174861 |

These are descriptive averages across the three seeds. Vanilla is a reference, not a specially budget-matched continuation experiment: it trained for 800 epochs, while the prototype pipelines also received 400-epoch continuations.

For the most favorable K=100 seed, reference movement improves CVaR50 from roughly -0.098677 to -0.096856. The K=500 static policy for that same seed reaches roughly -0.089413. Therefore, the large movement gain is partly a recovery from a weak small-bank starting policy; it is not the best absolute policy available in this study.

Usage is highly seed-dependent. Static K=100 effective prototype counts are approximately 31.7, 2.2, and 2.0; K=500 gives approximately 2.3, 2.2, and 21.4. These are concentration summaries, not literal counts of nonzero weights. Movement does not systematically remove this concentration.

**Interpretation:** Fewer prototypes create an interesting movement opportunity, but "smaller moving models match the larger static model" is not supported. Future comparisons should examine both incremental benefit at fixed K and absolute performance across K. The projection/routing geometry and quality of the initial policy may matter more than the nominal bank size.

### E. Learn when to deploy the moving policy

**Question:** Can observable market information identify when the moving policy is preferable, and can a conservative threshold avoid unfavorable deployments?

The selected pair was tight-limit moving versus ordinary static continuation at K=100, locked using validation results before opening the main development evaluation. A separate selector was trained for each of the three policy pairs.

Contexts varied initial volatility, volatility dynamics, and trading costs. Predictor inputs were observable inception quotes/costs and prototype-routing/action summaries, not future gains or hidden simulator parameters. Ridge regression, a depth-two tree, and a volatility-only predictor were compared with always-static and always-moving. Separate calibration contexts supplied an upper prediction bound with an additional estimated Monte Carlo-label allowance.

This selects an entire already-trained policy for a context. It does **not** learn when to move a particular prototype during training, change prototypes online, or switch policies halfway through a hedging episode. Those would be different methods.

The outcome being predicted is:

\[
D(c)=\mathrm{CVaR50}_{\mathrm{static}}(c)-\mathrm{CVaR50}_{\mathrm{moving}}(c).
\]

Positive D means the moving candidate is worse. A calibrated rule authorizes it only if its estimated upper bound on D is at most zero; otherwise it uses static. The intended risk target is the probability of **authorizing and being worse**, not the probability of harm conditional on authorization.

#### Test results for a representative calibrated rule

Each row below uses 100 held-out contexts. Harmful choices refer to the sign of the finite-simulation context estimate, not known true population CVaR.

| Seed | Always-moving harmful contexts | Ridge-calibrated authorizations | Harmful among those authorizations | Selected pooled CVaR50 change | Always-moving pooled CVaR50 change |
| --- | ---: | ---: | ---: | ---: | ---: |
| 131003 | 26/100 | 46/100 | 0/46 | +0.000137 | +0.000221 |
| 131009 | 46/100 | 0/100 | Not applicable | 0.000000 | +0.000185 |
| 131017 | 1/100 | 19/100 | 0/19 | +0.000346 | +0.001187 |

Pooled CVaR is computed from the chosen policies' concatenated outcomes; it is not merely the average of context-level CVaR differences. The context distribution also differs from the fixed main evaluation world, so signs can differ between these experiments.

The calibrated tree authorized 56%, 0%, and 13% of contexts, with no observed harmful authorization by the point-label definition. The calibrated volatility-only rule authorized 40%, 0%, and 25%, with one observed harmful authorization in the last seed. Thus an elementary market-variable rule is already competitive; V13 has not isolated added value from prototype-specific information.

#### What is genuinely promising

For seed 131003, the calibrated ridge retains useful positive pooled CVaR50 while avoiding the 26 unfavorable contexts encountered by always-moving. The point-prediction ridge is less conservative: it authorizes 78 contexts, makes four unfavorable choices, and retains pooled CVaR50 improvement +0.000202. This is an observable risk-versus-usefulness tradeoff, not just an after-the-fact plot.

An exploratory breakdown of this seed's test contexts also suggests a concrete mechanism to investigate: in the 26 contexts with initial implied-volatility mean at most 0.20, movement improved in only three; it improved in 31 of 34 contexts between 0.20 and 0.275, and all 40 between 0.275 and 0.35. The training-fitted tree uses quote and routing summaries. These post-run observations motivate a hypothesis about volatility dependence, not a universal causal rule or an independently confirmed cutoff.

#### What remains problematic

1. **The seed-131009 candidate did not move.** Its selected epoch is -1, its prototype drift is zero, and its main evaluation gains exactly equal those of the static base. Its comparator is a later static-continuation checkpoint. The selector is therefore choosing base versus action-fine-tuned static in this seed. This is valid policy-selection evidence but not evidence about when movement itself helps.
2. **Calibration can be unhelpfully conservative.** It authorizes nothing for seed 131009. For seed 131017, always-moving improves the estimated context CVaR in 99 of 100 cases, but calibrated ridge authorizes only 19. Avoiding harm alone is insufficient if almost all useful movement is rejected.
3. **The labels have meaningful Monte Carlo uncertainty.** Context bootstrap intervals cross zero in 21, 66, and 17 test contexts for the three seeds. Among the ridge-calibrated authorizations, four contexts in the first seed and two in the third still have intervals that allow harm. Zero unfavorable point estimates is not the same as zero true risk.
4. **The uncertainty bound is not a certified true-CVaR guarantee.** Bootstrap inflation of an estimated context label does not, by itself, supply the claimed finite-sample guarantee for unknown population CVaR. The protocol and output explicitly mark this as exploratory. Near-100% coverage of estimated labels can also reflect conservative intervals rather than a useful method.
5. **Generalization across trained policies is untested.** Each selector is fitted separately to one policy pair. Hundreds of contexts establish conditional evidence for those pairs, not transfer to a new training seed or arbitrary market shift.
6. **Lower harmful-authorization frequency does not imply larger pooled CVaR.** The calibrated rules retain less pooled improvement than always-moving in these examples. Both risk and utility must be reported; they answer different questions.

**Interpretation:** This is the clearest new methodological development in V13. We now have a working, separately tested conditional-deployment experiment, rather than only a proposal. But its research contribution is not yet established beyond ordinary context-aware policy selection, and the safety guarantee remains future work.

## 5. Interpretability and training stability

### What was retained

All 42 prototype-model checkpoints passed the implemented explanation audit. Trades reconstructed exactly from prototype weights and reference actions in the recorded calculations; weights were nonnegative and summed to one within about `4.8e-7`. Maximum prototype drift and nearest-training-state distance stayed within the approximately 0.0025 standardized-coordinate radius, allowing numerical tolerance.

Of the 24 moving-design checkpoints, 18 actually retained prototype movement. Six selected an unmoved starting checkpoint. Thus "all audits passed" should not be interpreted as 24 successful examples of useful motion.

The supported claim is that the tested policy retained its weighted-reference explanation structure and local training-state proximity. It is not a claim of improved interpretability, exact correspondence of every moving prototype to a real observed state, human-validated economic explanations, or a causal explanation of its decisions. Nearest-state proximity is partly expected because the architecture explicitly constrains distance from a training-state anchor.

### What was not solved

Large gradients remain. For example, the K=100 base for seed 131017 recorded a pre-clipping base-gradient norm around `7.8e13`; selected continuation families for weaker seeds also encountered large gradients. These are finite gradients before clipping, not proof that updates of that magnitude were applied. But they show that successful completion is not the same as a well-conditioned optimization problem.

Checkpoint timing is inconsistent: some useful branches select the first five-epoch validation checkpoint, others much later, and some revert to the initial base. More epochs alone are therefore not an obvious solution. The trial mechanism's selected-policy contribution must also be evaluated only when the chosen checkpoint actually follows trial activation.

There was no trading-bound occupancy in the recorded evaluation metrics, so reduced bound usage does not explain the performance changes here. For the K=100 reference, tight, and combined methods, mean-gain differences versus static are negative in all three seeds. Their CVaR improvements are not uniform improvements in every financial outcome. In the successful third seed, they also incur more transaction cost than static.

## 6. Were the goals achieved?

| Goal | Assessment | Why |
| --- | --- | --- |
| Substantially train and test all five ideas | Achieved | All planned main fits and selector contexts completed |
| Isolate movement from extra action training | Largely achieved for the intended matched comparisons | Shared bases, fixed projections, matched continuation budgets; selected checkpoints still represent the full training/selection procedure |
| Demonstrate useful movement for some fitted SV models | Achieved within the development study | Several seed-131017 pairs improve CVaR50 and CVaR5 with clear path-level evidence |
| Establish reliable method superiority across training runs | Not achieved | Three seeds, strong heterogeneity, and averages dominated by one seed |
| Show a new V13 mechanism beats reference movement | Not established | Reference leads mean CVaR50; combination has a secondary-tail signal concentrated in one seed |
| Retain the tested explanation structure | Achieved within the audit's scope | Faithful weighted-reference reconstruction and local proximity |
| Show smaller moving banks match stronger larger static banks | Not achieved | Larger static policies are better on average in absolute utility |
| Learn useful context-dependent deployment behavior | Partially achieved | Separate test-context evidence, but pair-specific models, an unmoved candidate, and conservative rejection |
| Establish certified unsafe-authorization control | Not achieved | True context CVaR is estimated; current calibration is explicitly exploratory |
| Establish Black-Scholes or empirical-market improvement | Not addressed | Neither was run in V13 |

## 7. What to do next, and how this changes the paper

### First: address a specific model weakness, not a larger undirected search

**Keep a compact candidate set:** reference movement, tight behavior control, and tight-plus-trial. Set aside standalone trial selection and the two current penalty settings as leading methods. Retain their negative results as ablations; do not imply the broader ideas have been disproven.

**Stabilize and diagnose the starting policy for both arms.** Separate initialization randomness from training-path randomness, inspect weak-base routing and clipped gradients, and compare movement on stronger as well as weaker bases. Any general optimizer improvement must also be applied to static. This tests whether movement adds genuine flexibility or mainly repairs poor optimization.

**Make trial selection validate the actual update.** The current candidate probe and subsequent optimizer step are different objects. A direct update-acceptance method, combined with a behavior budget, is a concrete new method suggested by the failed standalone trial and the single successful combined example. Keep acceptance probes training-only and account for their computational budget in static controls where relevant.

**Evaluate useful movement across bank sizes without weakening the comparator.** Compare absolute CVaR and incremental movement gains at intermediate sizes, using the strong K=500 static model as an efficiency benchmark. A small moving policy could support a compactness claim only if it actually approaches a stronger large policy at lower cost.

**Make the tail tradeoff explicit.** Continue using CVaR50 as the primary original-style objective, with a declared CVaR5 safeguard or an explicitly secondary hybrid-objective study. Loose behavior limits and penalty 0.1 demonstrate that improvement in CVaR50 need not protect the worst 5%. Any new tail objective needs an equally trained static counterpart.

### Second: turn the selector demonstration into a movement-specific method

**Use genuinely moved candidates and retain failed attempts transparently.** Do not delete seed 131009. Label its candidate correctly, include the unchanged base as an explicit third policy where appropriate, and generate additional independently trained pairs. This distinguishes "when movement helps" from "when fine-tuning any policy helps."

**Test the simplest explanatory hypothesis first.** Compare volatility/cost-only selectors against versions that add prototype routing, action disagreement, and proximity. Use independent contexts and model pairs. The current volatility-only results are competitive, so prototype information has to earn its place in the contribution.

**Improve label precision near the boundary.** Use new independent simulation batches for uncertain contexts, or a prespecified multi-batch design, before treating the sign of a tiny estimated gap as a safety label. A practically justified nonzero tolerance may be appropriate, but must be chosen before final evaluation, not to improve the reported authorization rate.

**Define and justify the risk target mathematically.** Decide whether the paper controls context-level CVaR disadvantage, episode-level excess loss, or something else. They are not interchangeable. Derive calibration for that target with explicit assumptions and account for label-estimation error. Report authorization, joint unsafe probability, harm conditional on authorization, and selected-policy CVaR separately.

**Test a new policy pair, not just new contexts for a familiar pair.** Final evidence should include new training seeds and a clearly defined context distribution. Calibration under one distribution does not automatically protect against arbitrary drift. Black-Scholes transfer can be a later scope test, rather than a prerequisite for every development change.

### Publication outlook

The performance-only path remains viable but is not stronger merely because this run contains some positive path-level confidence intervals. Its main unresolved issue is reproducibility against strong matched baselines, not insufficient simulated test paths. An SV-specific contribution could be valid; a universal two-world improvement claim is unsupported.

The conditional-deployment path advanced further conceptually: it is now implemented and has test-context evidence of a risk/usefulness tradeoff. It is not automatically the easier paper. It still needs a movement-specific mechanism, value beyond simple selector baselines, useful rather than trivial conservatism, and valid statistical treatment of estimated CVaR labels.

A plausible combined thesis is: **controlled prototype movement is beneficial for some learned policies and market conditions; a principled movement-and-deployment method identifies those opportunities while preserving the reference-based explanation structure and limiting explicitly defined harm.** This remains a target claim, not a claim V13 has already established.

Prediction-powered inference was not implemented or validated by V13. The context selector is a prediction-and-calibration experiment; it should not be relabeled PPI without a natural estimand, genuine labels, and a justified larger proxy-only population.

Before submission, the essential missing evidence is a locked candidate and comparator, independent confirmation across trained policies, practically meaningful effect sizes, retained explanation diagnostics, clear ablations, and either a defensible superiority claim or a genuinely useful and justified conditional-deployment method. Simply increasing epochs, taking the best seed, switching the primary metric after inspection, or treating all context rows as independent trained models would not fill those gaps.

## Source artifacts

- `protocol.json`, `summary.csv`, `paired_seed_effects.csv`, `metrics.csv`.
- `behavior_choice.json`, `movement_choice.json`, their validation ranking tables, and `selector_pair.json`.
- `selector_results.csv`, `selector_contexts.csv`, and each seed's selector predictions and diagnostics.
- Per-fit `metadata.json`, `request.json`, `training_trace.csv`, `prototype_trials.csv`, `gym_state.pt`, and `development_evaluation/gains.pt`.
- Implementation cross-checks: `moving_prototypes_v13_utils.py`, `moving_prototypes_v13_training.py`, and `moving_prototypes_v13_selector.py`.

All numerical results in this report come from the completed study or descriptive recomputation of its saved outputs. The volatility breakdown is explicitly post-run exploratory analysis. No model was retrained, retuned, or selected using this review, and no experiment artifact was modified.
