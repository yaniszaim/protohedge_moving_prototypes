# V14 study specification and focused literature review

Status: completed November 7, 2026 across [the main V14 notebook](../notebooks/moving-prototypes-v14-controlled-movement-deployment.ipynb) and [selector recovery notebook](../notebooks/moving-prototypes-v14-resume-selector.ipynb): 140 fits and 2,400 contexts. See [results and limitations](reports/v14-2026-11-07/RESULTS_INTERPRETATION.md) and [run instructions](V14_STUDY.md). The design below is retained as specified before evaluation, not rewritten around the outcomes.

Design updated October 24, 2026, after the completed V13 review. The notebook implements five separately checkpointed parts without changing V13. The superseded short progress PDF was removed during repository cleanup; the scientific V13 interpretation and its evidence remain in `reports/v13-2026-10-24/`.

Implementation details: B evaluates transactions after each block of eight action minibatches and one scheduled prototype update; the accepted-static control uses the same action-block/probe budget. A rejected transaction restores both optimizers; accepted half steps retain the proposal's Adam moments. D generates all five label batches, analyzes the first, and E reuses them for the one-versus-five-batch comparison. The finite risk grid is explicitly an estimated-label sensitivity experiment, not a certified population-CVaR procedure. Prototype gradient scales are nonpersistent buffers in the existing agent; V14 verifies preservation on clone, not a new baseline correction.

## Research objective

Target claim, subject to evidence: controlled prototype movement produces useful alternatives to static ProtoHedge; observable model/market information identifies when to deploy those alternatives; calibrated whole-policy selection captures useful improvements while preserving reference-based explanations and limiting a precisely defined harm.

This is not a claim that prototype learning itself is new, or that conformal calibration automatically improves CVaR. The movement method and selection rule require separate ablations and a final evaluation of their combined strategy.

## Agreed changes

- Use four fresh training seeds in every model comparison, every prototype count, and every deployment-selector experiment. Allocate separate reproducible RNG streams for training paths, initialization, clustering, minibatches, probes, validation, evaluation, and contexts. The four runs are development evidence, not an automatic power calculation for publication.
- Prototype-size experiment: `K = [50, 100, 150, 250, 350, 500]`, giving six measured points rather than three. Use the same training paths within a seed across sizes. Within each K, clone the same static base for matched continuations. Do not infer a smooth or monotonic trend from six noisy points.
- Preserve substantial initial budgets: 20,000 training paths, 8,000 checkpoint-validation paths, 800 base epochs, 400 continuation epochs, and 100,000 paired development-evaluation paths per seed. These are provisional implementation budgets, not a reason to force evaluation of the last checkpoint.
- Test behavioral-control and actual-update acceptance variants at the development size first. Extend a locked development-selected method, reference movement, and matched static to all six sizes. Reuse bases; do not cross every hyperparameter with every K.
- Drop the two tested setback penalties, loose behavior control, and standalone trial-mask selection from the next development grid. Retain their V13 results as negative ablations.
- Keep a separate, untouched final-confirmation stage. Four seeds improve on three, but do not resolve the variability revealed by V13. Estimate the needed later confirmation size from a prespecified practically meaningful effect and development variability, rather than adding seeds until significance appears.

## Exact next study: five parts in one notebook

The starting environment is stochastic volatility (SV). Black-Scholes transfer and real-data confirmation come later; adding them to this development grid would spend compute before resolving the identified problems. Proposed fresh seeds are `141003, 141009, 141017, 141029`. Check for collisions with saved protocols before implementation. Each comparison uses all four seeds, including failures and unchanged-base selections.

The parts below are NEW tests of specified mechanisms, not five claims of wholly new research ideas. V13 already tested behavior caps, trial masks, two bank sizes, and within-pair selectors. Those controls must be repeated. Earlier notebooks also explored other bank sizes; novelty is not the integer K itself.

| Part | What V13 actually did | New question and intervention |
| --- | --- | --- |
| A: Decision-sensitive updates | Capped action changes using a scale set by the first proposed step; no direct routing constraint | Does controlling both routing and actions with a reproducible training-bank budget improve stability and CVaR50? |
| B: Commit the checked update | Tested a gradient proposal, discarded its coordinates, then enabled later Adam updates of selected prototypes | Does accepting the actual evaluated optimizer step outperform retaining only a prototype mask? |
| C: Six-size controlled curve | Compared K=100 and K=500 for the selected tight-cap method | Where does the new movement rule add value across six sizes, and does it compete with a strong larger static bank? |
| D: Transfer the selector | Fit a different selector separately for each trained pair | Can a selector trained on other policy pairs predict benefit for an unseen pair, and do prototype features add information? |
| E: Reliable, useful authorization | Used noisy 10,000-future labels and a conservative bootstrap-inflated bound | Does improved label precision and explicit risk calibration retain useful choices without masking uncertainty or rejecting everything? |

### A. Bound changes in routing AND trades

**Problem.** V13's tight cap often reduced steps but did not remove large gradients, and its threshold depended on one potentially atypical first step. Small input-coordinate changes need not mean small policy changes.

**Action.** Keep the projection frozen, the CVaR50 objective, anchor, and 32-prototype movement budget. On a fixed, training-only state bank B, check a proposed prototype update using

\[
R=|B|^{-1}\sum_{x\in B}\operatorname{JS}(w_{\rm old}(x),w_{\rm new}(x)),\qquad
A=\left[|B|^{-1}\sum_{x\in B}\|a_{\rm new}(x)-a_{\rm old}(x)\|^2\right]^{1/2}.
\]

JS is Jensen-Shannon divergence between prototype weight vectors. For this check, action parameters are held fixed, so it measures the effect of the proposed prototype movement. Retain the training-anchor radius; a behavioral bound alone does not preserve realistic reference cases.

Set baseline scales from the median positive R and A across 32 deterministic, restored, training-only dry-run proposals at the cloned base. Never use validation outcomes to set these scales. Test two joint budgets: 0.25 and 1.0 times those scales, fixed for the entire continuation. If a scale is numerically zero, flag that diagnostic and use a prespecified numerical floor, not a result-dependent cap. Backtrack with factors `1, 1/2, ..., 1/64`; otherwise reject and restore parameters and optimizer state. Compare ordinary static, reference movement, V13 tight action-only control, and the two new joint-budget variants.

**Readout and success.** Paired CVaR50, per-seed outcomes, validation/holdout gap, selected-checkpoint movement, step-size distributions, rejected steps, and gradient/clipping diagnostics. The new rule should improve performance or reduce substantial setbacks without simply refusing all movement. Record whole-trajectory effects too: a state-bank constraint is local, not a global CVaR guarantee. Select one budget using a declared validation-only ranking (median paired CVaR50 improvement, then worst-seed improvement, then runtime); use the same ordering throughout.

### B. Test and keep the actual candidate, with a strong control

**Problem.** Only one selected V13 combined checkpoint had both moved and passed the first trial-selection round. Moreover, a useful trial displacement did not validate later, different optimizer updates.

**Action.** Replace prototype-identity approval with exact-step approval from the beginning of continuation. At each scheduled prototype update, snapshot parameters and Adam moments; create the real candidate; apply A's coordinate/routing/action checks; then recompute full paired hedging trajectories for the candidate and current policy. Use two independently generated training-only probe batches of 2,048 paths each, with RNG streams separate from fitting minibatches and validation. Accept only if both estimated CVaR50 changes are nonnegative and the pooled change is positive. Test at most one proposal and one halved retry on those batches, then reject; do not repeatedly search the same probes. On rejection restore moments as well as parameters. On acceptance keep precisely the evaluated coordinates and a documented optimizer-state transition. This is a heuristic training acceptance rule, not a statistical improvement guarantee.

Run three added branches from the same base: the V13 tight-plus-mask control, a new accepted-update static control, and a new accepted-update moving branch. The last two receive the same probe budget and action-update acceptance machinery; their difference is prototype motion. Check both against ordinary static continuation as well. This prevents attributing the value of extra outcome-based action filtering to movement. Save checksums of proposed, evaluated, accepted, and saved states, and log whether the selected checkpoint actually postdates an accepted movement. No gate may inspect checkpoint-validation or holdout paths.

**Readout and success.** Better paired CVaR50 than its accepted-static comparator and than A's selected rule, with nonzero accepted movement across several seeds. Report probe training cost and compare on both equal epochs and observed wall-clock cost; additional simulations are not free. Early checkpoint fallback is retained and reported, not excluded to manufacture evidence of motion.

### C. Locate the useful prototype-bank size

**Problem.** V13's K=100 movement gains partly repaired a weak smaller model; K=500 static remained better in absolute performance. Two points cannot show where that tradeoff changes.

**Action.** At each `K=[50,100,150,250,350,500]`, train a static base on the same 20,000 paths within a seed. Continue ordinary static, reference movement, and the one new A/B method selected by validation at K=100. If B is selected, also continue its accepted-static comparator at every size. Use the same movement budget of 32 concurrently eligible prototypes, anchor/radius, training schedule, and frozen projection. Calibrate A's scales by the same training-only procedure at each base; do not retune budgets against each K's holdout. Reuse K=100 fits, not altered checkpoints. Keep vanilla Deep Hedging as an absolute reference.

**Readout and success.** Plot absolute CVaR50 and paired movement benefit separately, with all four seed lines, CVaR5, costs, runtime, and effective usage. A useful result is a stable region of K with movement-specific gains, or a smaller moving bank approaching the larger static bank at lower cost. Higher usage entropy by itself is not success. K=100 and K=500 are deliberate repeat controls; 50/150/250/350 complete a new controlled six-point curve for this method, not a claim these sizes were never tried anywhere.

### D. Learn benefit across fitted model pairs

**Problem.** V13 showed within-pair patterns, not transfer across model training runs. Market-only rules were already competitive, and one 'moving' candidate had never moved.

**Action.** Lock one method and K using model-validation data before generating selector outcomes. Use four leave-one-policy-pair-out folds: fit on three pairs and evaluate on the fourth. Give each pair 200 predictor-training, 200 calibration, and 200 evaluation contexts, with independent context IDs and simulation streams. In a fold, only the three other pairs' training contexts fit the predictor; held-out-pair calibration contexts set its threshold; its evaluation contexts stay unopened. This is transfer of the predictor with pair-specific calibration, NOT zero-label transfer. Use inception implied-volatility/price/cost information and routing/action summaries available before deployment, excluding latent simulator parameters and future realized outcomes.

Compare always-static, always-moving, a validation-chosen fixed policy, volatility-only regression, market-only ridge, market-plus-prototype ridge, and a shallow tree. Include a development-fitted action-disagreement threshold as a simple uncertainty baseline. Restrict feature preprocessing and hyperparameter choices to selector-fitting data; account for multiple selector choices before any confirmatory safety claim. Report unchanged-base selections as policy-selection controls, never as evidence that movement helps. Do not silently drop such seeds.

**Readout and success.** Out-of-pair predictive ranking, authorization, harmful decisions, and the selected strategy's pooled CVaR50. Prototype information should add value beyond market variables if we claim a prototype-specific deployment contribution. Retain per-fold results: 2,400 contexts from four fitted pairs are not 2,400 independent trained policies.

### E. Separate simulation noise from useful risk control

**Problem.** V13's zero harmful point estimates did not establish zero true harm, while its calibrated rule rejected many useful choices. The quantity being predicted is itself estimated.

**Action.** Give each context five independent 10,000-future batches (50,000 total), with paired static/moving market paths. Use one prespecified batch as the 10,000-path precision ablation, and all five for the main label. Recompute CVaR on pooled gains; averaging five batch CVaRs is not the same quantity. Fix this budget before looking at outcomes, rather than selectively increasing simulation for favorable contexts. A 2,400-context design uses 120 million paired market futures; stream/chunk them and cache outcomes separately from neural checkpoints. It is the main extra evaluation cost and must be explicitly timed before launch.

Define disadvantage `D(c)=CVaR50_static(c)-CVaR50_moving(c)` and authorize only if an upper bound `U(c)<=epsilon`, initially `epsilon=0`. The proposed target is joint risk `P(authorize AND D>epsilon)<=0.10` over the declared context distribution, plus useful nonzero authorization. This is not conditional harm among authorizations. Compare the uncalibrated predictor, the V13 residual-bound procedure as an exploratory control, and a finite-grid risk-testing rule only if its label-uncertainty treatment is justified. Fit scores on training contexts, choose thresholds on calibration contexts, and score once on held-out contexts. Estimated-label risk and population-CVaR risk must remain separate columns.

A formal guarantee for true D needs defensible Monte Carlo bounds and context sampling assumptions; unbounded financial gains and adaptive threshold selection cannot be ignored. If finite-sample bounds require clipping, report the clipped estimand separately and retain unmodified CVaR as the financial outcome. Until the argument is proved, mark outputs `certified=false` and report empirical uncertainty rather than asserting safety. Handle ambiguous labels conservatively in sensitivity tables, with risk intervals appropriate to the independent sampling unit.

**Readout and success.** Greater useful authorization at comparable measured harm, no reliance on uncertain point-label signs, and independently recomputed pooled CVaR50 for the deployed strategy. It need not beat always-moving on utility while being safer, but the risk/utility tradeoff must be useful. For the combined paper thesis, aim for positive utility relative to always-static with a stated, validated risk bound and a nontrivial authorization rate. Four model pairs support development, not universal transfer or safety under arbitrary market shifts.

### Execution order and compute discipline

Run A, then B, then C, then D/E in one resumable notebook. Use all four seeds at each stage; no branch is promoted from one lucky seed. Bases are shared, while all continuation branches start from the prescribed base rather than from a favorable sibling checkpoint. Keep separate output namespaces and hash data/configuration/code. Do not read existing V13 evaluation outcomes to tune a V14 checkpoint.

The proposed full workload is 24 static bases plus four vanilla fits; 20 A continuations; 12 added B continuations; and 60 C continuations at the other five K values. That is **120 hedging fits**, increasing to **140** if the accepted-static control is needed at those five additional sizes. These counts assume one new method is retained, reuse the K=100 results, and exclude smoke checks, optional BS transfer, and final confirmation. D/E reuse trained policies but require substantial simulation/evaluation, so fit counts alone underestimate runtime. Benchmark one rollout batch and one continuation before committing to the full run; do not infer a reliable runtime from the 45-fit V13 run alone.

Before implementation, test exact rollback (including moments), accepted-state identity, no validation/test access in gates, constant projection, unchanged financial accounting, correct pooled CVaR, four-fold pair isolation, and inclusion of fallback checkpoints. Nothing in this plan authorizes modifying completed V13 outputs or retrospectively relabeling them as confirmation.

## Loss: exact convention and reporting

For a simulated trajectory, let G(theta) be terminal hedged gain including the signed claim payoff and trading costs. For lower-tail fraction alpha=0.5, use the hedged-policy objective

\[
L_{\rm hedge}(\theta,y)=y+\frac{1}{\alpha N}\sum_{i=1}^N[-G_i(\theta)-y]_+.
\]

The learned scalar y is a loss threshold. Minimizing over y gives negative lower-tail CVaR of gains. With alpha=0.5, the hinge coefficient is 2. The current code writes the same utility as `u(G;y) = (1+lambda) min(G+y, 0) - y`, where `lambda=1`, hence alpha=1/(1+lambda)=0.5. The `tail_alpha=0.05` field is inactive when `tail_mixture_weight=0`; it does not make V13 a CVaR5-trained model.

Current V13 total training loss is

\[
L_{\rm total}=L_{\rm hedge}(\theta,y)+L_{\rm unhedged}(y_0)
+\beta\frac{1}{K}\sum_k\|p_k-p_k^{(0)}\|_2^2,
\qquad \beta=0.01\text{ for moving branches}.
\]

The unhedged term has its own trainable threshold but no gradient with respect to policy parameters. It is therefore policy-independent, not constant with respect to every optimized variable. It changes the plotted total-loss scale. Static branches do not move their anchors. Other V13 penalty weights are zero except in the explicitly marked setback ablations, which are not carried forward.

Keep this underlying financial objective matched across V14 arms. Behavioral limits and trial acceptance are update rules, not a new hidden financial objective. Report regularization separately and use raw empirical CVaR50 for checkpoint selection and financial comparisons. CVaR5 remains a secondary safeguard; do not switch the primary metric after seeing the outcome.

Implementation references: `objectives_torch.py` (`MonetaryUtilityTorch`, `HedgingObjective`), `gym_torch.py` (regularization), `prototype_loss_torch.py` (`prototype_anchor_loss`), and `moving_prototypes_v13_utils.py` (`_config`).

The original ProtoHedge experiment table explicitly uses CVaR at 50% in both worlds: [ProtoHedge, Faloughi et al.](https://www.doc.ic.ac.uk/~cg1710/pub/2025/icaif25lf.pdf). The threshold-based CVaR formulation follows [Rockafellar and Uryasev, Optimization of Conditional Value-at-Risk](https://sites.math.washington.edu/~rtr/papers/rtr179-CVaR1.pdf).

## What V13 says about overfitting

The review exports `docs/reports/v13-2026-10-24/validation_holdout_by_seed.csv`, its aggregate summary, and two PNG/PDF figures using `plot_validation_review.py`. It reads saved artifacts only and makes no new model selections.

For comparable evaluation loss, use negative empirical CVaR50 on both splits. Lower is better. Across three seeds at K=100:

| Model | Selected validation loss | Development holdout loss | Holdout minus validation |
| --- | ---: | ---: | ---: |
| Static continuation | 0.093934 | 0.094384 | +0.000450 |
| Reference movement | 0.093289 | 0.093812 | +0.000523 |
| Tight behavior limit | 0.093504 | 0.094072 | +0.000568 |
| Tight + trial | 0.093397 | 0.093941 | +0.000543 |

These are scores at the validation-selected checkpoint, not last-epoch scores. All four policies in seed 131003 have holdout losses roughly 0.0014-0.0015 worse than their selected validation losses; the shared gap could include simulation-sample variation and validation selection effects. It does not by itself identify a moving-model-specific overfitting mechanism.

Training often deteriorates after a good checkpoint. For seed 131017 static continuation, selected validation loss is approximately 0.098851, but final-epoch validation loss is 0.110638. Its logged total minibatch objective also deteriorates. This is compatible with optimization instability, not solely the classic pattern of training loss improving while validation worsens. V13 did not save same-checkpoint empirical training CVaR50 at every validation epoch, so a clean train-versus-validation generalization curve cannot be reconstructed from its scalar traces alone.

Do not claim that these tables prove absence of overfitting. Distinguish:

- Fitting finite training trajectories too closely.
- Selecting checkpoints and hyperparameters using a finite validation sample.
- Adapting future methods to repeatedly inspected development holdouts across studies.
- Optimization instability and sensitivity to training seeds.

The V13 evaluation paths were separate from fitting, but V13's results are now development information. They cannot serve as an untouched final confirmation of the next method. Sampling more paths for the same three trained policies does not resolve variability across new policies.

## V14 logging and separation requirements

At each scheduled validation checkpoint, log fixed-checkpoint empirical training CVaR50, validation CVaR50, hedged-only threshold loss, unhedged term, anchor term, raw total objective, gradient/clipping summaries, and actual retained prototype movement. Compute training and validation summaries under the same evaluation settings; do not compare an epoch average over changing minibatch policies with a fixed final checkpoint as if they were identical.

Display train and validation curves during development. Evaluate the locked checkpoint on a development holdout only after selection, showing a point with uncertainty, not a test curve used to choose epochs. Do not invent historical test curves from unsaved checkpoints.

Use training-only probes for movement acceptance. Reserve validation for checkpoint/limited development choices, disjoint contexts for selector fitting and calibration, and independent contexts and trained policy pairs for evaluation. Label leave-one-policy-pair-out selector analysis as development validation. If calibrating on contexts from the held-out policy pair, explicitly state that this is pair-specific calibration, not zero-label transfer to an entirely unseen pair.

For final confirmation, lock the architecture, K, budgets, selection rule, risk tolerance, and analysis before opening fresh policy-seed/context results. Preserve failures and unmoved fallback checkpoints. Neither anonymous context rows nor the four seeds at each of six K values should be counted as 24 independent training seeds.

## Required size and selector figures

- Absolute validation and held-out CVaR50 versus K, with all four seed points and a mean summary. Plot static, reference movement, and the retained new method.
- Paired moving-minus-static CVaR50 versus K, with per-seed lines. Show path-level uncertainty separately from across-seed spread.
- CVaR5 and mean gain versus K, so improving one risk objective does not conceal damage elsewhere.
- Effective prototype usage, maximum usage concentration, retained movement, and proximity versus K. Avoid equating effective usage with a literal count of active prototypes.
- Runtime or evaluation cost versus CVaR50, to test compactness/efficiency claims against strong larger-bank static models.
- Selector authorization versus estimated harm, and selected-strategy pooled CVaR50 versus authorization, with market-only and prototype-augmented baselines. Risk curves on development data are not an invitation to select the final threshold using test outcomes.

## Focused related-work review

This is a targeted research review, not a systematic proof of novelty. The October 24 focused search did not identify a direct trainable-location extension of ProtoHedge. Prototype learning more generally is established prior work. The intended contribution is specifically controlled movement and conditional deployment in interpretable hedging, not a new general-RL policy framework. See [the focused novelty review](NOVELTY_REVIEW_2026-10-24.md) for search scope and boundaries.

### Prototype learning and interpretability

**Li et al., AAAI 2018, Deep Learning for Case-Based Reasoning Through Prototypes.** Learns prototypes during training and uses proximity-to-data and coverage terms to support case-based explanations. This is clear prior art against claiming that trainable prototype positions are new. Useful design lesson: prototype usefulness and correspondence to data need explicit objectives or constraints. [Paper](https://ojs.aaai.org/index.php/AAAI/article/view/11771).

**Chen et al., NeurIPS 2019, This Looks Like That (ProtoPNet).** Jointly optimizes prototypes and a representation, projects prototypes to training-image patches, and separately optimizes the last layer. This motivates preserving identifiable reference cases and separating representation, prototype, and action updates. Its image-classification objectives and projection arguments do not establish hedging-policy improvement or economic realism. [Paper](https://proceedings.neurips.cc/paper/2019/file/adf7ee2dcf142b0e11888e72b43fcb75-Paper.pdf).

**Borzillo et al., 2023, Understanding Deep RL Agent Decisions: A Novel Interpretable Approach with Trainable Prototypes (Shared-PW-Net).** Uses a trainable prototype layer to distill a pretrained RL agent and studies prototype initialization/count. Relevant to both our architecture and size sweep. Our proposed distinction is direct hedging-risk optimization and conditional deployment, rather than merely learning prototypes or explaining a black-box teacher. [Workshop paper](https://ceur-ws.org/Vol-3518/paper1.pdf).

**Additional close lead: This State Looks Like That: Self-Interpretable Reinforcement Learning Agents using Prototype Soft Actor-Critic (ProtoSAC).** The primary indexed manuscript describes a prototype actor with similarity-weighted Gaussian action distributions for continuous control. This is particularly relevant to the broader RL extension. Direct access to the OpenReview document was blocked during this review; its current publication status and detailed algorithm were not verified, so do not make claims about them. Inspect the full manuscript before any broad claim about first learning prototypes directly in RL. [Indexed manuscript](https://openreview.net/pdf/a71c7b974bb2ff832cdd27ef59db33bf227c4459.pdf).

### Optimization and comparison design

**Schulman et al., ICML 2015, Trust Region Policy Optimization.** Provides the conceptual precedent for limiting changes in behavior rather than raw parameter displacement. Our proposal uses changes in prototype routing and deterministic actions, not SAC/PPO/TRPO likelihood-ratio optimization. A routing-distance constraint is not automatically a bound on trajectory CVaR or a transfer of TRPO's theory. [Paper](https://proceedings.mlr.press/v37/schulman15.html).

**Buehler et al., Deep Hedging.** Supplies the original framework of differentiating risk-adjusted hedging outcomes under transaction costs and constraints. The moving policy should preserve that financial problem rather than gain an apparent advantage through changed accounting or objectives. [Paper](https://arxiv.org/abs/1802.03042).

**Agarwal et al., NeurIPS 2021, Deep Reinforcement Learning at the Edge of the Statistical Precipice.** Explains why a few training runs and aggregate point estimates can support unreliable conclusions. Useful here for seed-aware reporting and sensitivity analyses; its aggregate benchmark statistics do not by themselves supply a power guarantee for four hedging seeds. [Paper](https://arxiv.org/abs/2108.13264).

### Conditional deployment and risk control

**Poddar, 2026 preprint, Uncertainty-Aware Deep Hedging.** Uses ensemble disagreement and CVaR-based blending with a classical hedge. It is not a moving-ProtoHedge extension, but precludes claiming that uncertainty-guided hedging is new by itself. [Paper](https://arxiv.org/abs/2603.10137).

**Angelopoulos et al., Learn then Test.** Calibrates predictive procedures by multiple hypothesis testing, targeting explicit risks. Relevant to testing a finite family of authorization thresholds while accounting for selection. Our context disadvantage is itself estimated by Monte Carlo, so its uncertainty must be incorporated rather than treated as an observed exact label. [Paper](https://arxiv.org/abs/2110.01052).

**Angelopoulos et al., Conformal Risk Control, ICLR 2024.** Extends conformal methods to expected bounded monotone losses. For a fixed benefit score and nested authorization thresholds, an unsafe-authorization indicator suggests a possible bounded risk formulation. Exchangeability, monotonicity, and true-label availability still need checking; conditional harm among authorizations and pooled financial CVaR are different targets. [Paper](https://arxiv.org/abs/2208.02814).

**Yeh et al., 2025 preprint, Conformal Risk Training.** Extends calibration to optimized-certainty-equivalent risks including CVaR, and studies training that accounts for the conservatism introduced by post-hoc calibration. Particularly relevant to V13's low authorization rates. It is a candidate mathematical reference, not a drop-in guarantee: its assumptions include exchangeability and appropriate loss bounds, which are nontrivial for unbounded simulated financial gains and noisy context-level CVaR labels. Keep end-to-end selector training as a later ablation, not an extra component in every first V14 variant. [Paper](https://arxiv.org/abs/2510.08748).

## Publication framing

We should not claim to invent prototype movement, prototype-based RL, trust-region updates, or calibrated selection. The potential contribution is their carefully specified combination for interpretable risk-sensitive hedging: a concrete accepted-update rule, evidence about the conditions where it is useful, and an independently evaluated deployment procedure.

The next run must separately establish: (1) whether the movement rule improves matched-policy performance; (2) whether benefit is predictable for new contexts and fitted policies; and (3) whether the actual selected strategy improves CVaR while meeting its separately defined risk/usefulness criteria. Improvement of average context classification accuracy is not proof of any of these three outcomes.
