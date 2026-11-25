# Handoff Prompt: Moving Prototypes for Interpretable Deep Hedging

Prepared November 7, 2026. Give this entire document to the incoming Codex agent.
It is a research and engineering handoff, not authorization to launch another
multi-day experiment immediately. Proposed next experiments below are not yet
implemented. Inspect the actual repository before making decisions.

---

## 1. Your role and immediate task

You are taking over an ongoing research project with Yanis Zaim, supervised by
Professor Imon Banerjee and Sayak Chakrabarty. You have access to this repository,
the original ProtoHedge paper, the user's empirical-validation paper, and the
saved notebooks, code, reports, and local experiment artifacts.

Your job is to understand what was actually implemented and observed, identify
a defensible next research question, and help design and eventually implement
a focused study. Do not assume the original positive-performance hypothesis is
true. The user wants a useful, novel conference paper, not a favorable number
obtained by searching enough settings, seeds, or metrics.

The latest completed study is **V14**, including its separate selector recovery
notebook. The current state is:

- Controlled moving-prototype policies work computationally and retain the
  tested reference-based explanation structure.
- Movement-specific improvements are small, variable, and not established as
  reproducible superiority across training seeds.
- V14's K=500 accepted-update moving method is a development lead, not a confirmed winner.
- V14's deployed-selector experiment used K=250, not K=500. Its primary
  calibrated rule always fell back to static and generated no extra benefit.
- We are considering experiments that distinguish genuine movement benefit,
  optimization/data randomness, redundancy with action training, and
  policy-specific predictability. No V15 notebook has been implemented yet.

Start by reading the files below and checking the numerical summaries. Then
explain what you recommend, why, what evidence would count as success, and
what outcome would make us stop a direction. Do not start by proposing another
large Cartesian hyperparameter grid or simply more epochs.

## 2. Read these first

Paths are relative to the repository root.

1. `README.md`: current status, setup, repository map, and sharing constraints.
2. `docs/reports/v14-2026-11-07/RESULTS_INTERPRETATION.md`: comprehensive V14 review.
3. `docs/reports/v14-2026-11-07/tables/`: compact copies of actual simulation results.
4. `docs/V14_STUDY_PLAN.md` and `docs/V14_STUDY.md`: prespecified design, losses,
   comparisons, implementation details, and recovery behavior.
5. Both V14 notebooks, including saved outputs:
   `notebooks/moving-prototypes-v14-controlled-movement-deployment.ipynb` and
   `notebooks/moving-prototypes-v14-resume-selector.ipynb`.
6. `docs/reports/v13-2026-10-24/RESULTS_INTERPRETATION.md` and
   `docs/reports/v12-2026-10-02/RESULTS_INTERPRETATION.md`: how we reached V14.
7. The original ProtoHedge paper and the user's supplied empirical-validation
   paper. Locate the actual supplied versions; historical drafts under `paper/`
   are not necessarily the user's current manuscript.
8. Relevant implementation files listed in Section 12 before proposing changes.

Use saved protocol JSONs, code, CSVs, and checkpoint metadata as primary evidence
of what ran. Narrative documents can contain historical descriptions and must
not override the executed protocol. In particular, `docs/MATHEMATICAL_METHOD.md`
largely describes an earlier empirical CVaR5 study, not the current simulated
CVaR50 experiment or a certified guarantee for its selector.

## 3. Project background and intended contribution

### Hedging and Deep Hedging

A hedger has a financial liability, such as a short call option, and trades
available instruments over time to offset it while paying transaction costs.
The goal is risk management, not merely predicting whether prices rise.

Conceptually, net gain is initial premium plus self-financing hedge P&L minus
the liability and trading costs. Simulation comparisons in the recent studies
omit the option premium; negative gains therefore do not by themselves mean
a premium-paying hedging business loses money. A common fixed premium shifts
gains without changing paired differences. Premium conventions still matter
for absolute errors, loss probabilities, and comparisons across contracts.

Deep Hedging learns a state-to-trade policy by differentiating a risk-sensitive
objective through complete simulated trading trajectories. This is sequential
decision-making, but the current implementation is not PPO, SAC, Q-learning,
or an off-policy actor-critic system. Do not introduce those algorithms just
because the project has an RL interpretation.

### ProtoHedge and the empirical project

ProtoHedge makes trades through similarities to reference market states and
their learned reference trades, rather than an unrestricted direct-output
policy. Its key value is reference-based interpretability, not guaranteed
superiority over ordinary Deep Hedging.

The user first ported the TensorFlow structure to PyTorch and investigated it
on empirical CRSP/OptionMetrics data. The empirical-validation paper and the
moving-prototype extension are related but distinct projects. Do not attribute
new simulated V14 results to real market data. Do not assume that a PyTorch
implementation establishes exact numerical parity with every published
TensorFlow result. The user does not want to restart the project as another
TensorFlow port unless a specific unresolved discrepancy requires it.

### Why move prototypes?

Original-style prototypes are selected before policy optimization to represent
training states. Being representative of common data is not necessarily the
same as being useful for hedging risk. Task-driven movement might place the
references in more financially consequential locations.

This was a hypothesis, not a demonstrated flaw in ProtoHedge. Static ProtoHedge
already learns the reference trades and a similarity projection. They may
provide most of the flexibility needed. Extra motion can be redundant, move
references away from realistic states, collapse references, or destabilize
the policy. The purpose is better hedging **while preserving interpretability**,
not maximizing movement or claiming improved human interpretability.

### Supervisor's advice and the two possible paper paths

The supervisor initially proposed gradient-bearing prototype positions as an
extension, analogous to interpretable prototype learning in other domains.
He warned of training complexity and tuning. Later he emphasized:

> We don't have to beat previous benchmarks, but have to do solid methodological work.

He suggested conformal prediction, prediction-powered inference (PPI), and
an applied-statistics style of analysis. This does not mean a failed benchmark
experiment automatically constitutes a strong methodological paper.

Two paths remain:

1. **Improve movement:** establish a useful, meaningful advantage over an
   equally trained static control in a clearly specified setting, explain the
   mechanism, and retain reference-based explanations.
2. **Learn when movement helps:** develop a useful selection/adaptation rule
   that exploits conditional opportunities and otherwise uses static, with
   explicitly defined uncertainty and risk statements.

The desired eventual paper may combine them: controlled movement creates useful
alternatives, and a policy-aware selection rule captures benefits without
indiscriminate deployment. Neither part of that combined positive claim is
established yet. Universal gains in every seed/environment are not required,
but post-hoc selection of a favorable setting is not confirmation.

The user considers IJCNN 2027 in Cape Town a plausible target and wants a
realistic conference-level contribution, not inflated top-tier claims.
Verify deadlines and current submission rules on the official site before
planning around them. Conference fit is not a guarantee of acceptance.

The broader third project, regime-conditioned prototype policies as a general
RL framework, is **out of scope here**. Its separate handoff is preserved under
`.local_archive/CODEX_HANDOFF_REGIME_PROTOTYPE_RL.md`; do not substitute its
objectives for this moving-prototype hedging project.

## 4. Model, actions, and objective: details that must stay correct

For raw features x, let z=(x-mu)/sigma use training-only normalization. In the
standard prototype agent, prototypes p_k already live in standardized feature
coordinates. A shared projection f, optional feature scaling D, and temperature
tau define

\[
d_k(x)=\|f(Dz)-f(Dp_k)\|^2,\qquad
w_k(x)=\frac{e^{-d_k(x)/\tau}}{\sum_j e^{-d_j(x)/\tau}},
\qquad a(x)=\sum_k w_k(x)u_k.
\]

The reference trades u_k are learned through bounded parameterizations.
Weights are nonnegative and sum to one. Inspect actual configuration for
temperature, feature weighting, projection mode, and any holding constraints;
do not assume every historical variant uses identical settings.

- `agents_torch.py` stores static locations with `register_buffer` and standard
  moving locations as `nn.Parameter`, with initial locations retained separately.
- Movement changes routing between reference trades. It occurs during training;
  ordinary evaluation freezes the trained policy.
- The recent continuations freeze the learned projection in both branches,
  continue action training in both, and additionally move locations in one.
- A schematic update is p <- project(p - eta_p * grad_p L). Actual V14 uses
  Adam, gradient scaling/clipping, accumulation, behavioral checks, and optional
  full transaction acceptance. Do not describe it as plain SGD.
- At fixed input and fixed reference actions, the local derivative has the
  structure d a/d p_k = w_k (u_k-a) (grad_{p_k} logit_k)^T. It helps explain
  why an unused prototype or one with a redundant trade may have little
  useful influence. Full training differentiates through the sequential policy;
  this fixed-input expression is not the entire trajectory gradient.
- The policy outputs a **trade/change in holdings**, not final holdings.
  The `delta` feature in this code means existing hedge holdings, not necessarily
  analytical Black-Scholes delta. Feature names such as price/delta can have
  multiple instrument components; do not assume three names mean three scalars.
- Prototypes are extracted from training-only policy state trajectories,
  standardized, clustered, and represented by nearby actual training states.
  Validation/test states must not enter extraction or normalization.

For tail fraction alpha, report lower-tail CVaR of gains: the average of the
worst alpha fraction, higher being better. The empirical implementation takes
the worst ceil(alpha*N) observations. CVaR50 means alpha=0.5; CVaR5 means 0.05;
CVaR1 means 0.01. Some literature labels by loss confidence instead: 99%-loss
CVaR corresponds to the worst 1%, not our CVaR50.

V14 optimizes the original-style CVaR50 financial objective. Its threshold form is

\[
L_{\rm hedge}(\theta,y)
=y+\frac{2}{N}\sum_i[-G_i(\theta)-y]_+.
\]

Minimizing over y yields negative empirical lower-tail CVaR50. The implementation
also learns an unhedged utility threshold, whose term does not differentiate
through the policy, plus regularization. Therefore total logged loss is not
the same as negative empirical policy CVaR50. Checkpoint selection uses the
empirical CVaR50 metric. The unhedged term is not constant with respect to its
own threshold parameter.

Current moving continuations use anchor weight 0.01 and a radius of 0.0025 in
standardized feature coordinates, with at most 32 active moving prototypes.
Prototype learning rates are much smaller than action learning rates. V14's
financial loss is **not** V12's selected 90% CVaR50 / 10% CVaR5 hybrid.

Historical alternatives include unrestricted/anchored movement, delayed
unfreezing, affine local actions, learned metrics/temperatures, local convex-hull
locations, nearest-state projection, alternating updates, sparse masks, and
gradient controls. They remain implemented; their existence does not mean they
are all active in V14. A convex combination of local training anchors remains
in their hull, but that alone is not a guarantee of economic realism or human
understanding. Faithful weighted reconstruction is also not a causal explanation.

## 5. Data and methodological corrections

There are two distinct data/evaluation programs:

**Empirical:** CRSP underlying prices/total returns and OptionMetrics option
records. The intended panel includes SPY, QQQ, IWM, XLF, XLK, XLE, XLV, TLT,
AAPL, and NVDA. The corrected local v3 pipeline has eligible fixed-contract
episodes for SPY, QQQ, IWM, and XLF; do not infer ten eligible datasets merely
because ten raw exports exist. The historical OptionMetrics endpoint was
August 29, 2025. Recheck local manifests before making updated availability claims.

Corrected episodes follow one selected option contract, use information
available at selection, have T decisions and T+1 spot observations, and use
consistent premium, terminal liability, transaction cost, and self-financing
total-return accounting. Overlapping market windows require chronological
splits, purging, and dependence-aware paired inference. Seeds do not create
independent historical markets. Earlier rolling-option tensors are not valid
current empirical confirmation inputs.

**Simulation:** controlled Black-Scholes and stochastic-volatility worlds.
Recent V13/V14 development is SV only. The simulation timestep dt=0.02 and
20 steps are not the same as 20 empirical trading days. The repository's SV
world must be read from its configuration; do not casually call it the exact
Heston environment of every Deep Hedging paper.

Earlier audits corrected substantive issues involving contract continuity,
episode timing, returns/cost accounting, normalization, splitting, objective
conventions, action/holding semantics, matched comparisons, and prototype
construction. See current code and tests. Do not resurrect an old result as
independent valid evidence without checking whether it predates the corrections.
Past audits are not proof that no bugs remain.

## 6. Development history: what changed and what we learned

| Version(s) | Role and lessons |
| --- | --- |
| V1 | Initial trainable-location experiment; anchors, learning-rate/unfreeze exploration, empirical development |
| V2 | Broader prototype-variant comparisons and tuning; variant machinery retained |
| V3-V6 | Method/empirical study organization, uncertainty, corrected data and accounting, paired confirmation/follow-up designs |
| V7-V8 | Convergence, projection, bank-size, bounds, manifold, and larger mechanism/robustness studies |
| V9 | Return to paper-inspired controlled simulations, interpretation audits, and baseline/method comparisons |
| V10 | Exact-base cloned continuations with projection frozen; isolates movement from extra action training |
| V11 | Controlled movement: trust regions, alternating updates, routing balance, manifold variants, staged selection |
| V12 | Large sparse/gradient/tail-objective study; positive comparisons with original static did not survive matched continuation controls |
| V13 | Five targeted ideas, substantial SV training, first context selectors; averages and selector evidence had important seed/fallback limitations |
| V14 | Exact checked updates, routing/action constraints, six sizes, cross-pair prediction, higher-precision calibration; complete, mixed/negative findings |

These are roles, not assertions that every historical experiment succeeded.
Use `docs/HISTORICAL_WORKFLOWS.md`, notebooks, and saved protocols for detail.

### V12: why the large-looking early improvement was not a movement claim

V12 completed 356 fits across screening, promotion, and confirmation, selecting
`hybrid10_sparse32`. It used 16 fresh confirmation seeds per world, 100/500
prototypes in BS/SV, 800 base plus 350 continuation epochs, and 100,000 matched
test paths per world/seed. The selected model moved at most 32 prototypes with
a frozen projection and hybrid tail objective.

| Environment | Comparator | CVaR5 change | Reported 95% interval |
| --- | --- | ---: | --- |
| BS | Original static | +0.001266 | [+0.000620, +0.002038] |
| SV | Original static | +0.002832 | [+0.001653, +0.004203] |
| BS | Matched static continuation | -0.000102 | [-0.000295, +0.000042] |
| SV | Matched static continuation | +0.000240 | [-0.000103, +0.000679] |

The full additional training procedure helped relative to the starting model,
but movement itself did not establish the prespecified superiority claim.
Thirty of 32 selected moving checkpoints actually moved; explanation audits
passed. The authorization selector was not validated by this study.

Source: `docs/reports/v12-2026-10-02/`; full local run ends in `c8ce14a90e32`.

### V13: targeted ideas and an initially encouraging selector

V13 completed 45 fits on seeds 131003, 131009, 131017, K=100/500,
20,000/8,000 train/validation paths, 800+400 epochs, and 100,000 evaluation
paths. It tested action-change caps, trial-based prototype masks, setback
penalties, bank size, and within-pair selectors across 900 contexts.

K=100 reference movement averaged CVaR50 +0.000572; tight action control
+0.000312; tight control plus trial mask +0.000444. Most improvement came
from one seed. Some selected checkpoints predated the new mechanism or were
unchanged bases. Only one selected combined checkpoint both moved and had
experienced trial selection. The trial rule tested a displacement, restored
it, then allowed later Adam steps on the approved prototype identities; it did
not retain the tested displacement itself.

The tested setback penalties were not convincing. K=500 static remained
stronger in absolute performance than promising K=100 moving models.
Within-pair calibration sometimes authorized useful-looking subsets, but one
candidate never moved and there was no cross-pair transfer result or certified
population-CVaR guarantee. All 42 prototype checkpoints passed the current
audit; only 18/24 moving-design checkpoints retained motion.

Source: `docs/reports/v13-2026-10-24/`; full local run ends in `0f5d1d705ae1`.

## 7. V14: exact study and results

### Completion and location

Main notebook: `notebooks/moving-prototypes-v14-controlled-movement-deployment.ipynb`.
Recovery: `notebooks/moving-prototypes-v14-resume-selector.ipynb`.

Full local root:
`.deephedging_real_runs/moving_prototypes_v14/large/4544f72040e0/`.

The main notebook finished A-C and held-out model evaluation, then stopped in
D with `No space left on device`. The recovery notebook finished D/E against
the **same** run, not a new independent experiment. Final audit verified 140
model checkpoints, 2,400 contexts, and 12,000 committed batches. The historical
error remains in the main notebook; do not clear outputs or restart the whole
study because of that old error.

Scientific code hash recorded in protocol:
`7901ab231c45716dee6c97f18097b2418a3049ca43dc88d7543cc39a9732d24f`.

### Workload and design

- SV only; seeds 141003, 141009, 141017, 141029.
- K = 50, 100, 150, 250, 350, 500; initial method development at K=100.
- 20,000 training and 8,000 checkpoint-validation paths per seed.
- 800 base plus 400 continuation epochs; checkpoint validation every five epochs.
- 100,000 paired evaluation paths per seed; 5,000 separate audit paths.
- Initial base eligible as continuation checkpoint (`selected_epoch=-1`).
- 200 selector fitting, 200 calibration, 200 test contexts for each of four pairs.
- Five independent 10,000-future batches per context: 120 million market futures
  across all contexts, evaluated by both policies. These are not independent fitted policies.
- About 237.8 aggregate logged fit-hours, excluding selector work and interruptions.

### A: routing and action-change control

In addition to the coordinate radius, limit Jensen-Shannon changes in prototype
weights and RMS changes in actions on a training-only state bank. Calibrate
budgets using 32 restored training-only dry-run proposals, not the first step.
Test joint budget fractions 0.25 and 1.0. Validation chose `joint_tight`.

K=100 held-out mean CVaR50 changes against ordinary static:
reference +0.00004191; historical tight action-only +0.00004404;
joint tight -0.00003013; joint looser +0.00006661. The latter depends heavily
on one seed. This did not establish better performance or universal stability.

### B: accept the actual tested update

Transactions include eight action minibatches plus the scheduled prototype
update. Test the actual candidate policy on two independent 2,048-path
training-only probes. Both estimated CVaR50 changes must be nonnegative and
the pooled change positive. Allow at most one half-step retry; otherwise
restore parameters and both Adam states. Accepted half steps retain proposal
optimizer moments; this is a documented heuristic, not an improvement theorem.

The `accepted_static` control gets the same action-block acceptance and probe
budget. At K=100, accepted moving improves ordinary static by +0.00021683,
but accepted static improves it by +0.00021825. The matched movement effect
is -0.00000142. Most apparent improvement belongs to the update procedure,
not movement. Validation selected accepted moving with its accepted-static control.

### C: six sizes, matched moving/static pairs

| K | Mean CVaR50 difference | Median difference | Wins/4 | Mean CVaR5 difference |
| ---: | ---: | ---: | ---: | ---: |
| 50 | -0.00000300 | +0.00000635 | 2 | +0.00017960 |
| 100 | -0.00000142 | -0.00000613 | 1 | +0.00010921 |
| 150 | +0.00014430 | -0.00000898 | 1 | +0.00165466 |
| 250 | -0.00007391 | -0.00007076 | 0 | -0.00019006 |
| 350 | -0.00012345 | -0.00003581 | 0 | +0.00022118 |
| 500 | +0.00003027 | +0.00003441 | 4 | +0.00005338 |

These compare accepted moving with accepted static, not the original base.

K=500 is the clearest consistency lead: effects approximately +0.00003827,
+0.00000194, +0.00005033, +0.00003054. Every leave-one-seed-out mean remains
positive. However, an exploratory Student-t interval across four seeds is
[-0.00000246, +0.00006300]. It is not a preregistered multiplicity-adjusted
confirmation interval. Only one individual path-bootstrap interval is wholly
positive. The effect is small, and the configuration is now development-selected.

At K=150, one +0.00061257 effect drives the positive mean; the other three
are slightly negative. Omit that seed descriptively and the mean is negative.
Do not drop either favorable or unfavorable seeds in the actual inference.

Do not say that all K=350 movement failed: **reference movement** at K=350
averages +0.00011119 over ordinary static, with three positive seeds and one
almost tie, although seed uncertainty includes zero and absolute performance
is worse than K=500. The accepted-update K=350 method failed on CVaR50.

K=500 accepted moving has mean CVaR50 about -0.090122, versus matched static
-0.090152 and vanilla Deep Hedging -0.089618. Beating vanilla is not necessary
for a useful interpretable method, but do not hide this gap.

Exploratory secondary-metric review, not new confirmed claims:

- K=350 accepted moving: mean CVaR1 change about +0.000395; costs decrease
  slightly in all four seeds, but CVaR50 and mean gain deteriorate.
- K=500 accepted moving: mean CVaR1 change about -0.000107; mean gain about
  -0.000013, despite positive mean CVaR50 and CVaR5 changes.

These motivate trade-off questions; they do not authorize changing the primary
outcome after seeing results.

### The validation reversal

Validation ranked K=250 first by median matched movement benefit. Its validation
differences were positive in all four seeds. Its standard held-out differences
were negative in all four. This could reflect finite validation noise,
checkpoint/configuration selection, and unstable optimization; it is not by
itself proof of leakage or proof that every effect is random.

The selector was therefore locked to **K=250**. It did not test the K=500 lead.
Do not retrospectively substitute K=500 and call it the existing selector result.

More epochs alone are not a solution: selected K=500 moving continuation epochs
were approximately 340, 15, 50, and 5 out of 400. Longer training was available.

### D: transfer benefit prediction between fitted pairs

For each held-out pair, fit the predictor on 600 fitting contexts from the
other three pairs; calibrate on 200 separate contexts from the held-out pair;
evaluate on its 200 test contexts. This is cross-pair prediction with
pair-specific calibration, **not zero-label transfer**.

Features use observable initial volatility/quotes/costs, routing concentration,
distance to prototypes, initial action disagreement, and movement summaries.
Hidden simulator parameters and future outcomes must not become model inputs.
Ridge regressions and shallow trees are compared with simpler rules.

At 50,000 futures per context, the uncalibrated prototype ridge authorized
556/800 contexts. Point-estimated disadvantage was positive in 485 of those,
about 87.2% of authorizations. Its mean pair-level pooled CVaR50 difference was
-0.00017529, versus -0.00015837 for always moving. Market-only prediction had
lower error in all four held-out pairs. Prototype ridge rank correlations with
estimated disadvantage were about -0.88, -0.64, +0.39, and -0.83.

An important **exploratory, training-context-only** clue: correlation between
initial implied volatility and movement disadvantage was +0.94, -0.64, +0.52,
and -0.86 across the four pairs. Higher volatility associated with worse moving
performance for two pairs and better moving performance for two. Routing
concentration also reversed signs. This supports investigating policy-specific
relationships, not a validated causal rule about volatility.

### E: label precision and cautious authorization

Increasing context labels from 10,000 to 50,000 futures reduced the fraction
whose bootstrap interval includes zero from 75.75% to 43.875%; 16.875% of
point-label signs changed. At 50,000, 11.75% of context intervals favored
moving and 44.375% favored static. These are pointwise bootstrap indications,
not simultaneous certification of all true context advantages.

The primary `prototype_ridge_risk_grid` authorized **zero contexts** at both
precision levels. Prototype residual calibration also authorized none.
Zero observed unsafe authorization therefore coincided with zero financial
benefit over always static. No evaluated rule had positive mean pair-level
pooled CVaR50 improvement over always static.

The desired risk is joint P(authorize AND true context CVaR50 disadvantage >
tolerance), with tolerance zero and target 0.10. It is distinct from conditional
harm among authorizations and from pooled financial CVaR. The finite-grid
procedure uses conservative estimated labels and multiplicity handling, but
the artifacts explicitly set `certified_risk_guarantee=false`. Monte Carlo
bootstrap bounds do not establish a theorem for true CVaR of unbounded gains.

More precise labels helped measurement, not predictor transfer. In some folds,
transferred score distributions also made the finite threshold grid poorly
suited to selecting a small subset. Do not relax thresholds using test results
merely to obtain nonzero authorization.

### Interpretability, usage, and stability

All 136 prototype checkpoints passed the implemented reconstruction/simplex/
proximity audit; four vanilla models are not applicable. All 24 accepted-moving
selected checkpoints actually moved. Roughly 69-74% of transaction proposals
were rejected, depending on size. Reference movements sometimes selected an
unmoved starting checkpoint, and those cases must remain reported.

K=500 effective usage averaged about 63.3 (tail usage 38.4), similar to its
static control. Do not repeat V12's effective-usage-of-nine observation as if
it describes current V14 K=500. Effective usage is a concentration measure,
not the literal count of references ever used.

Gradient spikes remain in some settings. Finite completed training does not
prove optimization stability. At K=500, mean continuation costs were roughly
4.76 hours accepted moving, 4.00 accepted static, 1.64 reference moving, and
1.32 ordinary static. Account for this cost when judging a tiny gain.

## 8. Statistical and scientific interpretation rules

1. Compare motion against an equally trained control with the same objective,
   projection treatment, base checkpoint, path draws, probe budget, and action
   update opportunities. Also show an ordinary static comparator when the
   proposed optimizer itself changes training.
2. Paired evaluation reduces simulation noise. It does not remove training-data,
   initialization, clustering, minibatch, checkpoint-selection, or method-selection
   variability. Four seeds are not 140 replications or millions of fitted models.
3. A path-bootstrap interval conditions on a fitted pair. It is not an interval
   for learning a new policy. Count repeated evaluations separately from repeated fits.
4. An interval including zero neither proves no benefit nor establishes equivalence.
   Noninferiority needs a meaningful prespecified margin. A positive point estimate
   is not enough; a tiny significant effect is not automatically useful either.
5. Once we inspect a holdout to choose the next method, it is development evidence
   for that method. Preserve a new final confirmation stage.
6. Do not add seeds until significance appears, switch primary metrics after
   seeing results, drop failed seeds, or pool correlated rows as independent evidence.
7. Context-CVaR advantages do not add up to the CVaR of a mixture. Evaluate the
   actual selected gain distribution. Whole-episode/model-context selection is
   different from switching policy midway through an episode.
8. Honest hindsight opportunity diagnostics are allowed in development, but are
   not deployable policies. Choosing the better context CVaR is not necessarily
   an upper bound on pooled-strategy CVaR.
9. Do not claim every observed difference is random. V13 had a clearly positive
   fixed-pair effect, but the training process did not reproduce it consistently.
   Distinguish performance estimation from algorithm reproducibility.
10. Baseline flexibility may make movement unnecessary. This is a live hypothesis,
    not an inconvenient result to engineer away by weakening the static comparator.

## 9. Next experiments under consideration: not implemented or finalized

The user's latest request was to understand movement intuitively and test
important metrics on more independent runs and repeated environments. We agreed
on a **focused, staged notebook**, not another unrestricted search. The user
prefers few notebooks with clearly separated parts and substantial training,
but long runtime must serve a scientific question. A new version would normally
be V15; confirm that no one has created it since this handoff.

### Part 1: separate sources of randomness

Start with K=500 accepted moving versus matched accepted static, with ordinary
static as needed to isolate optimizer benefits. Include K=350 as a contrasting
setting, clearly distinguishing accepted movement from reference movement.

A proposed diagnostic design is three independently generated training datasets
times three optimization initializations per dataset: nine matched pairs per
count. Fix a prototype extraction/bank within a dataset/count while varying
policy initialization, and explicitly separate random streams for data,
extraction, initialization, minibatches, probes, validation, and evaluation.
Audit how the vanilla source policy affects extracted holdings/states; a bank
cannot be called fixed if the source policy silently changes with initialization.

This design is not yet a final power calculation or implemented protocol.
Work out base/source reuse, checkpoint selection, and fit counts before estimating
cost. Reevaluate fixed pairs on independent common test batches to quantify
simulation noise separately. Stable tiny Monte Carlo effects can still vary
substantially when a new policy is trained.

Success: a meaningful effect repeated across datasets and optimizations, or a
reproducible explanation of where the effect disappears. Failure: isolated wins
without a stable mechanism. Do not expand the grid in response to every failure.

### Part 2: report the whole risk/cost trade-off

Keep CVaR50 as the primary reference outcome; declare CVaR5, CVaR1, mean gain,
hedging-error bias/dispersion, transaction costs, bound use, compute, and
explanation fidelity as secondary. Derive correct premium-adjusted errors
rather than relabeling a gross P&L statistic. More extreme tails can be noisier,
not an easier way to establish significance.

Risk-adjusted/utility-indifference price requires its own consistent experiment,
including the relevant liability and no-liability problems; it is not an
arbitrary extra column to extract from current gain arrays.

The K=350 tail/cost pattern motivates a possible **tail improvement subject to
a prespecified CVaR50 noninferiority safeguard**. If pursued, choose the risk
preference and margin before new confirmation, and train static under the same
objective. A new tail loss helping both branches is not evidence for movement.

### Part 3: test whether motion is redundant with action learning

Question: does moving the reference locations create useful behavior that
equally trained fixed references cannot reproduce?

On training-only state banks, fit an action-only static approximation to a moved
policy under the same bounded action structure. Check whether it can reproduce
the behavior; then test full trajectories, because policies change their own
holdings and hence later states. State-bank imitation error alone is insufficient.
Include an ordinary risk-trained static control and account for extra fitting
budget. This is a mechanism diagnostic, not permission to alter deployment baselines.

Success: useful behavioral changes beyond what action adjustment recovers at
comparable capacity/budget. Failure: the same improvement is available with
static references, suggesting the value is optimization rather than location learning.

### Part 4: check that conditional opportunities persist

Before adding another calibrator, identify favorable contexts in development
and reevaluate them with independent simulated futures. Compare within-pair
learning with transfer between pairs. Ask whether there is both enough
financial benefit and sufficient observable information to exploit it.

Use a promising candidate family such as K=500 in a new experiment; V14's
selector used K=250. Do not retroactively relabel that old test. Hindsight
selection can diagnose opportunities but must be clearly marked nondeployable.

Success: conditional patterns repeat on independent outcomes. Failure: apparent
opportunities vanish on reevaluation or depend on future/hidden information.

### Part 5: policy-specific adaptation, then calibration

If opportunities survive Part 4, compare a within-pair predictor, the existing
cross-pair predictor, and cross-pair transfer plus a small fixed budget of
new-pair labeled training contexts, for example 20/50/100. Separate adaptation
contexts from calibration and final evaluation. A simple pair-specific offset/
slope or small regression should precede a larger network.

Compare market-only, prototype-informed, disagreement-only, validation-only,
always-static, and always-moving rules. Prototype features must demonstrate
incremental value if they are central to the contribution. Calibrate only a
predictor with useful ranking; uncertainty bounds do not fix backward ranking.
Specify deployment unit and risk estimand before deriving any guarantee.

Success: nontrivial authorization that improves actual deployed CVaR over strong
simple baselines while satisfying the declared risk criterion and preserving
explanations. Failure: always abstaining, exploiting noisy labels, or adapting
using evaluation outcomes.

### Environment scope, confirmation, and stopping

Start in the existing SV setting to isolate the problem. If a stable mechanism
emerges, test a small predefined set of volatility/cost changes, then BS transfer
and possibly empirical validation. New environments should test a hypothesis,
not provide more chances to find a positive result. Preserve adequate training
but do not assume doubling epochs is beneficial.

Freeze the final method, metric, effect-size target, safeguards, and analysis
before fresh confirmation. Use development variability to choose an appropriate
confirmation budget. It is acceptable to conclude that movement offers no
practically meaningful benefit under the tested design.

Possible publishable outcomes are a specific effective moving method, a useful
policy-aware conditional adaptation method, or a rigorous new characterization
of a reproducible failure/identifiability mechanism. A notebook full of null
comparisons alone is not automatically a conference paper. If benefit remains
tiny, unstable, and unexploitable, discuss narrowing or pausing rather than
endless tuning. The immediate task is not "make the interval positive somehow."

## 10. Supervisor's papers, uncertainty, and novelty boundaries

The supervisor supplied:

- Prediction-Powered Inference, Science: https://www.science.org/doi/10.1126/science.adi6000
- Conformal prediction survey: https://arxiv.org/pdf/2107.07511 (requested sections 1, 1.1, 3.3, 4.3, 4.6).
- An applied-statistics example: https://arxiv.org/pdf/2606.10224, intended as a
  model for methodological depth and presentation. Verify its actual contents
  from the supplied copy; do not invent its title, results, or publication status.

Conformal methods do not explain the internal logic of ProtoHedge; they can
quantify uncertainty about outcomes or authorize decisions under assumptions.
Reference-based interpretability and uncertainty quantification address
different questions.

The earlier empirical document derives a marginal unsafe-authorization result
for observed episode regret under exchangeability and fixed procedures. It
does not automatically apply to noisy, context-level simulated CVaR labels,
dependent historical windows, every regime, or conditional risk among approved
cases. V14 explicitly does not claim that theorem.

PPI combines predictions with real labels for statistical estimation. The
current project already observes its evaluation outcomes and has no natural,
prespecified larger proxy-only population. Do not force PPI into the paper
without a genuine estimand, proxy, gold label, and justified labeled/unlabeled
sampling design. Omitting it can be the correct methodological decision.

Do not claim that trainable prototypes, trust regions, prototype RL, conformal
calibration, or uncertainty-aware hedging are new in general. Read
`docs/NOVELTY_REVIEW_2026-10-24.md` and the related-work section of the V14 plan.
Relevant precedents include case-based prototype networks, ProtoPNet, prototype
RL methods, TRPO as an inspiration for limiting behavioral changes, and Learn
then Test / conformal risk control for explicit authorization risks. A routing
constraint does not inherit TRPO's policy-improvement theorem. The specific
contribution must be supported beyond assembling familiar components.

The original ProtoHedge experiments use CVaR50 as the main utility comparison,
also inspect extreme-tail CVaR1, terminal outcomes, analytical hedge behavior,
and reference explanations. Deep Hedging considers different risk preferences,
hedging-error distributions, transaction-cost effects, utility-indifference
prices, and scaling. Verify exact definitions in the supplied papers before
building a metric comparison. Do not retrofit whatever metric wins as the
original objective.

## 11. Runtime, resumption, and repository safety

Local workspace at handoff:
`/Users/yaniszaim/deephedging moveable prototypes`.

Use relative paths/root discovery in new workflows; allow `PROTOHEDGE_REPO_ROOT`.
The user commonly restarts the kernel and runs a new section/notebook from the
top. It must not rely on variables from old notebook cells.

- Preserve all earlier notebooks, their outputs, original Python files,
  checkpoints, and result folders. Use new versioned modules/notebook for new
  science. Do not rewrite completed V14 to make it into V15.
- Scientific source and configurations are fingerprinted. Imports depend on
  root-level modules. Editing shared source can invalidate old resume guards.
  Do not bypass fingerprints or edit protocol hashes to force a resume.
- `deephedging/__init__.py` is a package-path shim for the flat root tree.
  Do not restore the old recursive filesystem symlink or move modules casually.
- Native threading previously caused resource problems. Set OMP/MKL/OpenBLAS/
  VECLIB/NUMEXPR limits before scientific imports; retain threadpool controls.
- Use bounded-memory batched evaluation, atomic writes, disk-space checks,
  checkpointed optimizers/RNG/selection state, and per-run process locks.
- The user experienced kernel crashes and disk exhaustion. Never solve those
  by deleting completed experiments. Estimate disk and memory, not only epochs.
- Resume fits from checkpoints and contexts from committed batches. Test
  interrupted writes/resumption. Do not run two kernels on one output root.
- Runtime estimates must distinguish base fits, ordinary continuations,
  accepted-update continuations, and selector generation/bootstrap work. Use
  observed timing and report ranges. Do not multiply all remaining fits by an
  unrelated average or give inconsistent remaining-time arithmetic.
- Do not launch multi-day training just because the default profile is large.
  Normally implement, run engineering checks, explain workload, and let the
  user launch the research notebook unless explicitly asked otherwise.

Focused verification command:

```bash
PYTHONDONTWRITEBYTECODE=1 LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLCONFIGDIR=/tmp/protohedge-mpl python -m pytest -q -p no:cacheprovider tests/test_moving_prototypes_v14.py tests/test_moving_prototypes_v14_recovery.py
```

The November 7 cleanup verification passed 26 V14/recovery tests. One historical
V13 test asserts empty notebook outputs and conflicts with preserving the
completed notebook. Do not erase evidence to pass that assertion. Engineering
tests are not a guarantee of scientific validity or profitability.

### Cleanup and Git status

The repository was cleaned November 7. All 115 existing Python/notebook files
checked were byte-for-byte preserved. Thirteen disposable/superseded files were
removed; substantive manuscripts and V12/V13 scientific evidence remain.
Read `docs/REPOSITORY_CLEANUP.md` for the precise inventory.

`paper1.txt` became `paper/empirical_draft_expanded.tex` without changing contents.
Unrelated RL handoff/coursework files are retained under ignored `.local_archive/`.
Local data and run artifacts remain on disk but are excluded from Git. The
cleanup removed 332 formerly tracked data/output files from the index, not disk.
This is historical cleanup information, not a statement that those deletions
are still staged: the user subsequently changed Git state.

At this handoff inspection, Git status was clean, HEAD was
`f1430e7` (`Merge initial GitHub repository`), and remotes were:

- `newrepo`: https://github.com/yaniszaim/protohedge_moving_prototypes.git
- `origin`: https://github.com/yaniszaim/protohedge_extension.git

Recheck before any Git action. Do not overwrite user changes, reset the tree,
change remotes, commit, or push unless asked. Excluding data in the current tree
does not remove it from history. Saved empirical notebook outputs and earlier
commits need licensing/privacy review before public release. CRSP/OptionMetrics
data are not automatically redistributable. Do not claim the repository has
undergone a complete secret or licensing audit.

## 12. Important files and how they fit together

### Core implementation

| Files | Responsibility |
| --- | --- |
| `agents_torch.py` | Vanilla and prototype policies; buffers vs trainable locations; bounded reference actions; projection, masks, trust radii, snapping, convex-hull and historical variants |
| `prototype_extraction_torch.py` | Training-only state collection, normalization, clustering, representative prototypes |
| `prototype_loss_torch.py` | Prototype regularization helpers |
| `gym_torch.py` | Sequential state construction, trades/holdings, P&L/cost accounting, trajectory objective and diagnostics |
| `objectives_torch.py` | Monetary utility and hedging objective, including threshold conventions |
| `trainer_torch.py` | General training, optimizer groups, scheduling/freezing, regularization, checkpoint behavior |
| `run_train_torch.py` | Configuration and construction of training components |
| `world_torch.py`, `world.py` | Simulation interfaces/implementations; inspect actual world/config before assuming a process |
| `world_real_torch.py`, `panel_data_pipeline.py` | Corrected empirical fixed-contract world and data preparation |
| `features_torch.py`, `softclip_torch.py` | Feature layout and bounding semantics |
| `deephedging/__init__.py` | Flat-source package shim, important to imports and fingerprints |

### Current study modules

| File | Responsibility |
| --- | --- |
| `moving_prototypes_v14_utils.py` | Profile, workload, fingerprints, base extraction/fitting, cloned continuations, validation rankings, Parts A-C, audits, evaluation and progress |
| `moving_prototypes_v14_training.py` | Training subclass, routing/action limits, budget calibration, exact optimizer transactions, probe evaluation, rollback/resume |
| `moving_prototypes_v14_selector.py` | Context generation/cache, paired labels, fold separation, predictors, calibration, selected-strategy CVaR |
| `moving_prototypes_v14_reporting.py` | Tables and figures, including size and validation/holdout comparisons |
| `moving_prototypes_v14_runtime.py` | Hardware throughput and workload estimates |
| `moving_prototypes_v14_recovery.py` | Storage-only recovery, saved-run integrity/disk checks; intentionally outside scientific fingerprint |
| `moving_prototypes_v13_utils.py`, `moving_prototypes_v13_training.py`, `moving_prototypes_v13_selector.py`, `moving_prototypes_v13_runtime.py` | Historical V13 implementation and reused helpers; not disposable just because V14 exists |
| `moving_prototypes_v9_utils.py` | Simulation specifications, model configuration, batched evaluation, empirical tail metrics, analytical/unhedged references, earlier inference |

### Earlier studies and tests

`moving_prototypes_notebook_utils.py`, `proto_variant_tuning_utils.py`,
`moving_prototypes_phase2_utils.py`, and versioned V7-V12 utilities support
historical notebooks. `paper_study_torch.py`, `conformal_protohedge_utils.py`,
`real_data_analysis_torch.py`, and `real_data_sweep_torch.py` support empirical
studies and uncertainty analysis. Preserve them.

The `tests/` directory includes accounting/models, data pipeline, splits/
prototypes, paper study, and V10-V14/recovery tests. Read tests as explicit
invariants, not proof of all methodology. `pytest.ini` confines discovery to
tests. `requirements.txt` is the PyTorch environment; TensorFlow requirements
are separate. Root TensorFlow modules and original notebooks remain for provenance.

### Notebooks

All versions are under `notebooks/`, named `moving-prototypes-vN-...ipynb`.
Use filenames, not execution counters, to identify study versions. V14 has
both the main and resume-selector notebooks. Original TensorFlow/PyTorch
training and extraction notebooks, empirical panel notebooks, and `Data/`
cleaning notebooks are intentionally retained. Do not remove old outputs.

### Results and documentation

- `docs/reports/v14-2026-11-07/RESULTS_INTERPRETATION.md`: detailed latest analysis.
- Its `tables/metrics.csv`: per-model CVaR50/5/1, gains, costs, timing,
  checkpoint epochs, training/validation metrics, and audit diagnostics.
- `tables/summary.csv`, `paired_seed_effects.csv`, `leave_one_seed_out.csv`:
  matched comparisons; do not combine unlike comparators.
- `tables/validation_holdout.csv`, selection-ranking CSVs, and choice JSONs:
  reconstruct why a model/K was selected without pretending test chose it.
- `tables/selector_results.csv`, `selector_diagnostics.csv`,
  `selector_contexts.csv`, `selector_validity.json`: authorization, deployed
  metrics, predictor transfer, noisy labels, and validity limitations.
- `figures/`: size sweep, validation/holdout, and selector tradeoffs.
- `export_manifest.json`: hashes of compact copies. Context CSV omits only the
  machine-local `path` column; scientific values are unchanged. Full local
  context CSV retains paths for loading batch outcomes.
- `.deephedging_real_runs/...`: full checkpoints, requests, traces, update
  audits, calibration budgets, context batches, and per-path gain arrays.
  Inspect named directories, not the entire cache indiscriminately.
- `docs/README.md`: navigation; `docs/HISTORICAL_WORKFLOWS.md`: older protocols.
- `docs/MATHEMATICAL_METHOD.md`: earlier empirical estimand, convex hull,
  identifiability, episode-level conformal assumptions, and PPI omission.
- `paper/`: historical empirical drafts, not necessarily the user's current paper.
- `Data/README.md`: licensing and local-data boundaries; local manifests determine readiness.

## 13. What to provide after you inspect the repository

First respond with:

1. A concise statement of the strongest evidence, weakest assumptions, and
   what is still unknown. Explicitly separate fixed-pair significance from
   repeatability of the training procedure.
2. A recommended primary research direction, a limited secondary diagnostic,
   and the unsuccessful directions you would not carry forward.
3. A concrete staged experiment plan with comparisons, randomization units,
   data split roles, training budgets, metric priorities, and go/no-go criteria.
4. A fit/simulation/storage/runtime estimate based on the actual proposed
   workload and observed V14 timings, not a generic epochs-times-models guess.
5. A clear statement of what a successful result could support in a paper,
   what fresh confirmation remains necessary, and what would justify stopping.

If subsequently asked to implement, use a new versioned notebook and supporting
modules, preserve all old work, test the engineering and resume behavior, and
explain exactly which cells the user runs after a kernel restart. Do not claim
the research result before it runs. Keep explanations intuitive and candid;
the user understands ML/RL but does not want jargon to hide weak evidence.

The guiding question is: **Does moving the reference situations provide a
repeatable and useful advantage that changing their trades alone cannot, and
can any conditional advantage be identified without seeing future outcomes?**
