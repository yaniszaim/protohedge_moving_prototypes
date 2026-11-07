# V13 targeted-movement study

Run `notebooks/moving-prototypes-v13-targeted-movement-study.ipynb` from a fresh
kernel. The default is the full study. The first cell applies native thread
limits before scientific-library imports; keep these limits on this Mac.

## Workload

The main study has 45 hedging fits across three fresh SV seeds. Each seed has
20,000 training paths, 8,000 validation paths, 100,000 development-evaluation
paths, and 5,000 explanation-audit paths. Bases train for 800 epochs;
continuations train for 400. All branches are selected by empirical validation
CVaR50. Validation and full restart checkpoints occur every five epochs.

| Part | Question | New fits |
| --- | --- | ---: |
| Shared | Vanilla source and static bases at K=100/500 | 9 |
| A | Static, reference movement, tight/loose behavioral cap | 12 |
| B | Trial selection alone and combined with the selected cap | 6 |
| C | Two setback penalties, each with matched static/moving arms | 12 |
| D | Static/selected-moving continuation at K=500 | 6 |
| E | Context-level policy deployment selector | No new hedging fits |

The optional Black-Scholes transfer adds 12 fits and is disabled by default.
The notebook's local timing probe estimates the full A-E workload before it
starts. It is not a research fit. Epoch timings and progress are printed during
training, and actual timing data are saved with every model.

## Controls and interpretation

- CVaR50 is primary; CVaR5 is secondary. This is development, not confirmation.
- Same-seed branches share trajectories, minibatch order, initial checkpoint,
  action learning rate, and continuation length. Their projections are frozen.
- V12 movement mechanics are a reference, but the V13 objective is CVaR50, not
  the former hybrid objective. This is not a numerical V12 reproduction.
- Behavior caps use a fixed training-calibrated action-change scale. During
  backtracking, action parameters do not change. This is a sampled, local
  constraint, not a theorem about all states or later rollouts.
- Trial selection evaluates full paired rollouts on two rotating training-only
  probe batches. Successful trial steps select a temporary movement mask;
  trial positions are restored. The mask allows at most 32 concurrent movers
  (at most eight after a trial refresh), not 32 distinct movers over all epochs.
- Probe gradients are computed on randomly sampled paths: the simulator sorts
  paths by their terminal price, so using its first minibatch would bias probes.
- A rejected prototype update rolls back optimizer state. Inactive prototypes
  keep their current positions rather than being snapped to their initial ones.
- Both setback-penalty arms use the same frozen base-reference gains. Validation
  selection does not include the penalty or anchor term.
- Model/size choices depend on validation only. All seeds remain in evaluation.
  Reported path-bootstrap intervals condition on a fitted model pair; they do
  not solve the three-seed limitation or establish general superiority.

## Context selector

For each frozen model pair, E generates 100 predictor-training, 100 calibration,
and 100 test contexts, each labeled with 10,000 paired futures. An independent
128-case inception sample supplies quote and routing summaries before a whole
policy is authorized for that market context. Hidden realized volatility,
future returns, future model outcomes, and simulator dynamics parameters are
excluded from predictors. Implied volatility is an observable quote quantity.

Ridge, depth-two tree, and volatility-only rules are compared with always-static
and always-moving. Their calibrated variants use an upper residual quantile,
inflated by an estimated Monte Carlo label bound. This is exploratory, not a
validity proof for unknown true CVaR differences. Both joint unsafe-authorization
rate and harm among authorized contexts are reported and kept distinct.
Always-static has zero authorization and zero joint unsafe authorizations.
The selected policy's pooled CVaR is calculated separately from mean per-context
CVaR improvement. Conditional-on-model context evidence is not independent
evidence across hundreds of trained policies.

## Restart and files

Artifacts live under `.deephedging_real_runs/moving_prototypes_v13/large/<hash>`.
Restart the kernel and Run All with unchanged code/configuration to continue.
An interrupted fit loses at most the epochs after its last five-epoch checkpoint;
optimizer moments, minibatch RNG, moving masks, behavioral cap, current state,
and best validation checkpoint are restored. A completed fit is hash-checked
and skipped. Each selector context is also saved separately. Do not run two
kernels against the same output root. Never delete prior output roots to resume.

Main tables are `summary.csv`, `paired_seed_effects.csv`, `metrics.csv`,
`selector_results.csv`, and `selector_contexts.csv`. Every fit contains
`training_trace.csv`, `prototype_trials.csv`, `metadata.json`, `gym_state.pt`,
and `resume.pt`. Failed/nonfinite runs stop explicitly rather than disappearing
from the reported seed count. Older notebooks and trainers are unchanged.

For a separate engineering check, set `MOVING_PROTOHEDGE_V13_PROFILE=smoke`
before launching the kernel. Smoke results are not research evidence. Leave
the default `large` profile in place for the substantive experiment.
