# Mathematical Method Contract

## Primary estimand

For model `m`, ticker `a`, seed `s`, and the frozen test distribution, let
`G_{m,a,s}` be normalized terminal net gain, including initial option premium,
fixed-contract terminal liability, self-financing spot hedge P&L, and
transaction costs. The self-financing hedge component is

`hedge P&L = sum_t delta_t S_t RET_{t+1}`,

where CRSP total return includes cash distributions. Define lower-tail expected shortfall by

`ES_0.05(G) = E[G | G is in the lowest 5 percent]`.

The primary paired contrast is `moving_joint` (`M`) against static ProtoHedge
(`S`) and is

`Delta_ES = average_{a,s} [ES_0.05(G_{M,a,s}) - ES_0.05(G_{S,a,s})]`.

Positive values favor moving prototypes. The empirical estimator always uses
the mean of exactly the worst `ceil(0.05*n)` observations. Its confidence
interval is computed by resampling contiguous start-date blocks and
recomputing both nonlinear expected-shortfall terms inside every draw. The
same sampled calendar blocks are used for all seeds and assets.

The block interval is an asymptotic dependence-aware procedure, not a
distribution-free guarantee. Its interpretation assumes that the paired
market-time process within the frozen test period is sufficiently weakly
dependent for a 20-start-date moving-block approximation to be meaningful.
The assets and four optimization seeds are treated as fixed study contexts;
the estimand weights every ticker-seed context equally.

Secondary outcomes are paired mean net gain, gross premium-adjusted replication
error RMSE, transaction cost, and trade-bound occupancy. The strong-anchor and
vanilla model contrasts are also secondary. They cannot replace the primary
outcome or contrast after results are observed.

### Prospective data-readiness amendment

The available IvyDB US quote-date endpoint is August 29, 2025. Fixed-contract
construction leaves 104 SPY, 107 QQQ, 109 IWM, and 94 XLF test episodes. These
counts were inspected before any corrected test gain or model diagnostic. The
original implementation gate of 100 episodes had no direct statistical basis,
so it was prospectively replaced by the requirement that each ticker contribute
at least five observations to the exact empirical CVaR5 tail. Since
`ceil(0.05 n) >= 5` first holds at `n=81`, all four assets pass. Models, seeds,
training settings, outcomes, contrasts, bootstrap inference, and conformal
procedures remain unchanged. The amendment is stored immutably alongside the
frozen protocol and its hash is included when the test partition is opened.

This rule establishes estimability, not precision. Five or six tail observations
per ticker imply potentially wide uncertainty intervals, and the synchronized
moving-block bootstrap must communicate that limitation rather than treating
overlapping episodes or optimization seeds as independent market observations.

## Convex-hull prototypes

Let `p_k^0` be prototype `k`'s initial training-state medoid and let
`z_{k1},...,z_{kJ}` be its fixed nearest-neighbor training states. The manifold
variant is

`p_k(theta) = (1-rho_k) p_k^0 + rho_k sum_j alpha_kj z_kj`,

where `rho_k` is constrained to `[0,1]`, `alpha_kj >= 0`, and
`sum_j alpha_kj = 1`. In code, `alpha` is a softmax and `rho` is a clipped
movement gate initialized at zero.

The coefficients on `{p_k^0,z_{k1},...,z_{kJ}}` are
`{1-rho_k,rho_k alpha_k1,...,rho_k alpha_kJ}`. They are nonnegative and sum to
one. Therefore `p_k(theta)` remains in the local training-state convex hull for
all parameter values. At `rho_k=0`, it exactly equals the static medoid.

This guarantee concerns the forward prototype location. It does not imply that
the location is economically representative unless the training-state bank and
features are themselves appropriate, which is why nearest-state distance and
usage diagnostics remain required.

## Identifiability limitation

ProtoHedge similarities depend on distances between `phi(x)` and `phi(p_k)`,
where both the shared projection `phi` and prototype locations may be trained.
The raw prototype displacement is not identified by the policy loss alone:
different projection parameters, prototype coordinates, and prototype-action
permutations can produce similar distances and actions. Consequently, the
paper will not interpret raw movement by itself as a discovered market state.

Two exact invariances make this concrete. First, applying the same permutation
to prototype locations and prototype actions leaves the policy unchanged.
Second, for any orthogonal matrix `Q` and vector `c`, replacing every latent
representation `phi(x)` and `phi(p_k)` by `Q phi(x)+c` and `Q phi(p_k)+c`
preserves every squared distance, responsibility, and action. In addition, if
the learned projection is non-injective, raw prototypes in the same projection
fiber are observationally equivalent to the policy. Therefore neither raw
prototype labels nor absolute latent orientation are identifiable from the
hedging loss. The analysis focuses on permutation-aligned distances,
responsibilities, actions, and geometry rather than assigning meaning to an
unaligned coordinate.

The numerical identifiability audit reports raw and latent Hungarian distances,
pairwise-geometry correlations, responsibility divergence, assignment
agreement, action and position similarity, projection movement, and prototype
and projection gradient norms. Projection-frozen and convex-hull variants are
robustness checks, not substitutes for this limitation.

## Conformal fallback guarantee

For an episode with information `X`, define regret

`R = G_static - G_moving`.

An analysis-only model produces a point prediction `r_hat(X)`. On a separate
calibration sample, define signed scores `E_i = R_i-r_hat(X_i)` and let `q` be
the finite-sample `(1-alpha)` split-conformal quantile. The upper regret bound is

`U(X) = r_hat(X) + q`.

Moving ProtoHedge is authorized only when `U(X) <= tau`, where the frozen
tolerance is `tau=0.001`. If the calibration examples and the next test example
are exchangeable conditional on the already fitted score model, then

`P(R > U(X)) <= alpha`.

The unsafe-authorization event `{U(X)<=tau and R>tau}` is a subset of
`{R>U(X)}`. Therefore its marginal probability is at most `alpha`. The primary
implementation uses non-overlapping episodes to reduce the most direct
dependence from 20-day rolling windows. This does not prove exchangeability in
financial time series; temporal, regime-conditional, rolling, and
recency-weighted results explicitly test sensitivity to that assumption.

The finite-sample statement additionally requires that the candidate,
baseline, feature map, score model, tolerance, and calibration rule are fixed
before the test outcome is observed, and that calibration scores are computed
without test labels. Only the fixed pooled non-overlapping rule is assigned
this formal claim. Regime, rolling, and recency-weighted variants are reported
as diagnostics unless their stronger assumptions are established separately.
Numerical validation reports both ordinary two-sided interval coverage and the
one-sided upper coverage that corresponds directly to the unsafe-authorization
guarantee.

## Prediction-powered inference decision

The current dataset has realized gold outcomes for every empirical episode and
does not contain a substantially larger proxy-only target population. There is
also no prespecified inexpensive proxy whose relationship to the paired CVaR
estimand has been validated. Prediction-powered inference is therefore omitted
from the main method. It should be reconsidered only if both a natural
proxy-only sample and a fixed proxy are defined before outcome analysis.
