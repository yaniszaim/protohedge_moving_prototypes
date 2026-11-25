# V15 stage log (decisions, in the order they were made)

Plan: `docs/V15_EXPERIMENT_PLAN.md` v2, approved 2026-11-13. Code: `v15/v15.py` (arms, banks,
diagnostics, evaluation, summaries) and `v15/queue_runner.py` (job queue with a hard cap of 4
concurrent compute processes, per the user's limit). Outputs: `.deephedging_real_runs/v15/`.
Every entry below was written before the data it governs existed, unless it says otherwise.

## 2026-11-13 11:00 - primary layer (rule from plan section 0)

Plain-distance ProtoHedge at K=100, BS, 100,000 test paths: paper -0.14%, r1 +0.06%, r2 -0.07%,
r4 +0.10% of abs(U_DH) (r3 still training). At least 4 of 5 replicates are within 1% whatever r3
gives, so **plain distance is the primary layer**; the released MLP layer is the
flexible-metric contrast.

## 2026-11-13 11:15 - implementation choices fixed before Stage 1

- **Seeded initial weights.** The released layer initialises with unseeded Keras initializers,
  so `tf.random.set_seed` does not make two runs of one configuration start alike (checked: two
  fresh processes gave different initial actions). V15 layers draw the same distributions
  (actions N(0, 0.05^2) as Keras `random_normal`; MLP kernels Glorot-uniform, zero biases) from
  a seed derived from the replicate's TensorFlow seed (null arm: +7919). Checked in fresh
  processes: fixed and moving twins start identically, the null arm does not, and two 2-epoch fits
  of one configuration are bit-identical, so batch order is deterministic too. The forward
  computation is the released one (Stage 0 weights loaded into the V15 layers reproduce Stage 0
  test utilities exactly: difference 0.0 for both layers).
- **Stage 0 fits reused** as fixed arms where configuration, bank, data and seed coincide (BS
  plain and MLP at K=100, SV MLP at K=500). Wherever such a fit is the comparator of a moving
  arm, a V15-seeded refit (`--fresh`) is used instead, so every benefit B is between
  identically initialised twins.
- **Banks** at new K are extracted from the Stage 0 vanilla agents exactly as in the notebooks;
  the standardization of the DH-visited states matches the Stage 0 banks to 0.0. Random
  placement: K distinct DH-visited training states, fixed numpy seed per (world, replicate, K).
- **Evaluation sets:** development set 20,000 paths (seeds BS 20261121, SV 20261122), used for
  every development choice; Stage 0 test sets (100,000 paths) for reported numbers; Stage 4 test
  seeds BS 20261131, SV 20261132, unused until Stage 4.
- **Snapped readout:** each moved prototype is replaced by its nearest DH-visited training state
  (the pool k-means draws from), actions unchanged.
- **"When" diagnostics of every bank, computed before training:** quantization error of
  DH-visited states (all and CVaR50-tail paths); distillation, i.e. the least-squares fit of the
  bank's actions to the DH policy within the layer's action bounds (solved exactly as a
  box-constrained quadratic program; a first version that clipped an unconstrained solution was
  ill-conditioned for dense banks and was fixed before any Stage 1 run), reported as R^2 and as
  the closed-loop CVaR50 gap of the distilled policy on the development set.
- **Pilot rule (Stage 2a), fixed now:** s in {1, 0.1} is chosen by the larger mean
  development-set benefit over the two pilot replicates; if the two means differ by less than m,
  s = 0.1 (smaller displacement, closer to real states).
- **Queue order:** BS plain frontier first (Gate 1 for BS and the pilot), then the SV plain
  frontier (the long pole under the 4-core cap), then the MLP frontiers.

## 2026-11-13 11:16 - Stage 1 launched

60 jobs (45 new fits, 9 Stage 0 fits re-evaluated, 6 bank/diagnostic jobs).

## 2026-11-13 12:45 - last plain replicate (r3) finished

r3: -0.13% of abs(U_DH). Final: 5 of 5 BS replicates within 0.15% of DH (mean -0.03%, 95% CI
-0.17% to +0.10%); the primary-layer decision above stands. Reproduction report section 6 filled.

## 2026-11-13 13:05 - Gate 1 details the plan leaves open (fixed before any Stage 1 fit finished)

- **K* is computed on the development set** (20,000 paths), like every development choice; the
  test-set frontier is reported alongside, never used for the choice.
- **Random-placement condition.** Random banks exist only for the plain layer at BS K=30 and
  SV K=100 (plan, Stage 1 table), so the condition "random equals k-means within m at K* under
  both layers" is checked where random placement was run: plain layer, mean development-set
  utility difference (random minus k-means, paired by replicate) within +-m. If that holds,
  placement does not matter at the only size where it was tested, and I stop and report before
  Stage 2b.
- **Scheduling.** The Stage 2a pilot is queued as soon as K* is known (the k-means frontier is
  complete), without waiting for the three random-placement fits, so that it is not stuck behind
  3-4 h SV fits under the 4-process cap. The pilot is a mechanics check (choice of s,
  displacement); the random-placement condition above is still checked before Stage 2b is queued.

## 2026-11-13 22:20 - K* for BS is 50 (Gate 1 rule; two K=50 replicates still training)

Development-set frontier (plain, k-means, mean of paper/r1/r2): K=10 -20.9%, K=30 -18.9% (both
complete, both outside 1-10%), K=100 -0.14% (complete), K=50 -1.40% (paper only so far). In all 10
completed fits the development gap is within 1.4 points of the best-training-loss gap. The two
running K=50 fits already have best training losses 2.5% (r1) and 3.6% (r2) of abs(U_DH) above
their DH, and a running best can only fall. So the K=50 mean will lie between about 0.3% and 3.4%,
and either branch of the rule gives K=50: it is the smallest K in 1-10%, or, below 1%, it is
closer to 3% than K=100 (0.14%). **K*_BS = 50; 2K* = 100 (Stage 0 fits).** The formal Gate 1
computation is rerun when the two fits finish and must agree; if it does not, the pilot is
discarded.

**Load.** The machine's load average is about 350 on 10 cores from the user's other jobs, and our 4
niced fits get about 45% of a core each: BS fits now take 5-6 h (K=10: 2.6 h before the load rose).
The plan's 4-day estimate becomes roughly two weeks at this load. The cap stays at 4 processes.
Queue priority is reordered to put the decisions first. The order is now: the SV bank and
diagnostics of the paper replicate (cheap; shows where the SV cliff is), the Stage 2a pilot, the
last BS random fit, the other SV banks, BS MLP K=50 (needed in Stage 2b), the SV plain frontier
(K=50, 100, random 100, 250, then 500), and then the MLP frontiers at other K (needed only in
Stage 3). Nothing is dropped.

## 2026-11-13 22:45 - placement finding at BS K=30; Stage 3 K=30 arms moved forward; W4 added

Pre-training diagnostics (all three replicates) and running fits, before any moving arm exists:

| BS, K=30 | quantization error | distillation R^2 | distilled dev gap | trained fixed gap |
|---|---|---|---|---|
| k-means medoids (paper's placement) | 0.142-0.144 | 0.69-0.73 | -15% to -20% | -17.8% to -19.6% (dev, final) |
| random real states | 0.36-0.42 | 0.95-0.98 | -0.4% to -1.5% | ~1.1% / 2.7% (best training loss so far, paper / r1) |

The banks are sound (30 unique medoids, no empty clusters, same price and time ranges). So at
K=30 the paper's density-based placement leaves about 18% of abs(U_DH) that a different choice of
30 real states recovers. Quantization error, k-means' own objective, ranks the two banks the wrong
way, while the distillation gap ranks them correctly. This is the Gate 1 random-placement check in
the direction that keeps the study going (placement matters), pending the last random fit.

Decisions, before any moving-arm result:

- **Stage 3's BS plain K=30 moving arms are run now, right after the pilot**, at both s in {1, 0.1}
  for paper and r1 (4 fits), because K=30 has the most room for movement (about 18%). They are
  exploratory with respect to s: **the s rule stays the pilot at K* = 50, unchanged.** The arms at
  the chosen s become Stage 3 arms (r2 is added at the chosen s); the others are reported as a
  sensitivity check.
- **New pre-registered test W4 (when):** at equal K, B is larger for the bank with the larger
  fixed distillation gap: B(k-means K=30) > B(random K=30), paired by replicate (paper, r1, r2),
  with a one-sided 90% bound. This needs moving plain random K=30 (3 fits at the chosen s), added
  to Stage 3. It is the one comparison where K is held fixed and coverage differs, so it
  separates "coverage predicts B" from "K predicts B" (W3).
- **"Help" at K=30, stated now:** the efficiency question becomes whether moving plain K=30
  (k-means start) is non-inferior (margin m) to fixed plain K=50 and K=100. This is reported as a
  Stage 3 result; the K* = 50 criteria of Stage 2 are unchanged.

## 2026-11-14 01:10 - SV pre-training diagnostics (replicate paper); W4 extended to SV

Banks of replicate paper (the r1 and r2 banks are next in the queue), before any SV plain fit:

| SV, paper | spacing | quantization error | distillation R^2 | distilled dev gap |
|---|---|---|---|---|
| k-means K=50 | 1.14 | 0.49 | 0.64 | -8.2% |
| k-means K=100 | 0.94 | 0.33 | 0.66 | -7.1% |
| k-means K=250 | 0.73 | 0.20 | 0.84 | -1.8% |
| k-means K=500 | 0.59 | 0.14 | 0.95 | -0.27% |
| random K=100 | 0.65 | 0.61 | 0.91 | -0.75% |

The BS K=30 pattern recurs in SV: at K=100, random real states distill to -0.75%, against -7.1% for
k-means, although k-means has half the quantization error. Doubling the k-means bank from 50 to
100 barely changes the distilled fit (R^2 0.64 to 0.66). Exploratory observation, not
pre-registered: in the 10 banks diagnosed so far (5 BS, 5 SV, replicate paper), distillation R^2
follows the median prototype spacing (in the kernel's standardized units) more closely than the
quantization error. At equal K, random banks have the smaller spacing because they sit where the
visited states are dense.

Decisions, before any SV fit and before any moving-arm result:

- **W4 is extended to SV** (SV carries the claims, plan section 0): B(k-means K=100) > B(random
  K=100), paired by replicate (paper, r1, r2), one-sided 90% bound. This needs moving plain random
  K=100 in SV (3 fits at the chosen s, queued after the SV k-means frontier once s is known) and
  moving plain k-means K=100 (a Stage 2b or Stage 3 arm, whichever K*_SV makes it). W4 is
  reported per world; it is supported in a world if the one-sided 90% lower bound of the paired
  difference is above 0.
- **W3 reporting, fixed now:** the pre-registered comparison stays the rank correlation of B with
  the distillation gap against that with log K, over the 16 k-means world x K x layer conditions.
  Rank correlations with spacing and with quantization error, and the 18-condition version that
  adds the two random-placement conditions, are reported as exploratory.
- **Exploratory readout `diagnose-detail`** (new v15.py command, smoke-tested first in the queue):
  the distillation error by time step, where the prototypes sit by time step, and the trained
  fixed arms' open-loop error on DH-visited states, for BS and SV replicate paper. Descriptive;
  not a W3 predictor.

## 2026-11-14 01:15 - Stage 3 analysis code fixed before any Stage 3 data; a bug fixed before use

- **`v15.py when --set test --step <s>`** computes W1-W4, an efficiency table and a mechanism
  summary. The definitions are in the code header and match the plan and the entries of 2026-11-13
  22:45 and 2026-11-14 01:10. W1-W4 are reported on the Stage 0 test sets (100,000 paths), as the
  plan prescribes for reported numbers in Stages 1-3; the development-set version is printed
  alongside. The code has been run only on a synthetic results tree.
- **The efficiency table adds one comparison:** each moving k-means arm against the fixed
  random-placement arm of the same K (BS 30, SV 100). It asks whether movement beats the better
  static placement. Descriptive; no criterion is attached.
- **Mechanism readout extended** (plan: "toward tail-path or high-sensitivity states of the DH
  policy?"). At each prototype, before and after training, two quantities are recorded:
  - the norm of the local slope of the DH policy in the market features (price and time; the
    position features excluded), from a local linear fit on its 256 nearest DH-visited states;
  - the local radius, the distance to the 256th neighbour.
  Both are also expressed as percentiles within 2,000 random DH-visited states. "Toward
  high-sensitivity states" is read from the fraction of prototypes whose sensitivity rose and from
  the change in the median percentile.
- **Bug fixed before use.** `main()` reset `--step` to 1 for every command run without
  `--moving`, so `gate2`, `jobs --stage 2b/3` and `when` would have ignored `--step 0.1`. None of
  these had been run with `--step`. The reset now applies only to single-arm commands (train,
  evaluate, diagnose-arm).

## 2026-11-14 01:18 - queue priority: SV plain K=50/100 ahead of BS MLP K=50

SV carries the claims, and its fits are the longest. The critical path is the SV plain frontier,
then Gate 1 SV, then Stage 2b SV. So the six SV plain k-means fits at K=50 and K=100 now come
before the three BS MLP K=50 fits, which are needed only for the transparency comparison at Gate 2
BS. Nothing is dropped.

## 2026-11-14 01:45 - Gate 1 BS formally confirmed: K* = 50; first random-placement result

The last two K=50 fits finished (r1 at 23:58, r2 at 01:40). Development-set frontier (plain layer,
k-means, mean of paper, r1 and r2, from `v15.py summarize --set dev`):

| K | 10 | 30 | 50 | 100 |
|---|---|---|---|---|
| mean dev gap | -20.95% | -18.86% | -1.98% (paper -1.40, r1 -2.35, r2 -2.18) | -0.14% |

K=50 is the smallest K with a gap between 1% and 10%: **K*_BS = 50**, as determined at 22:20, so
the pilot stands. The no-room condition does not hold (every gap except K=100's exceeds m).

Random placement at K=30, replicate paper (dev): -0.60%, against -17.79% for k-means; the paired
difference is +17.2% of abs(U_DH), about 75 m. r1 and r2 follow. In the one replicate available,
the stop condition "random equals k-means within m" does not hold.

## 2026-11-14 01:55 - why k-means fails at small K (exploratory readout); mechanism predictions M1, M2

`diagnose-detail`, BS, replicate paper (descriptive):

| bank | spacing | distilled R^2 | distilled R^2 after t=0 | trained fixed open-loop R^2 after t=0 | trained actions |
|---|---|---|---|---|---|
| k-means K=10 | 1.37 | 0.63 | 0.08 | 0.04 | -0.14 to +0.61 |
| k-means K=30 | 0.73 | 0.73 | 0.33 | 0.10 | -0.89 to +0.74 |
| k-means K=50 | 0.58 | 0.98 | 0.96 | 0.91 | -3.19 to +4.02 |
| k-means K=100 | 0.47 | 1.00 | 0.99 | 0.98 | -2.82 to +2.38 |
| random K=30 | 0.52 | 0.98 | 0.96 | 0.92 | -3.77 to +2.28 |

- **Where k-means fails.** The initial trade (t=0) is one state shared by all paths: about 5% of the
  visited states and most of the action variance. Every bank fits it exactly (k-means puts a medoid
  on it). The failure of k-means at K<=30 is in the rebalancing trades (t>=1), with R^2 0.08 and
  0.33. A policy that trades the initial delta and then barely rebalances is close to a static
  hedge, consistent with fixed gaps of about 19-21%.
- **How the working banks represent rebalancing.** In the banks that work, the distilled and the
  trained actions come in pairs of nearby prototypes with large opposite actions (up to the
  +-5 bound), far outside the DH trades at those states, which are mostly a few hundredths.
  - The plain policy is pi(x) = sum_k w_k(x) a_k with softmax weights of fixed width, so its local
    slope is 2 Cov_w(a, p).
  - A large slope (the rebalancing trade moves one-for-one against the position) therefore needs
    nearby prototypes with very different actions: "dipoles".
  - At small K, k-means medoids are evenly spaced at about the kernel width (spacing 0.73 at K=30)
    and have no close pairs; random draws have some (spacing 0.52).
  - This is the likely mechanism behind the 01:10 observation that the distilled fit follows
    spacing.
- **Consequence for interpretability** (exploratory). In a working bank, a prototype's action label
  is not the trade made at its state. `diagnose-arm` now also records:
  - the maximum and median |action|;
  - how far the action label lies from the DH trade at the nearest visited state;
  - how far the policy at the prototype lies from that trade.
  The two distances are in units of the SD of the DH rebalancing trades.
- **Snapping risk.** Where dipoles carry the policy, snapping is at risk: moving each member of a
  tight pair to its nearest real state perturbs a large difference of actions. Snapping retention
  is already a pre-registered criterion (at least half of B); no new test.

Mechanism predictions, fixed before any K<=30 moving arm has started. They are checked by `when`
per replicate for the BS plain k-means moving arms at K=10 and K=30 at the chosen s, and reported
for every other moving arm:

- **M1 (movement brings prototypes together):** the trained bank's median nearest-neighbour spacing
  is below the initial one.
- **M2 (movement builds dipoles):** the moving arm's max |action| exceeds its fixed twin's.

Each prediction is supported if it holds in all three replicates at both K.

## 2026-11-14 08:58 - Stage 2a pilot: s = 0.1 (frozen); queue order for Stage 2b BS, Stage 3 BS and W4

`v15.py pilot --set dev --kstar bs:50` (`summary/pilot_2a.json`). BS, plain, K* = 50, replicates
paper and r1, development set. Gap to DH in % of abs(U_DH); B in units of m = 0.00023:

| arm | paper | r1 |
|---|---|---|
| fixed K=50 (twin) | -1.40% | -2.35% |
| moving s=1 | -0.56% (B = 2.1 m) | +0.14% (B = 6.2 m) |
| moving s=0.1 | +0.10% (B = 3.8 m) | +0.30% (B = 6.6 m) |
| moving s=1, snapped | -28.6% | -40.6% |
| moving s=0.1, snapped | -1.80% (B = -1.0 m) | -0.42% (B = 4.8 m) |
| fixed K=100 (Stage 0 fit) | -0.22% | -0.05% |

Mean B: s=1 0.00097 (4.2 m), s=0.1 0.00121 (5.2 m). They differ by 0.00024 (1.03 m), so the rule
takes the larger mean: **s = 0.1**, for every moving arm from here on (Stages 2b, 3 and 4). Either
branch of the rule would give 0.1.

Descriptive (n = 2, not a test):
- **Gap closed.** At s=0.1 both moving arms end above DH on the development set (by 0.10% and
  0.30%, both less than m), so movement closes the whole fixed gap (1.40% and 2.35%). Both are also
  ahead of fixed K=100, by 0.32% and 0.36%.
- **Snapping at s=0.1** keeps 37% of B on average, and the paper replicate is negative. The Gate 2
  criterion (at least half) is decided on 5 replicates.
- **s=1** moves prototypes about 3.7 spacings and kills 20-29 of the 50. The survivors end about 2
  spacings from any real state, and snapping then wrecks the policy.

Mechanism readouts at K=50 (`diagnose-arm`; exploratory):
- **Movement at s=0.1:**
  - median displacement is 1.0 initial spacing;
  - 0-1 dead prototypes (about 44.5 effective of 50);
  - median distance to the nearest real state is 0.09-0.11, which is 0.15-0.18 spacing.
- **At K=50, movement removes dipoles instead of building them.**
  - The bank spreads out: median spacing goes from 0.58 to 0.78 (paper) and from 0.60 to 0.68 (r1).
  - Max |action| falls to 1.10-1.13 (fixed twin in paper: 4.02, 01:55 table).
  - The policy at each moved prototype lies a median 0.3 SD of the DH rebalancing trades from the
    DH trade at the nearest visited state; the action labels lie 1.5-1.6 SD away.
  - The fixed twins' values for these label fields come with `mech-bs-fixed`.
- **M1 and M2 stay as registered:** K=10 and K=30 only, at s=0.1. K=50 is reported, not tested.
  That the fixed K=50 bank already represents rebalancing (with dipoles) while K<=30 does not is
  the difference these predictions rest on.

The K=30 s=1 arms (paper, r1) were queued before the pilot as a hedge on s. They now fall outside
every registered test. They keep running: 1-2 of their roughly 6 h are done, and stopping them would
save about 9 slot-hours. They are reported descriptively with the K=30 s=0.1 arms as a 2x2 (K in
{30, 50} x s in {1, 0.1}, n = 2) on whether the step choice depends on K.

Jobs added (s = 0.1), each moving arm and each new fixed twin followed by its `diagnose-arm`
readout:
- Stage 2b BS (`v15.py jobs --stage 2b --kstar bs:50`). 17 fits:
  - r2 moving plain K=50;
  - r3 and r4: fixed and moving plain K=50, fixed MLP K=50;
  - moving MLP K=50 x5;
  - seed null x5.
  Plus two evaluations of the Stage 0 K=100 fits (r3, r4).
- Stage 3 BS (`--stage 3`), 22 fits:
  - moving plain and MLP at K=10 and K=100;
  - moving MLP at K=30, and moving plain at K=30 for r2;
  - fresh fixed twins at K=100.
- W4 moving random arms, 3 replicates each: BS K=30 and SV K=100.
- Readouts for the fixed twins no block covered: MLP K=10/30 (BS), random K=30 r2 (BS), random
  K=100 (SV).

New queue order (file order is priority; nothing removed or rewritten; backup next to `jobs.txt`):
1. `diagnose-arm` readouts and `detail-sv-paper`. Each starts as soon as its arm is done; a few
   minutes each.
2. Banks: `banks-sv-r1/r2`, `banks2-bs-*`.
3. Gate 1 SV (plain fixed K=50 and K=100, x3), interleaved with the BS primary at K* (r2 moving;
   r3 and r4 fixed and moving). This takes the primary to n = 5. SV is the critical path: its
   Stage 2b waits on K*_SV.
4. M1/M2 arms: moving plain K=10 x3 and K=30 r2.
5. W4 BS: random K=30 fixed r2, then moving x3.
6. SV random K=100: fixed x3 (Gate 1 SV random check), then moving x3 (W4 SV).
7. Rest of Stage 2b BS: 2K* evaluations (r3, r4), MLP K=50 fixed x5 and moving x5, seed nulls x5.
8. SV plain K=250/500 x3.
9. Rest of Stage 3 BS: K=100 (fresh twins and moving, plain and MLP); MLP K=30/10 (fixed twins and
   moving); MLP K=100 Stage 0 evaluations.
10. SV MLP fixed (Stage 1).

Stage 2b SV and Stage 3 SV are added once Gate 1 SV gives K*_SV.

## 2026-11-14 09:05 - added comparator: fixed random K=50 (BS); label self-consistency readout

Fixed before any random K=50 bank exists, and before any Stage 2b result from r2-r4:

- **Fixed plain random K=50, BS, replicates paper, r1, r2.** There are 3 fits; the bank draw follows
  the existing random-bank seed rule. They are queued right after the W4 BS arms.
  - The question is whether, at K*, movement does better than simply taking a different set of 50
    real states. At K=30 random states closed most of the k-means gap (01:45).
  - Reported in the existing `when` efficiency table: moving k-means K=50 minus fixed random K=50,
    raw and snapped, paired by replicate, non-inferior if the one-sided 90% lower bound exceeds -m.
    Test set; development set alongside.
  - It is not a Gate 2 criterion and changes no registered test (W4 stays at BS K=30 and SV
    K=100).
  - For SV the same comparison uses the random K=100 arms if K*_SV = 100; otherwise it is decided
    when K*_SV is known.
- **Label self-consistency (descriptive interpretability readout, every arm, fixed and moving).**
  - Definition: the median over prototypes of |a_k - pi(p_k)|, the action label against the
    policy's own action at the prototype's (moved) state. It is in units of the SD of the DH
    rebalancing trades, next to the two DH-referenced distances recorded since 01:55.
  - A prototype explanation ("near this state the hedge trades a_k") is faithful only if this is
    small. Dipole labels make it large.
  - It is computed after the fact from the saved weights and prototypes (no new fits), and reported
    as moving minus fixed twin, paired by replicate. It is not a test.

## 2026-11-14 14:16 - K=30 moving arms (paper, r1): development preview; M1 cannot be supported; queue order

Stage 3 arms, BS, plain k-means K=30, s=0.1 and s=1, replicates paper and r1 (`eval.json`,
`mechanism.json`). Development set; gap to DH in % of abs(U_DH), B in m. The registered K=30 numbers
are the test-set ones that `when` computes once r2 is in. While checking the file layout, the
test-set values of one arm (paper, s=0.1) were printed; no rule uses them before `when`.

| arm | paper | r1 |
|---|---|---|
| fixed K=30 | -17.79% | -19.63% |
| moving s=0.1 | +0.10% (B = 44.7 m) | +0.29% (B = 49.8 m) |
| moving s=0.1, snapped | -1.80% (B = 40.0 m, 89% kept) | -0.33% (B = 48.3 m, 97% kept) |
| moving s=1 | -0.50% (B = 43.2 m) | +0.17% (B = 49.5 m) |
| moving s=1, snapped | -25.3% | -39.3% |
| fixed random K=30 | -0.60% | -1.61% |
| fixed K=50 | -1.40% | -2.35% |
| fixed K=100 (Stage 0 fit) | -0.22% | -0.05% |

Descriptive (n = 2):
- **Help at K=30.** Movement closes the whole 18-20% gap. The moving arm ends 0.32 and 0.34 points
  ahead of fixed K=100, and 0.70 and 1.90 points (1.8 and 4.8 m) ahead of fixed random K=30.
  Snapped, it is 1.20 points behind and 1.28 points ahead of fixed random K=30.
- **Snapping cost does not scale with B.** In m, snapping costs 4.8 and 1.6 m at K=30, and 4.8 and
  1.8 m at K=50. Retention is low at K=50 because B there is small (3.8 and 6.6 m), not because
  snapping costs more.
- **2x2 (K x s, 08:58).** At both K, s=1 and s=0.1 give nearly the same raw B (K=30: 43.2 vs 44.7 m
  and 49.5 vs 49.8 m; K=50: 2.1 vs 3.8 m and 6.2 vs 6.6 m), and snapping fails at s=1. The step
  choice does not depend on K here.

Mechanism (`diagnose-arm`):
- **M1 cannot be supported.** It must hold in all three replicates at both K=10 and K=30. At K=30 it
  fails in paper and r1: movement spreads the bank, median spacing 0.73 to 0.88 (x1.20) and 0.72 to
  0.95 (x1.32), as at K=50. The K=10 arms and K=30 r2 still run and are reported.
- **M2 holds so far at K=30** (2 of 2): max |action| 0.97 vs 0.89 (paper), 1.07 vs 0.77 (r1). It is
  decided with the K=10 arms and r2, as registered. The moving labels stay at most about 1.1,
  against 2.7-4.5 in fixed K=50 and K=100 and 2.9-3.8 in fixed random K=30. So the moving bank does
  not reach DH with close pairs of large opposite actions (the 01:55 "dipoles").
- **Where prototypes move** (plan, Stage 3 readout; definitions of 01:15). In all 8 moving arms (K=30
  and K=50, both s, paper and r1), the median local-radius percentile rises from 0.39-0.41 to
  0.98-1.00, and 92-100% of prototypes move to a larger radius: the moved prototypes sit at the
  sparse fringe of the DH-visited states. The sensitivity percentile barely changes at s=0.1
  (0.38-0.47 to 0.41-0.49). Movement goes outward, toward low-density states, not toward
  high-sensitivity states. State quantization error triples (K=30: 0.14 to 0.41).
- **Open-loop fit to DH** (R^2 on DH-visited states): fixed K=30 0.64 and 0.62; moving s=0.1 0.99 and
  0.98; fixed K=100 0.99 and 0.985.
- **Label self-consistency (09:05)**, moving minus twin: K=30 -0.08 (2.09 vs 2.17) and +0.46 (1.51
  vs 1.05); K=50 -0.42 (1.48 vs 1.90) and -0.67 (1.69 vs 2.36). Context, not registered:
  - fixed K=100, which hedges like the moving arms, is at 7.5 and 7.8;
  - fixed random K=30 is at 4.5 and 8.1;
  - fixed K=10 is at 0.14 and 0.23: its isolated prototypes give local labels but a static hedge;
  - labels outside the range of DH trades: moving s=0.1 3-13%, fixed K=50 22-28%, fixed K=100
    44-46%.
- **A reading** (exploratory, not a test). With a fixed-width softmax kernel, the log-weight of
  prototype k at x is 2 x.p_k - |p_k|^2 + const, so the transition between two prototypes steepens
  in proportion to their distance. Spread-out prototypes can produce the rebalancing slope with
  moderate labels; close pairs need large opposite labels. The likely geometry: k-means medoids sit
  in the dense core, on the surface where the position equals DH's target, and movement pushes them
  off it, toward the fringe, along the direction the rebalancing trade depends on. Not yet checked;
  a readout decomposing the displacement along that direction would test it.

Consequences (no registered rule changes):
- **Stage 4 design.** Whether to add BS K=30 (fixed and moving k-means) to Stage 4 is decided at
  Gate 2, before any Stage 4 fit, from the K=30 development results of all three replicates. The
  K=30 r2 moving arm and the W4 BS arms move ahead of the other Stage 3 arms, so that this
  information exists by then.
- **Queue order** (scheduling only; nothing added or removed; backup next to `jobs.txt`):
  1. Gate 1 SV: r1 K=100, then r2 K=50 and K=100, now ahead of BS r3.
  2. The two evaluations of the Stage 0 K=100 fits (r3, r4): minutes each, the efficiency
     comparator at Gate 2.
  3. BS primary r3 and r4.
  4. K=30 r2 moving, W4 BS, random K=50 fixed.
  5. Moving K=10 x3.
  6. The rest unchanged.

  Gate 1 SV is now expected around midday on 15 November.

## 2026-11-14 14:20 - mechanism prediction M3 (movement sorts prototypes by trade along the holding), registered before its test arms exist

Exploratory check on the saved prototypes (no new fits). BS plain k-means, replicates paper and r1.
The statistic is the rank correlation, over prototypes, between the action label and the
prototype's holding coordinate (the "delta" feature, the current position):

| | K=30 paper | K=30 r1 | K=50 paper | K=50 r1 |
|---|---|---|---|---|
| fixed twin (its labels, the bank's positions) | -0.04 | -0.01 | -0.04 | -0.07 |
| moving s=0.1: trained labels at the initial positions | -0.08 | -0.08 | -0.08 | -0.11 |
| moving s=0.1: trained labels at the trained positions | -0.30 | -0.34 | -0.29 | -0.32 |

At s=1 the trained-position values are -0.30, -0.29, -0.19 and -0.18. The fixed twins' weights
hold the label parameters before the monotone softclip, which leaves the rank correlation unchanged.
Also at s=0.1:
- 70-78% of prototypes end farther from the bank's centroid;
- the bank's SD grows in all three features (K=30 paper: holding 1.07 to 1.34, price 1.22 to 1.38,
  time 0.93 to 1.05).

Reading:
- Movement sorts prototypes by their trade along the holding: those that sell move to larger
  holdings, those that buy to smaller ones.
- That is the covariance between labels and positions that the plain kernel's slope needs (01:55:
  the slope is 2 Cov_w(a, p)), built by moving the prototypes rather than by large labels.
- The fixed k-means banks have none of it.

Registered now:
- **M3:** in a moving arm, the rank correlation between the labels and the trained positions' holding
  coordinate is below that of its fixed twin. In SV it is computed per instrument (trade in
  instrument i against holding i) and averaged over the two instruments.
- **BS test:** the BS plain k-means moving arms at s = 0.1 that have no result yet at this entry:
  K=10 (paper, r1, r2), K=30 (r2) and K=50 (r2, r3, r4). Supported if M3 holds in at least 6 of
  these 7. If each arm were a coin flip, the chance of that would be 6.3%.
- **SV test:** all SV plain k-means moving arms at s = 0.1 at K=50 and K=100, the two SV sizes with a
  fixed-bank deficit (01:10). Supported if M3 fails in at most one of them.
- **Reported, not tested:**
  - the four BS arms above that motivated M3;
  - BS K=100, random-placement and MLP moving arms;
  - SV K=250 and K=500.
- **Code:**
  - `diagnose-arm` records `label_position_spearman` (labels against the arm's own positions) for
    every arm, and `label_position_spearman_at_initial_positions` for moving arms;
  - `when` reports M3 per arm and the registered counts;
  - readouts already written are re-run with `--force` in one queue job; the previous file is kept as
    `mechanism_prev-<time>.json`.

## 2026-11-14 14:28 - Stage 4 code written (implementation only; no Stage 4 job queued)

- **Replicates c1-c8:**
  - training-data seeds 1201-1208 and TensorFlow seeds 2201-2208 (r1-r4 use 1101-1104 and
    2101-2104);
  - each has its own vanilla DH agent, trained by the Stage 0 command (`repro.cmd_train`, unchanged:
    the notebooks' DH configuration, 800 epochs) through `v15.py train-dh`, into
    `.deephedging_real_runs/v15/confirm_dh/<world>/<rep>/dh`.
- **Banks:** k-means at K* and 2K* from that agent's visited states, as in Stage 1. No Stage 0 bank or
  fit is used for c1-c8.
- **Arms (plan):** fixed plain K*, moving plain K* at s = 0.1, fixed plain 2K* and fixed MLP K*; DH is
  evaluated with each. `v15.py jobs --stage 4 --kstar ... --step 0.1` writes 96 lines: 16 DH fits, 16
  bank jobs and 64 arm fits.
- **Evaluation:** the Stage 4 test seeds only (BS 20261131, SV 20261132, 100,000 paths; fixed at
  2026-11-13 11:15), raw and snapped.
- **Analysis:** `v15.py gate2 --set confirm`, which is the Gate 2 code unchanged, run on c1-c8; its
  rule for 8 replicates needs at least 6 positive. If K=30 arms are added at Gate 2, their analysis
  is fixed then, together with that decision.
- **Isolation:** c1-c8 enter `repro.REPLICATES` only inside a process run with `--rep c<i>`, so no
  development command (jobs, gate2 on dev or test, when, summarize) sees them. The development
  replicates' paths, seeds and evaluation sets are unchanged; the Stage 2b and 3 arm lines generated
  now match the queue exactly.
- **Smoke test:** the whole path (300 paths, 2 epochs, scratch root) is queued after the readout
  re-runs.
- **No early start for the c1-c8 DH fits.** They depend on no development result, but they would be
  wasted (about 70 slot-hours) if Gate 2 stops the confirmation, and starting them early only
  reorders the work without shortening it.

**Remaining compute** at the current load (BS fits 5-7 h, SV likely 1.3-2 times that): about 1,500
slot-hours for Stages 2b, 3 and 4. That is about 16 days at 4 processes if the load stays.

## 2026-11-14 17:43 - BS r2 K=50: Gate 2 preview at n=3 (development set); first registered M3 arm; Stage 4 smoke test passed

The r2 moving K=50 arm (Stage 2b, s=0.1) and its readout are done. `gate2 --set dev --kstar bs:50`
was run with its output sent to the scratchpad, not to `summary/`. Gap to DH in % of abs(U_DH),
development set; B in m = 0.000233:

| BS, K=50 | paper | r1 | r2 |
|---|---|---|---|
| fixed K=50 (twin) | -1.40% | -2.35% | -2.18% |
| moving s=0.1 | +0.10% (B = 3.8 m) | +0.30% (B = 6.6 m) | +0.09% (B = 5.7 m) |
| moving, snapped | -1.80% (B = -1.0 m) | -0.42% (B = 4.8 m) | -1.87% (B = 0.8 m) |
| snapping cost | 4.8 m | 1.8 m | 4.9 m |

- **Gate 2 criteria at n=3.**
  - The primary criterion is met: mean B is 5.35 m, against max(m, 0.25G) = 1.24 m; the lower 90% bound is 3.75 m; and B is positive in 3 of 3.
  - Snapping fails: the snapped mean is 1.53 m, so retention is 0.29 (< 0.5).
- **What this implies (not a decision).** For retention to reach 0.5 at n=5, r3 and r4 would need
  snapping costs below about 1 m each, assuming B like the first three. The three costs so far are
  1.8-4.9 m. So BS at K* = 50 will probably fail the snapping criterion, and Gate 2 will probably
  rest on SV. Gate 2 waits for n=5 in both worlds.
- **Efficiency (raw):** moving K=50 is +0.76 m above fixed K=100 (lower bound +0.60 m, 3 of 3).
- **Snapping cost does not depend on K:** 4.8 and 1.6 m at K=30, 4.8, 1.8 and 4.9 m at K=50. B is
  what differs: about 47 m at K=30, about 5 m at K=50.

Mechanism, r2 K=50 (`diagnose-arm`), same pattern as paper and r1:
- **Geometry:**
  - median spacing 0.58 to 0.69 (x1.19);
  - median radius percentile 0.40 to 0.99, with 98% of prototypes moving outward;
  - sensitivity percentile 0.45 to 0.36.
- **Fit and labels, twin vs moving:**
  - open-loop R^2 vs DH: 0.934 vs 0.993;
  - max |action|: 4.44 vs 1.32;
  - labels outside the range of DH trades: 26% vs 16%;
  - label self-consistency: 1.97 vs 1.95.
- **M3, first registered arm (K=50, r2): holds.** Label-holding rank correlation: -0.304 moving,
  -0.070 twin. That is 1 of the 7 registered BS arms, with 0 failures. Paper and r1 at K=30 and
  K=50 (not registered): 4 of 4.
- **M1 and M2 at K=50** are reported, not tested (01:55): spacing grows in 3 of 3 and max |action|
  falls in 3 of 3.

**Stage 4 smoke test passed** (`smoke-confirm-c1`; scratch root, 300 paths, 2 epochs). All of these
ran:
- train-dh;
- k-means and random extraction;
- fixed and moving training;
- evaluation on the Stage 4 test seed (20261131), with the snapped readout;
- `gate2 --set confirm_smoke`.

The DH metadata records world seed 1201 and TF seed 2201. Apart from the queue log, nothing was
written under the real results tree. Its numbers are meaningless at this size.

**Compute.** Fits got faster as the other load fell (about 285, against 360):
- BS r2 K=50 moving took 3 h 13 min;
- SV paper and r1 K=50 fixed took 3 h 14-19 min.

Gate 1 SV now waits only on r2 K=50 and r1/r2 K=100, which are running. It is likely tonight
(about 21:00-23:00), not tomorrow midday.

## 2026-11-14 17:43 - Stage 4: rule for the BS K=30 block, fixed before the K=30 r2 moving arm has started

The 14:16 entry left to Gate 2 whether BS K=30 enters Stage 4. The rule is fixed now. At this point:
- K=30 moving arms exist for paper and r1 only (14:16 table);
- the r2 K=30 moving arm is queued and has not started;
- no Stage 4 fit exists.

- **Inclusion rule.** The K=30 block enters Stage 4 if the moving plain k-means K=30 arm (s=0.1)
  meets the Gate 2 criteria against its fixed twin, on the development set, replicates paper, r1
  and r2:
  - mean B >= max(m, 0.25G);
  - one-sided 90% lower bound of B > 0;
  - B positive in 3 of 3 (the gate2 rule for n=3);
  - snapped retention >= 0.5.
  It is read from `gate2_pass` (BS) of `v15.py gate2 --set dev --kstar bs:30 --step 0.1 --compare
  kmeans:100,random:30,kmeans:50 --tag _k30`.
- **Block, per replicate c1-c8:** fixed k-means K=30 (twin), moving k-means K=30 (s=0.1), fixed
  random K=30. Banks come from that replicate's DH agent. The random draw follows the existing seed
  rule, with replicate index 10+i.
- **When Stage 4 runs:**
  - **Gate 2 passes:** the plan's arms in both worlds at K*, plus the block if it qualifies
    (`jobs --stage 4 --block30 add`). That is 24 more BS fits, 104 fits in all.
  - **Gate 2 fails at K* in both worlds but the block qualifies:** Stage 4 runs in BS only, with
    DH, the block and fixed k-means K=100 (`--block30 only`). That is 8 DH fits and 32 arm fits.
    - This adds to the plan, whose Gate 2 gates confirmation at K* only.
    - Reason: K=30 was added on 13 November (22:45) because it had the most room for movement,
      and an exploratory condition needs fresh replicates before it can be claimed.
  - **Neither:** no Stage 4. Stages 1-3 are reported as development and test-set results.
- **Stage 4 analysis of the block** (c1-c8, Stage 4 test seed): `v15.py gate2 --set confirm --kstar
  bs:30 --step 0.1 --compare kmeans:100,random:30,kmeans:50 --tag _k30`.
  - **Primary:** the Gate 2 criteria with the 8-replicate rule (at least 6 of 8 positive), and
    snapped retention >= 0.5.
  - **Efficiency:** moving K=30 minus fixed k-means K=100, and minus fixed K=50 where it exists. Raw
    and snapped, paired by replicate. Non-inferior if the one-sided 90% lower bound > -m.
  - **Placement:** moving K=30 minus fixed random K=30, raw and snapped. Superior if the lower bound
    > 0; non-inferior if > -m.
  - m is 0.4% of abs(U_DH) on the Stage 4 test set. Everything is reported whatever the outcome.
- **Unchanged:** Gate 2, the K* analysis, s = 0.1, and every registered test (W1-W4, M1-M3).

**Code (`v15.py`):**
- `gate2 --compare` adds these comparators to the plain record;
- `--tag` names the output file;
- `jobs --stage 4 --block30 add|only` writes the block.

**Checks:**
- The default Stage 4 lines are unchanged (identical to the 14:28 preview).
- On the existing K=30 development data (paper, r1), `--compare` reproduces the efficiency numbers
  of `when`.

## 2026-11-14 17:45 - queue order: Gate 1 SV random check first, then the remaining Gate 2 inputs

Scheduling only. Nothing is added or removed; the backup is `jobs.txt.bak-20261114-174500`.

- **Why the SV random fits move up.** The 13:05 rule (13 November) checks random placement before
  Stage 2b is queued. For SV that needs fixed plain random K=100 (paper, r1, r2). Those 3 fits were
  behind 15 BS fits, about 12 h of queue. SV is the critical path to Gate 2: Gate 1, then the random
  check, then about 20 Stage 2b fits.
- **New order of the pending fits:**
  1. SV fixed random K=100 x3 (Gate 1 SV random check).
  2. BS primary r3 and r4 (K=50 fixed and moving). The r3/r4 K=100 evaluations had already started
     (minutes each).
  3. BS K=30 r2 moving (read by the 17:43 rule).
  4. BS MLP K=50, fixed x5 and moving x5. Gate 2 passes on either layer, and the fixed MLP arms are
     the transparency comparator.
  5. BS seed nulls x5.
  6. Unchanged after that:
     - W4 BS;
     - fixed random K=50;
     - moving K=10;
     - SV random K=100 moving;
     - SV K=250/500;
     - the rest of Stage 3;
     - SV MLP.
- **Stage 2b SV** is queued once Gate 1 SV and its random check are done. It goes ahead of item 6.
- **Estimate:**
  - Gate 1 SV, k-means part: tonight.
  - Random check: about 01:00-03:00.
  - Gate 2 (about 45 fits on 4 slots): around the morning of 16 November, at the current load.

## 2026-11-14 17:47 - displacement by feature axis (exploratory readout; checks the 14:16 "reading")

From `prototypes.npz`, standardized features, all 9 BS moving arms that exist (K=30 and K=50; s=0.1
and s=1). Computed after the fact; nothing is registered or changed.

| arm | share of squared displacement (holding / price / time) | rho(label, holding displacement) | rho(label, holding), initial to trained |
|---|---|---|---|
| paper K=30 s=0.1 | 0.36 / 0.41 / 0.23 | -0.61 | -0.08 to -0.30 |
| r1 K=30 s=0.1 | 0.39 / 0.36 / 0.25 | -0.64 | -0.08 to -0.34 |
| paper K=50 s=0.1 | 0.40 / 0.42 / 0.19 | -0.64 | -0.08 to -0.29 |
| r1 K=50 s=0.1 | 0.33 / 0.40 / 0.27 | -0.64 | -0.11 to -0.32 |
| r2 K=50 s=0.1 | 0.38 / 0.35 / 0.27 | -0.61 | -0.09 to -0.30 |
| s=1, four arms (K=30 and K=50, paper and r1) | 0.26-0.31 / 0.33-0.40 / 0.29-0.38 | -0.30 to -0.48 | +0.04 to +0.18, then -0.18 to -0.30 |

- **"Movement goes along the holding" is not supported.** The holding takes 33-40% of the squared
  displacement at s=0.1, about the same as the price (35-42%). Prototypes move outward in price and
  holding together, which fits the radius result of 14:16. The holding magnitude grows for 53-70% of
  prototypes.
- **The holding component is sorted by label.** Buy-labelled prototypes move to lower holdings
  (under-hedged states) and sell-labelled ones to higher holdings (over-hedged states):
  - rho is -0.61 to -0.64 in all 5 arms at s=0.1;
  - it is weaker at s=1.
  This is how M3's label-holding ordering arises. The ordering at the initial positions is weak
  (-0.08 to -0.11).
- **Revised reading (exploratory).** Movement turns the k-means bank, which is placed by density,
  into a bank where each prototype sits on the side of the DH target holding that matches its trade.
  A fixed-width kernel can then produce the rebalancing slope with moderate labels. A direct test
  would need DH's target holding at each state; it is not run.

## 2026-11-14 17:49 - when Stage 2b SV is queued relative to the SV random check (scheduling rule)

Fixed before any SV random-placement fit has finished. The SV random K=100 fixed fits started at
17:46 (paper); r1 and r2 follow as slots free up, so all three are expected by about 01:00.

- **Queueing.** Stage 2b SV is queued as soon as two conditions hold:
  - Gate 1 SV has given K*_SV;
  - in every replicate available at that moment (at least one), the paired development-set
    difference (random minus k-means, fixed plain K=100) lies outside +-m.
  This follows the BS precedent: at 01:45 the BS check rested on one replicate, and Stage 2b BS was
  queued before r2's random fit existed.
- **The full check is still applied as written,** on all three replicates once they finish, with
  `scratchpad/random_check.py sv 100` (the 13:05 definition). If the mean of the three lies within
  +-m:
  - every SV movement arm not yet started is removed from the queue;
  - the SV movement path is reported as stopped;
  - SV results already run are reported as they are.
- **Order of the Stage 2b SV lines:**
  1. banks (r3 and r4 first);
  2. the SV primary: fixed plain K* r3/r4, moving plain K* x5, fixed plain 2K* r3/r4;
  3. MLP: fixed MLP K* x5 (the three Stage 1 fits move up), then moving MLP K* x5;
  4. seed nulls x5.
  All of this goes after the BS r3/r4 primary and the K=30 r2 arm, and ahead of the BS MLP K=50 arms
  and nulls. Stage 3 SV goes after all Gate 2 inputs.

## 2026-11-14 20:36 - Gate 1 SV: K*_SV = 50

The last three SV plain k-means fits finished:
- r2 K=50 at 20:12;
- r1 K=100 at 20:31;
- r2 K=100 at 20:34.

`v15.py summarize --set dev` (the files it overwrites were backed up as `*_prev-20261114-203613`).
Development set, plain layer, fixed k-means, gap to DH in % of abs(U_DH):

| SV | paper | r1 | r2 | mean [90% CI] |
|---|---|---|---|---|
| K=50 | -4.04% | -3.84% | -5.07% | -4.32% [-5.43, -3.20] |
| K=100 | -4.27% | -5.50% | -4.62% | -4.80% [-5.86, -3.73] |

- **K*_SV = 50** (2K* = 100). K=50 is the smallest K with a gap between 1% and 10%, so K=250 and
  K=500 cannot change the choice. The no-room condition does not hold.
- **Doubling the k-means bank does not help in SV:**
  - fixed K=100 is 0.48 points worse than K=50 (2 of 3 replicates worse);
  - in the pre-training diagnostics, distillation R^2 is 0.60-0.66 at K=50 and 0.66-0.69 at
    K=100;
  - the distilled dev gap is -7.8% to -9.5% at K=50 and -6.1% to -7.4% at K=100. K=250 is at -1.7%
    to -2.2% and K=500 at -0.4% to +0.05%.
  So the efficiency comparator at K* (fixed 2K* = 100) is no stronger than the twin in SV. It is
  reported as registered.
- **Random K=100** (distilled dev gap -0.35% to -1.07%, R^2 0.85-0.91) again distills far better
  than k-means at the same size, as at 01:10. The trained random fits are running: paper since
  17:46, r1 since 20:12, r2 since 20:31.
- **Next (17:49 rule):** Stage 2b SV at K* = 50 is queued once the paper random fit is in and its
  paired difference lies outside +-m. The full three-replicate check follows.

## 2026-11-14 20:38 - Stage 4 SV: rule for adding fixed K=500 (the paper's SV size) as the efficiency comparator

Fixed before any SV moving arm has started (none is queued yet) and before any SV random fit has
finished.

- **Why.** The plan's help question includes "the paper's standard with fewer prototypes" (section
  2). Its efficiency comparator is fixed plain 2K*, which in BS is the paper's K=100. In SV, 2K* is
  100, and Gate 1 (20:36) shows fixed K=100 is no better than K=50. So in SV the registered
  efficiency criterion is a weak bar, and the paper's own SV size is K=500.
- **Inclusion rule.** If Stage 4 runs in SV (Gate 2 passes), fixed plain k-means K=500 is added at
  c1-c8 when one condition holds: on the development set at Gate 2, the mean gap of the moving plain
  k-means K=50 arms (s=0.1; paper and r1-r4) is no worse than -1% of abs(U_DH). Below that, moving
  K=50 cannot plausibly reach the paper's standard, and the 8 fits would be wasted.
- **Arms and analysis.**
  - 8 fixed plain k-means K=500 fits, banks from each replicate's DH agent (`jobs --stage 4 ...
    --sv-k500`).
  - Analysis: `v15.py gate2 --set confirm --kstar sv:50 --step 0.1 --compare kmeans:500 --tag
    _sv500`. That is moving K=50 minus fixed K=500, raw and snapped, paired by replicate;
    non-inferior if the one-sided 90% lower bound > -m.
  - Reported whatever the outcome. The registered efficiency criterion against 2K* is unchanged.
- **Development counterpart (reported, not a rule):** the `when` efficiency table already compares
  moving K* with every fixed K' >= K, including the Stage 1 fixed K=250 and K=500 fits (paper, r1,
  r2; test set).

Code: `jobs --stage 4 --sv-k500`. Without the flag, the Stage 4 lines are unchanged, both for the
default and for `--block30 add`.

## 2026-11-14 21:06 - SV random check (paper): outside +-m; Stage 2b SV and Stage 3 SV queued (K* = 50)

`scratchpad/random_check.py sv 100`, development set, fixed plain K=100:

| SV, paper | random | k-means | random minus k-means |
|---|---|---|---|
| gap to DH | -3.19% | -4.27% | +0.00098 = +2.7 m (m = 0.00036) |

- **The 17:49 condition holds.** The one replicate available lies outside +-m, so Stage 2b SV is
  queued now. r1 and r2 finish around 23:15-23:35, and the full check is applied then as written.
- **The placement effect is much smaller in SV than in BS:** 2.7 m here, against 43-45 m at BS
  K=30. The trained random bank (-3.19%) also falls well short of its own distilled policy (-0.75%,
  01:10). The distilled labels are a feasible point for training, so 800 epochs of Adam from the
  N(0, 0.05^2) start do not reach them.
  - Every arm so far, fixed or moving, BS or SV, has its best checkpoint at epoch 654-799 (mostly
    after 740). The budget therefore limits every arm in a similar way.
  - Noted only. The epoch budget stays as planned, and the comparisons are at equal budget.
- **Queued** (`scratchpad/build_sv_queue.py 50 --apply`): Stage 2b SV (`post_pilot_jobs.py 0.1 sv2b
  50`) and Stage 3 SV (`sv3 50`) with their `diagnose-arm` readouts; 93 lines, 225 to 318.
  - Order as fixed at 17:49, with two scheduling adjustments:
    - the five SV bank jobs (about 25 min each) go first, so that the r3/r4 arms are not held back
      behind 3-hour fits;
    - the three Stage 1 SV fixed K=500 fits (dev counterpart of 20:38) follow the Gate 2 inputs.
  - Stage 3 SV (moving K=100, 250, 500, plain and MLP, and fresh MLP K=500 twins) goes after the
    Stage 1 SV K=500 group.
  - Backups:
    - `jobs.txt.bak-20261114-210513-preinsert-reconstructed`: the insertion backup was overwritten
      by the reorder's, which carried the same second-resolution name. It is rebuilt exactly by
      removing the 93 inserted lines, and has the same line multiset as the 17:45 backup.
    - `-210513-postinsert`;
    - `-210601-901211`.
    - The helpers now use microsecond names.
- **Gate 2 inputs still to run:**
  - BS: r3/r4 K=50, MLP K=50 x10, nulls x5;
  - SV: fixed K=50 and K=100 r3/r4, moving K=50 x5, MLP K=50 fixed x5 and moving x5, nulls x5.
  That is about 44 fits, so Gate 2 is around the morning of 16 November at the current load.

## 2026-11-15 00:03 - SV random check (n=3): continue; fixed random K* comparator for SV (development) and Stage 4

**SV random check, all three replicates** (`scratchpad/random_check.py sv 100`, the 13:05 definition;
development set, fixed plain K=100):

| SV | random | k-means | random minus k-means |
|---|---|---|---|
| paper | -3.19% | -4.27% | +0.00098 = +2.7 m |
| r1 | -2.89% | -5.50% | +0.00236 = +6.5 m |
| r2 | -0.07% | -4.62% | +0.00413 = +11.4 m |
| mean | | | +0.00249 = **+6.9 m** (m = 0.00036) |

- The mean lies outside +-m, so the 17:49 rule removes nothing and every SV movement arm stays
  queued. Gate 1's random-placement check passes in both worlds (BS K=30, about 44 m; SV K=100,
  6.9 m).
- In r2, fixed random K=100 is within 0.1% of DH. The spread across replicates is wide (2.7 to
  11.4 m).

**The SV comparator that the 09:05 entry left open** ("otherwise it is decided when K*_SV is known").
It should have been settled at 20:36, when K*_SV = 50 was known. It is settled now. At this point:
- no SV random K=50 bank, diagnostic or fit exists;
- no SV moving arm of any kind has started;
- BS random K=50 banks and their pre-training diagnostics have existed since 14 November
  (`banks3-bs-*`). Distilled development gap: random -0.05% to -1.19%, k-means K=50 -0.76% to
  -1.85%. No BS random K=50 fit has started;
- no Stage 4 fit exists.

Rules, fixed now:

- **A. Development, SV.** Fixed plain random K=50, replicates paper, r1, r2.
  - 3 fits. The bank draw follows the existing seed rule (50,000 + 1000 x world + 100 x replicate
    index + K).
  - Reported as for BS (09:05): moving k-means K=50 minus fixed random K=50, raw and snapped,
    paired by replicate. Non-inferior if the one-sided 90% lower bound > -m. Test set, with the
    development set alongside.
  - The `when` efficiency table already pairs each moving k-means arm with the fixed random arm of
    the same K, so no analysis code changes.
  - Exploratory, alongside: moving K=50 minus the existing fixed random K=100.
- **B. Stage 4.** Every world that enters Stage 4 at K* gets fixed plain random K* at c1-c8: 8 fits
  per world, banks from each replicate's DH agent, random draw with replicate index 10+i.
  - It is added whatever the development comparison shows. It is fixed now so that the development
    result of moving K* against random K* cannot decide whether that comparison is confirmed.
  - Why: Stage 1 shows that k-means medoids are a weak static choice (above). So a gain of moving
    over fixed k-means could be a placement effect that another static choice of K* real states
    also gets, and the confirmation stage should settle that on fresh replicates.
  - Analysis: `v15.py gate2 --set confirm --kstar bs:50,sv:50 --step 0.1 --compare random:50 --tag
    _rand`. That is moving K* minus fixed random K*, raw and snapped, paired by replicate. Superior
    if the one-sided 90% lower bound > 0; non-inferior if > -m.
  - Reading:
    - superior: movement does better than another static choice of K* real states;
    - non-inferior only: movement matches the better static choice;
    - neither: at K*, the gain over k-means is a placement effect that a random draw of real states
      also gets.
  - The primary criterion (moving against fixed k-means K*), Gate 2 and every registered test
    (W1-W4, M1-M3) are unchanged.
  - `--block30 only` has no K* arms, so B does not apply there. With `--block30 add`, BS has both
    random K=30 (block) and random K=50.
  - Size: 16 more fits if both worlds enter Stage 4. With every flag (`--block30 add --sv-k500
    --random-kstar`), Stage 4 is 112 arm fits plus 16 DH fits.
  - Stage 4 command at Gate 2: `jobs --stage 4 --kstar bs:50,sv:50 --step 0.1 --random-kstar`,
    plus `--block30 add|only` and `--sv-k500` per their rules.

**Code (`v15.py`).** `jobs --stage 4 --random-kstar`.
- The patch was applied to a copy, compiled, and swapped in atomically, so no job could import a
  half-edited file. Backup: `scratchpad/v15.py.bak-20261115-000149-064857`.
- Checks:
  - The lines of `jobs --stage 4` are byte-identical to the saved previews for the default,
    `--block30 add`, `--block30 only` and `--block30 add --sv-k500`.
  - `--block30 only --random-kstar` equals `--block30 only`.
  - At `bs:50,sv:50`, the flag changes only the bank line (adds `extract --placement random --ks
    50`, merged with K=30 when the block is on) and adds one arm per replicate and world.

**Queue.** 9 lines, 318 to 327 (`scratchpad/spec_insert_sv_rand50.py`):
- `banks3-sv-{paper,r1,r2}` (extract and diagnose random K=50) and the three fixed arms go after
  `arm-bs-r2-plain-random-k50-fix`, next to the BS random K=50 arms. These are not Gate 2 inputs.
- Their `diagnose-arm` readouts go in the readout block.

## 2026-11-15 00:14 - snap-and-refit arm (exploratory; motivated by the K=50 snapping result); Stage 4 rule

Registered before any snap bank or snap fit exists. What motivated it was seen first. Development
set, % of abs(U_DH), with snapping as in `evaluate` (nearest DH-visited state, actions unchanged):

| BS | fixed k-means | moving (raw) | moving, snapped | fixed random K=30 |
|---|---|---|---|---|
| K=30 (paper, r1) | -17.8 / -19.6 | +0.1 / +0.3 | -1.8 / -0.3 | -0.6 / -1.6 |
| K=50 (paper, r1, r2) | -1.4 / -2.4 / -2.2 | +0.1 / +0.3 / +0.1 | -1.8 / -0.4 / -1.9 | (not yet run) |

- **Pattern.** Raw movement reaches the DH level at both K. The snapped readout lands near the level
  of a fixed random real-state bank. At K=50 that is little better than the fixed twin (retention
  0.29, 17:43).
- **Two explanations.** The snapped readout keeps actions that were trained for the unsnapped
  positions. So either:
  - the moved positions are worth something only off the visited set; or
  - they are good real states and the actions just do not transfer.
- **The new arm separates the two, and the result is a standard ProtoHedge model**: real-state
  prototypes, the paper's layer and inference, nothing moving at deployment.

**Arm (`--placement snap`).**
- Bank: the snapped readout's positions for the s=0.1 moving plain k-means K arm of the same
  replicate. It is built by `v15.py extract-snap`, which refuses unless the unique count and median
  distance match the evaluated readout. Duplicates are kept and the unique count is recorded.
- Then a fixed plain arm, trained like every fixed arm: standard initialization (the same V15 init
  seed as the k-means twin), 800 epochs, the paper's settings.
- Pre-training diagnostics of the snap bank: `diagnose --placement snap`.
- A snap-refit model costs two fits (moving, then refit). Every comparison reports it as a two-fit
  pipeline.

**Development conditions.** 13 fits, each after its moving arm:
- BS K=50: paper, r1-r4;
- BS K=30: paper, r1, r2;
- SV K=50: paper, r1-r4.

They are queued right after the SV moving K=50 arms, ahead of the remaining MLP and seed-null Gate 2
inputs, so that all of them exist at Gate 2. That moves Gate 2 about 10 hours later. A smoke test of
the code path (`smoke-snap`, scratch root, 2 epochs) runs first, and every snap job depends on it.

**Readouts** (`v15.py snapfit --set dev --step 0.1`; the test set alongside, as in Stage 3). Per world
and K:
- R = U_snap-refit - U_twin, against the fixed k-means twin, paired by replicate;
- refit retention = mean R / mean B;
- `primary_met`: the Gate 2 primary rule applied to R (mean R >= max(m, 0.25G), one-sided 90% lower
  bound > 0, positive in 3 of 3 or 4 of 5);
- snap-refit minus fixed random K, minus every fixed k-means K' > K, and minus the raw moving arm.
  Non-inferior if the lower bound > -m; superior if > 0.

**Unchanged:** Gate 2, the movement claims (raw and snapped readout), s = 0.1, W1-W4, M1-M3, and the
00:03 random K* rule.

**Stage 4 rule, fixed now.** SR(block) = `primary_met` of `snapfit --set dev` for that block (BS K=50,
SV K=50, BS K=30).
- **Stage 4 at K\* runs** if Gate 2 passes in at least one world (unchanged), or if SR holds at K* in
  at least one world.
  - The new route asks for the same thing as Gate 2's snapping criterion, real-state prototypes, met
    by refitting the labels instead of by the snapped readout.
  - Either way Stage 4 runs at K* in both worlds, with the plan's arms and fixed random K* (00:03).
- **The snap-refit arm is added at c1-c8** (`jobs --stage 4 --snap ...`) to every block that runs in
  Stage 4 and whose SR holds. It is built from that confirmation replicate's own moving arm.
- **The K=30 block's inclusion is unchanged** (17:43). It gets the snap arm if SR(BS K=30) holds;
  under `--block30 only` that is the only snap block.
- **The SV K=500 rule (20:38) applies whenever Stage 4 runs in SV**, by either route. Its condition is
  unchanged: the moving K=50 development gap is no worse than -1%.
- **Stage 4 analysis:** `v15.py snapfit --set confirm --step 0.1`.
  - Primary: `primary_met` with the 6-of-8 rule.
  - Also reported: refit retention, and comparisons against random K*, fixed 2K* and K=500 where
    run.
  - Reported whatever the outcome.
- `scratchpad/gate2_decide.py` applies these rules together with Gate 2, the K=30 block, the K=500
  rule and the random K* rule. It refuses until every input exists.

**Code (`v15.py`):** `extract-snap`, `--placement snap`, `snapfit`, `jobs --stage 4 --snap`.
- Applied as a compiled copy swapped in atomically. Backup:
  `scratchpad/v15.py.bak-20261115-001354-764102`.
- Checks:
  - every earlier `jobs --stage 4` flag combination gives byte-identical lines;
  - `--snap` adds only `snapbank4-*` and `arm-*-plain-snap-*` lines, for blocks that run;
  - under `--block30 only`, `--snap bs:50,bs:30` yields K=30 snap lines only.

## 2026-11-15 00:21 - snap-and-refit smoke test passed

`smoke-snap` ran from 00:18:22 to 00:20:48: scratch root, BS c1, K=10, 300 paths, 2 epochs. Every
step ran:
- `extract-snap`: 10 prototypes, 10 unique. The median distance to a real state, 0.0026, matches the
  evaluated readout of the moving arm, so the consistency check passed.
- `diagnose --placement snap`;
- `train` and `evaluate` of the fixed snap arm. Its prototypes lie on real states: median distance
  1e-5, which is float32 rounding;
- `diagnose-arm`;
- `snapfit --set confirm_smoke`.

The output values are not informative after 2 epochs (the prototypes barely moved, so R is 0). The
13 development snap jobs, which depend on `smoke-snap`, are now released.

## 2026-11-15 12:01 - snap-and-refit across the K sweep (development, descriptive); registered before any of its moving arms exist

**Seen before this entry** (`snapfit --set dev --step 0.1`, previewed into the scratchpad, not
written to `summary/`). In m; refit retention = mean R / mean B:

| BS | n | R | lower90 | positive | refit retention | snapped retention (actions unchanged) |
|---|---|---|---|---|---|---|
| K=30 | 3 | +47.5 | +44.7 | 3/3 | 1.00 | 0.90 |
| K=50 | 5 | +4.6 | +3.6 | 5/5 | 0.99 | 0.18 |

- Every BS snap-refit arm is within 0.4% of U_DH (3/3 and 5/5). The fixed k-means twins are within
  0.4% in 0/3 and 0/5.
- Each snap-refit arm trains from scratch and ends at its moving arm's validation loss, to the
  third decimal.
- The SV K=50 snap arms are not read. The paper replicate finished at 11:59; r1-r4 are still
  training.
- Also seen: the Gate 2 preview at K* with n=5 in both worlds. BS: B +4.64 m, snapped retention 0.18.
  SV: B +7.36 m, snapped retention -3.40. The MLP and seed-null inputs are still pending.

**Not yet existing:** any moving arm at the K values below. BS K=10 and K=100 moving, and SV K=100,
250 and 500 moving, are all still queued.

**Added: snap-refit arms for every remaining Stage 3 moving plain k-means s=0.1 condition.** 15 fits,
replicates paper, r1, r2:
- BS K=10 and K=100;
- SV K=100, K=250 and K=500.

The arm definition is exactly as at 00:14:
- the bank comes from the snapped readout of that replicate's moving arm (`extract-snap`, with its
  consistency check);
- then a fixed plain arm with the standard initialization;
- the twin is the Stage 3 fixed k-means twin, the fresh refit where one exists.

**Purpose (direction b).** This shows at which K the move-snap-refit pipeline keeps the moving gain.
It also fills the snap-refit column of the gap-versus-K table.

**Readouts.** `v15.py snapfit --set dev --step 0.1`, and `--set test` alongside, as in Stage 3, per
world and K. Both are descriptive: no gate and no Stage 4 rule depends on them.
- R, refit retention, `primary_met` (the Gate 2 primary rule applied to R), and the comparisons of
  00:14.
- **S1:** per world, Spearman rho(K, mean R) over the K values with snap arms (BS 10/30/50/100,
  SV 50/100/250/500). This is the analogue of W1; the expected sign is negative.
- **S2:** the number of conditions where refit retention >= 0.8, among those where the moving arm's
  own B meets the Gate 2 primary rule. No inference at n=3.

**Unchanged:** Gate 2, SR, the 00:14 Stage 4 rule (Stage 4 snap blocks stay at K* and BS K=30),
W1-W4, M1-M3 and s = 0.1.

**Queue.**
- Each `snapbank-{env}-{rep}-k{K}` job goes right after its moving arm, followed by
  `arm-{env}-{rep}-plain-snap-k{K}-fix` (stage 3).
- The `mech-*-plain-snap-*` readouts go after `mech-sv-r4-plain-snap-k50-fix`.
- Spec: `scratchpad/spec_insert_snap_ksweep.py`, applied with `scratchpad/insert_jobs.py`.
- The 367 existing lines stay verbatim; the file grows to 412 lines.
- Stage 4, once applied, still goes in front of every pending arm line, these included.

**Compute.** 15 fits at about 2.3 h each now, plus 15 bank jobs (about a minute each) and 15 readout
jobs.

**Memory.** At SV K=500 the nearest-state search holds a 500 x N distance block. It is the same
computation as the snapped readout in the moving arm's own `evaluate`, which runs first. If that
evaluate shows memory trouble, the chunk size of `nearest_rows` is lowered before the bank job
runs. That would be an implementation change only; results agree up to floating-point rounding.

## 2026-11-16 00:21 - Gate 2 (development set): fails in both worlds; Stage 4 at K* runs through SR (BS)

**Inputs.**
- All 55 decision inputs were complete at 00:17:52, with no failed job.
- One reported-only input is still training: BS r2 fixed random K=30.
- Run: `scratchpad/gate2_decide.py`, official. It wrote `summary/gate2_dev.json`, `gate2_dev_k30.json` and
  `snapfit_dev.json`; earlier files are kept as `*_prev-*`.

**Gate 2 at K\* = 50** (development set; B in m; m = 0.4% of abs(U_DH)):

| world | layer | n | B | lower90 | positive | 0.25G | snapped retention | primary | stop bound |
|---|---|---|---|---|---|---|---|---|---|
| BS | plain | 5 | +4.64 | +3.63 | 5/5 | 1.03 | 0.18 | met | no |
| BS | MLP | 5 | -2.78 | -15.70 | 1/5 | 3.77 | (B < 0) | not met | no |
| SV | plain | 5 | +7.36 | +4.76 | 5/5 | 2.66 | -3.40 | met | no |
| SV | MLP | 5 | -1.68 | -3.51 | 1/5 | 0.73 | (B < 0) | not met | yes |

- **gate2_pass: BS no, SV no.**
  - On the plain layer the primary criterion is met in both worlds, but snapped retention is below
    0.5.
  - On the MLP layer movement does not help at K*.
- **stop_movement_claims: no in either world**, because the plain layer's stop bound is not hit.

**K=30 block** (BS plain; 17:43 rule): **qualifies.**
- n=3; B +47.54 m (lower90 +44.70); 3/3 positive; snapped retention 0.90.
- Raw comparisons:
  - superior to fixed k-means K=100 (+0.75 m) and K=50 (+5.34 m);
  - against fixed random K=30, +3.25 m at n=2: neither superior nor non-inferior.
- Snapped readout: -3.89 m against K=100, +0.70 m against K=50, +0.10 m against random K=30.

**SR** (00:14 rule; snap-refit `primary_met`):

| block | n | R | lower90 | positive | refit retention | SR |
|---|---|---|---|---|---|---|
| BS K=50 | 5 | +4.62 | +3.60 | 5/5 | 0.99 | holds |
| BS K=30 | 3 | +47.45 | +44.69 | 3/3 | 1.00 | holds |
| SV K=50 | 5 | -6.00 | -26.81 | 4/5 | -0.82 | fails |

- **SV R by replicate, in m:** paper +5.06, r1 +3.21, r2 +13.26, r3 +8.30, r4 -59.85.
- **The r4 snap-refit fit:**
  - ends at -27.0% of abs(U_DH);
  - final training loss 0.237, against 0.211-0.218 for every other SV K=50 fit;
  - its validation loss sits at 0.236-0.241 from about epoch 25 to 800.
- **The r4 fixed twin** passes a similar plateau (0.229-0.237 up to epoch 200) and leaves it by epoch
  400.
- **The r4 snap bank is good before training:** its distilled development gap is -0.57% (R^2 0.86),
  second best of the five SV snap banks.
- **Reading, not a rule:** this is a label-optimization failure, not a bad bank. As registered, r4
  counts and SR(SV) fails.

**SV K=500 rule** (20:38): the moving K=50 mean development gap is -1.312% of abs(U_DH), below the
-1% threshold. It fails, so there is no K=500 in Stage 4.

**DECISION: Stage 4 at K\* in both worlds, through the SR route in BS.** Gate 2 fails in both worlds.
- Command: `v15.py jobs --stage 4 --kstar bs:50,sv:50 --step 0.1 --random-kstar --block30 add --snap bs:50,bs:30`.
- 168 lines:
  - 16 DH fits (c1-c8 in each world);
  - 32 bank jobs (16 `banks4-*`, 16 `snapbank4-*`);
  - 120 arm fits.
- Arms per confirmation replicate:
  - BS: fixed k-means K=30, 50 and 100; moving K=30 and 50; fixed random K=30 and 50; snap-refit
    K=30 and 50; fixed MLP K=50.
  - SV: fixed k-means K=50 and 100; moving K=50; fixed random K=50; fixed MLP K=50.
- Applied next with `gate2_decide.py --apply`: the lines go before the first pending arm line.

**Consequences under the registered rules.**
- **Movement claims at K\*** rest on the raw moving models. The snapped readout fails its criterion
  in both worlds and is reported as such.
- **Real-state prototypes at K\*** are carried by snap-refit in BS only (Stage 4 primary: 6 of 8).
  In SV they are not supported at this gate.
- **The MLP layer:** movement does not help at K* in either world. This feeds W2 in Stage 3, which
  is unchanged.

**Stage 4 analysis**, once its arms exist:
- `gate2 --set confirm --kstar bs:50,sv:50 --step 0.1`;
- the same with `--compare random:50 --tag _rand`;
- `gate2 --set confirm --kstar bs:30 --step 0.1 --compare kmeans:100,random:30,kmeans:50 --tag _k30`;
- `snapfit --set confirm --step 0.1`.

## 2026-11-16 00:29 - warm-start snap-and-refit (`snapw`): exploratory, motivated by the SV r4 stall; registered before any snapw fit

**Seen before this entry.** Development set, % of abs(U_DH), all three columns as exact CVaR50 gaps.
The distilled column is the pre-training diagnostic of the snap bank: labels from a least-squares fit
to the DH actions, no hedging-objective training.

| SV K=50 | paper | r1 | r2 | r3 | r4 |
|---|---|---|---|---|---|
| snap bank, distilled labels | -1.07 | -1.74 | -0.46 | -1.55 | -0.57 |
| cold snap-refit (00:14 arm) | -2.01 | -2.57 | +0.23 | -1.90 | -26.98 |
| moving arm (its source) | -1.21 | -2.34 | +0.20 | -1.85 | -1.37 |

- **BS:** cold refits are at or above their bank's distilled labels in all 8 snap fits (K=50: +0.08
  to +0.35 against +0.01 to +0.07).
- **SV:** the cold refits, and even the moving arms, end below the snap bank's own distilled labels
  in 4 of 5 replicates. r4 is the stall described at 00:21.
- **Reading, not a rule:** in SV the snapped positions support good policies. The weak step is the
  hedging-objective optimization of the labels from the standard initialization.

**Arm (`--placement snapw`).**
- **Bank:** the same snap bank file as `snap` (00:14).
- **Start:** the fixed plain arm's labels and the gym's two scalar weights start at the trained
  (best) weights of the moving arm whose snapped readout the bank is. Only the prototype offsets are
  dropped, since the positions are now the snapped ones.
- **Training:** exactly like every fixed arm (800 epochs, the paper's settings).
- **Precedent:** this is the last-layer step after projection in ProtoPNet (Chen et al., 2019),
  fine-tuned from the current weights rather than from scratch.
- **Two-fit pipeline**, like `snap`: moving, then refit.
- **The final model** is a standard ProtoHedge model: real-state prototypes, the paper's layer and
  inference.

**Development conditions:** K=50, replicates paper and r1-r4, in both worlds (10 fits). SV first.

**Readouts.** `v15.py snapfit --set dev --step 0.1`, with `--set test` alongside. Records are
'sv K=50 warm' and 'bs K=50 warm':
- R, refit retention and `primary_met` (the Gate 2 primary rule applied to R);
- the 00:14 comparisons;
- `vs_snap_cold`, snapw minus the cold snap refit of the same replicate (descriptive).
- Also descriptive, with no new fits: the snap banks' distilled gaps shown next to the trained refits.

**SRW(world)** = `primary_met` of 'world K=50 warm' on the development set.

**Stage 4 rule**, fixed now; no Stage 4 result exists.
- **If SRW(SV) holds:** snapw at K=50 is added to Stage 4 in SV, and also in BS if SRW(BS) holds.
  - Per confirmation replicate: the snap bank of that replicate's own moving K=50 arm, then
    `arm-{env}-cN-plain-snapw-k50-fix`.
  - SV needs new `snapbank4-sv-cN-k50` jobs, because `--snap` did not add any; BS reuses the queued
    `snapbank4-bs-cN-k50`.
  - At most 16 fits.
  - Analysis: `snapfit --set confirm --step 0.1`, the 'K=50 warm' records, primary 6 of 8, reported
    whatever the outcome.
- **If SRW(SV) fails:** no snapw in Stage 4; snapw stays a development readout.
- **Interpretation, fixed now:**
  - If the Stage 4 SV snapw primary holds, real-state prototypes in SV are supported with a
    warm-start refit.
  - The 00:21 Gate 2 outcome (cold) is reported unchanged next to it.

**Unchanged:** the Gate 2 decision and its consequences (00:21), SR, the queued Stage 4 lines, W1-W4,
M1-M3, s = 0.1, and the 12:01 K-sweep snap arms (cold).

**Queue.**
- `smoke-snapw` runs first: scratch root, BS c1 K=10, 300 paths, 2 epochs. It runs train snapw,
  evaluate, diagnose-arm and `snapfit --set confirm_smoke`.
- Then the 10 development fits (SV paper-r4, then BS paper-r4) go at the front of the queue, ahead
  of the Stage 4 lines. Each depends on `smoke-snapw`.
- The `mech-*-plain-snapw-*` readouts go after the snap readouts.
- This moves Stage 4 back by about 6 hours.

**Code (`v15.py`).** `--placement snapw`; `bank_path` maps snapw to the snap bank; `_warm_start` is
called in `cmd_train`; `snapfit` gets the warm records and `vs_snap_cold`.
- `_warm_start` checks the weight layout, that the labels and scalars load exactly, and records the
  positions' difference from the bank.
- The change goes in as a compiled copy swapped in atomically. Backup:
  `scratchpad/v15.py.bak-20261116-002913-576362`.
- Checks on the candidate:
  - `jobs` output is byte-identical for stages 1, 2a, 2b and 3 and for twelve Stage 4 flag
    combinations, including the decided Stage 4 command;
  - `snapfit --set dev` reproduces `summary/snapfit_dev.json` exactly;
  - no other command's code path changes.

## 2026-11-16 01:04 - warm-start (`snapw`) smoke test passed

`smoke-snapw` ran from 01:02:11 to 01:02:56: scratch root, BS c1, K=10, 300 paths, 2 epochs. Every
step ran:
- **train snapw.** `_warm_start` loaded the moving arm's labels and both scalar weights exactly (max
  difference 0). The layer's positions equal the snap bank (max difference 0), the layer class is the
  fixed one, and there are 12 trainable weights: 10 labels and 2 scalars.
- **evaluate.**
- **diagnose-arm.** The prototypes lie on real states (median distance 1.4e-5, which is float32
  rounding).
- **`snapfit --set confirm_smoke`.** The cold record 'bs K=10' is unchanged in form. The new
  'bs K=10 warm' record has every field plus `vs_snap_cold`.

The values say nothing after 2 epochs. The 10 development snapw fits depend on `smoke-snapw` and are
now released; SV paper started at 01:02:56.

## 2026-11-16 03:45 - SRW holds in both worlds; snapw added to Stage 4 at K=50 (00:29 rule)

**Inputs.**
- The 10 development snapw fits finished between 01:48 and 03:40. Each ran 800 epochs in 41-46 min:
  the machine's load average fell from about 367 to about 15, so every fit is now about 3 times
  faster.
- Each `metadata.json` records a warm start with labels and scalars loaded exactly (difference 0)
  and positions equal to the bank.
- `v15.py snapfit --set dev --step 0.1` (official) wrote `summary/snapfit_dev.json`. The 00:21
  version is kept as `summary/snapfit_dev_prev-20261116-034530.json`. The cold records are unchanged
  except 'bs K=30' vs fixed random K=30, which now has n=3: BS r2 random K=30 finished at 01:02.

**Development set, K=50** (m as in Gate 2):

| record | n | R | lower90 | positive | refit retention | primary (SRW) |
|---|---|---|---|---|---|---|
| sv K=50 warm | 5 | +6.53 | +3.68 | 5/5 | 0.89 | **met** |
| bs K=50 warm | 5 | +4.60 | +3.58 | 5/5 | 0.99 | **met** |
| sv K=50 (cold, 00:21) | 5 | -6.00 | -26.81 | 4/5 | -0.82 | not met |
| bs K=50 (cold) | 5 | +4.62 | +3.60 | 5/5 | 0.99 | met |

**SV warm, by replicate** (R in m): paper +7.41, r1 +0.80, r2 +12.39, r3 +6.56, r4 +5.50.
- r4's warm refit reaches validation loss 0.2098. Its cold refit stalled at 0.2359; its moving arm
  is at 0.2121.
- Warm minus cold: +12.54 m (lower90 -7.74). By replicate: +2.35, -2.41, -0.87, -1.74 and +65.34.
  The warm start removes the stall but is not better than cold elsewhere (3 of the 4 others are
  lower).
- Warm minus raw moving: -0.83 m (lower90 -1.95). Not non-inferior at -m.
- Warm minus fixed k-means K=100: +14.05 m (lower90 +1.67), superior.

**BS warm** is the cold refit again: warm minus cold -0.02 m, and every replicate is within 0.03 m.
Warm minus fixed K=100: +0.72 m (lower90 +0.67), superior.

**Decision (00:29 rule): SRW(SV) holds, and so does SRW(BS). snapw at K=50 is added to Stage 4 in
both worlds.**
- SV: `snapbank4-sv-cN-k50` (extract-snap and diagnose, after `arm-sv-cN-plain-kmeans-k50-mov-s0.1`),
  then `arm-sv-cN-plain-snapw-k50-fix`.
- BS: `arm-bs-cN-plain-snapw-k50-fix` after `arm-bs-cN-plain-snap-k50-fix`, on the queued
  `snapbank4-bs-cN-k50`.
- 24 lines: 8 bank jobs and 16 fits, from `scratchpad/spec_stage4_snapw.py` with
  `SNAPW_WORLDS=sv,bs`. The lines use the same helpers as `jobs --stage 4 --snap`.

**Stage 4 analysis** (added to the 00:21 list): `snapfit --set confirm --step 0.1`, the 'K=50 warm'
records. Primary: `primary_met` with 6 of 8. Reported whatever the outcome, next to the cold records.

**Test set.** `snapfit --set test` is not looked at now. It is run with the Stage 3 test-set analyses,
as planned.

## 2026-11-16 03:46 - warm-start refit across the K sweep (development, descriptive), alongside the cold arms

**Why.** At K=50 the warm refit equals the cold one in BS (within 0.03 m) and removes the SV stall
(03:45). Warm is the version that holds in both worlds, so the gap-versus-K table needs it. The
cold-only K sweep of 2026-11-15 12:01 could show stalls in SV instead of the pipeline's reach.

**Not yet existing:** any moving arm at the new K values: BS K=10 and 100; SV K=100, 250 and 500.
BS K=30 is the exception. Its moving arms and snap banks exist, its cold refits were read at 00:21
(3/3, refit retention 1.00), and its warm fits are new.

**Added:** `--placement snapw` (the 00:29 arm) for every K-sweep snap condition, replicates paper, r1
and r2. That is BS K=10, 30 and 100 and SV K=100, 250 and 500: 18 fits.
- Each fit uses the same snap bank job as its cold twin and is queued right after it.
- The `mech-*-plain-snapw-*` readouts go after the K=50 snapw readouts.
- Spec: `scratchpad/spec_insert_snapw_ksweep.py`. The queue grows from 625 to 661 lines.
- At about 45 min per fit, this is about 3.5 h of the 4 slots.
- The BS K=30 fits can run at once; the others follow their moving arms.

**Readouts:** `snapfit --set dev --step 0.1`, records '<env> K=<K> warm', descriptive, with
`--set test` alongside at the Stage 3 test analysis.
- **S1w:** the 12:01 S1 statistic for warm.
- **S2w:** the 12:01 S2 statistic for warm.
- Warm minus cold per condition (`vs_snap_cold`).
- No gate or Stage 4 rule depends on any of them.

**Unchanged:** the 12:01 cold arms and their S1/S2, Gate 2, SR, SRW and the Stage 4 lines.

## 2026-11-16 20:20 - queue runner died with the assistant session (about 20:06); restarted detached; four BS c6 fits rerun

**What happened.** The queue runner was a background task of the assistant session. That session
ended at about 20:06 and the runner and the four fits it was running were killed with it. No job is
marked FAILED. The last status line is `20:05:51 start arm-bs-c6-plain-snap-k30-fix`. The queue was
idle for about 14 minutes.

**Killed mid-training** (all Stage 4, BS c6; each had only a `cache` directory, no weights, no
evaluation):
- `arm-bs-c6-plain-random-k30-fix` (started 19:35);
- `arm-bs-c6-plain-snap-k50-fix` (19:37);
- `arm-bs-c6-plain-snapw-k50-fix` (19:43);
- `arm-bs-c6-plain-snap-k30-fix` (20:05).

**Handling.** Nothing about the fits changes:
- The four partial arm directories and their logs were moved to
  `.deephedging_real_runs/v15/_interrupted/20261116-2006/`. The reruns therefore train from epoch 0
  with the same seeds, like every other fit; they do not resume from the trainer's cache.
- A started job name never reruns, so each fit is queued again as `<name>-rerun1`, with the same
  dependencies and the same command, right after its original line
  (`scratchpad/spec_rerun_c6.py`). The queue has 665 lines.
- `status.txt` has an `interrupted <name>` note for each. The runner ignores words other than
  start, done and FAILED.
- No other arm directory is partial: every other directory without weights is a Stage 0 fit that
  V15 reuses.

**Runner.** Restarted at 20:20:01 through the new `v15/start_queue.py`.
- It starts `queue_runner.py` in its own session, so the end of an assistant session no longer
  kills it.
- It refuses to start a second runner.
- `start_queue.py --status` reports whether a runner is alive; `--stop` stops the runner and its
  fits.
- The cap of 4 compute processes is unchanged.

## 2026-11-16 20:20 - interim look at Stage 4 (BS c1-c5 complete), for a status review; no decision

- **State:** BS c1-c5 have all 11 arms; c6 has 7 (4 rerunning); c7, c8 and all of SV have none. The 8
  BS confirmation DH agents have best training losses 0.1603-0.1619, the range of the development
  agents (0.1610-0.1627).
- **The look:** the registered Stage 4 analyses, previewed into the scratchpad on the 5 complete BS
  replicates. Nothing is written to `summary/`.
- **No consequence:** every Stage 4 job is already queued and none is added, removed or reordered
  because of this look. The registered analyses (00:21, 03:45) run on all 8 replicates with the
  6-of-8 rule, whatever the interim numbers are.

## 2026-11-17 01:06 - runner survived a session break; second interim look at Stage 4 (BS c1-c7 complete), same terms as 20:20

- **Runner:** the detached runner (pid 25763, started 20:20:01) was still alive after the assistant
  session ended again. No job failed. The four BS c6 reruns finished.
- **State:** BS c1-c7 have all 11 arms; c8 has 5, including fixed and moving K=50. SV has not
  started: its DH fits sit after the BS lines in the file. Fits take 48-52 min.
- **Interim numbers** (previewed, not written to `summary/`; m as in Gate 2):

| BS, confirmation seeds | n | value | lower90 | positive |
|---|---|---|---|---|
| K=50 moving minus twin (B) | 8 | +4.60 m | +3.92 | 8/8 |
| K=50 snapped readout retention | 8 | 0.28 | | |
| K=50 moving minus fixed K=100 | 8 | +0.68 m | +0.55 | 8/8 |
| K=50 moving minus fixed random K=50 | 8 | +2.29 m | +1.70 | 8/8 |
| K=50 moving minus fixed MLP K=50 | 8 | +26.12 m | +8.82 | 8/8 |
| K=50 cold snap-refit minus twin (R) | 7 | +4.6 m | +3.8 | 7/7 |
| K=50 warm snap-refit minus twin (R) | 7 | +4.5 m | +3.7 | 7/7 |
| K=30 moving minus twin (B) | 7 | +45.27 m | +43.91 | 7/7 |
| K=30 snapped readout retention | 7 | 0.92 | | |
| K=30 cold snap-refit minus twin (R) | 7 | +45.2 m | +43.8 | 7/7 |
| K=30 snap-refit minus fixed K=100 | 7 | +0.62 m | +0.50 | 7/7 |
| K=30 snap-refit minus fixed random K=30 | 7 | +5.87 m | +4.18 | 7/7 |

- **Within 0.4% of U_DH:** fixed k-means K=30 0/7 and K=50 0/8; moving K=30 7/7 and K=50 8/8; snap-refit
  K=30 7/7 and K=50 7/7 (cold and warm); fixed K=100 8/8; fixed random K=30 0/7 and K=50 2/8; fixed
  MLP K=50 4/8.
- **No decision.** As at 20:20: nothing in the queue changes, and the registered analyses run when
  Stage 4 is complete.

## 2026-11-17 15:07 - Stage 4 (confirmation, c1-c8): the registered analyses

**Inputs.**
- All 136 Stage 4 fits are done. The last was `arm-sv-c8-plain-snapw-k50-fix` at 14:56:10. No job
  failed.
- At 15:04 the four registered analyses (00:21 list, plus 03:45) ran officially:
  - `gate2 --set confirm --kstar bs:50,sv:50 --step 0.1`;
  - the same with `--compare random:50 --tag _rand`;
  - `gate2 --set confirm --kstar bs:30 --step 0.1 --compare kmeans:100,random:30,kmeans:50 --tag _k30`;
  - `snapfit --set confirm --step 0.1`.
- They wrote `summary/gate2_confirm.json`, `gate2_confirm_rand.json`, `gate2_confirm_k30.json` and
  `snapfit_confirm.json`. No earlier versions existed.
- m = 0.4% of abs(U_DH) on the Stage 4 test set: BS 0.000233, SV 0.000361. Values below are in m.
  n = 8 throughout.

**Movement at K\* = 50** (moving minus fixed twin, B):

| world | B | lower90 | positive | fixed gap | 0.25G | snapped retention | primary | gate2_pass |
|---|---|---|---|---|---|---|---|---|
| BS | +4.60 | +3.92 | 8/8 | 1.60% | 1.00 | 0.28 | **met** | no |
| SV | +7.49 | +3.24 | 7/8 | 7.33% | 4.58 | -4.73 | **met** | no |

- **SV B by replicate:** c1 +19.1, c2 +17.8, c3 +10.8, c4 +2.1, c5 -6.5, c6 +7.5, c7 +2.2, c8 +7.0.
- **Moving K=50 (raw) against other fixed models:**

| comparator | BS | SV |
|---|---|---|
| fixed k-means K=100 | +0.68 (lower90 +0.55, 8/8): non-inferior | +8.30 (lower90 +4.57, 8/8): non-inferior |
| fixed MLP K=50 | +26.12 (lower90 +8.82, 8/8): non-inferior | -4.83 (lower90 -10.25, 2/8): not non-inferior |
| fixed random K=50 | +2.29 (lower90 +1.70, 8/8): superior | +3.39 (lower90 -7.61, 6/8): neither |
| fixed random K=50, snapped readout | -1.04 (3/8): neither | -39.54 (1/8): neither |

**K=30 block** (BS; 17:43 rule): **primary met, snapped retention 0.93, `gate2_pass` yes.**
- B +45.37 (lower90 +44.20), 8/8. The fixed gap is 17.91%.
- Raw: superior to fixed k-means K=100 (+0.69, lower90 +0.56, 8/8), random K=30 (+6.86, 8/8) and
  k-means K=50 (+4.62, 8/8).
- Snapped readout: superior to random K=30 (+3.58, lower90 +1.04, 6/8) and k-means K=50 (+1.33,
  lower90 +0.32, 5/8). Against fixed K=100 it is -2.59 (lower90 -3.84, 0/8): not non-inferior.

**Snap-and-refit** (`snapfit --set confirm`; primary with the 6-of-8 rule):

| record | R | lower90 | positive | refit retention | primary |
|---|---|---|---|---|---|
| bs K=30 (cold) | +45.29 | +44.11 | 8/8 | 1.00 | **met** |
| bs K=50 (cold) | +4.55 | +3.86 | 8/8 | 0.99 | **met** |
| bs K=50 warm | +4.53 | +3.85 | 8/8 | 0.98 | **met** |
| sv K=50 warm | +6.69 | +2.46 | 7/8 | 0.89 | **met** |

- **BS K=30 refit:** superior to fixed K=100 (+0.61, lower90 +0.50, 8/8) and to random K=30 (+6.78,
  8/8). Against the raw moving arm it is -0.09 (lower90 -0.13): non-inferior.
- **BS K=50 refit, cold and warm:**
  - superior to fixed K=100 (+0.63 and +0.61);
  - superior to random K=50 (+2.24 and +2.22);
  - non-inferior to the raw moving arm (-0.05 and -0.07);
  - warm minus cold -0.02.
- **SV K=50 warm refit:**
  - superior to fixed K=100 (+7.50, lower90 +3.63, 8/8);
  - against random K=50, +2.59 (lower90 -8.25, 5/8): neither;
  - against the raw moving arm, -0.80 (lower90 -1.36, 1/8): not non-inferior.

**Gap to DH by model** (% of abs(U_DH); mean, median, number within 0.4%):

| BS | mean | median | within 0.4% |
|---|---|---|---|
| fixed k-means K=30 | -17.91 | -18.12 | 0/8 |
| fixed random K=30 | -2.50 | -2.06 | 0/8 |
| moving K=30 | +0.24 | +0.21 | 8/8 |
| snap-refit K=30 | +0.21 | +0.16 | 8/8 |
| fixed k-means K=50 | -1.60 | -1.50 | 0/8 |
| fixed random K=50 | -0.68 | -0.46 | 2/8 |
| moving K=50 | +0.24 | +0.22 | 8/8 |
| snap-refit K=50, cold / warm | +0.22 / +0.21 | +0.20 / +0.19 | 8/8 / 8/8 |
| fixed k-means K=100 | -0.04 | -0.03 | 8/8 |
| fixed MLP K=50 | -10.21 | -1.32 | 4/8 |

| SV | mean | median | within 0.4% |
|---|---|---|---|
| fixed k-means K=50 | -7.33 | -6.37 | 0/8 |
| fixed random K=50 | -5.70 | -3.18 | 0/8 |
| moving K=50 | -4.34 | -1.57 | 1/8 |
| warm snap-refit K=50 | -4.66 | -2.02 | 1/8 |
| fixed k-means K=100 | -7.65 | -5.19 | 0/8 |
| fixed MLP K=50 | -2.40 | -1.18 | 3/8 |

**SV stalls (descriptive).** At c5 and c7, every plain k-means model ends between -12% and -15%:
fixed K=50, fixed K=100, moving and warm refit.
- Their best training losses are 0.224-0.230, against 0.210-0.217 at the other replicates.
- At the same replicates, fixed random K=50 ends at -3.1% and -7.6%, and fixed MLP K=50 at -4.4% and
  -7.4%.
- The two DH agents are normal: U_DH -0.0902 (c5) and -0.0901 (c7), against -0.0911 at c3.
- c6 has a separate stall, fixed random K=50 at -20.6%.
- The snap banks of c5, c6 and c7 distill to -4.6, -6.1 and -5.2% (R^2 0.70-0.72); the other five
  distill to -0.4 to -2.0% (R^2 0.81-0.88). At c5 and c7 these banks are snapped from stalled moving
  arms.
- **Reading, not a rule:**
  - In SV, movement's gain over its twin replicates on fresh seeds (7/8). The one negative replicate
    is c5, where both models stall.
  - The level reached in SV stays far from DH: 1 of 8 within 0.4%, as on development (1/5).
  - Plain-distance training stalls in SV regardless of placement: here in 2 of 8 confirmation
    replicates; on development, the r4 cold refit and one fixed K=100 fit. Movement does not prevent
    the stalls.

**Outcomes under the registered rules.**
- **Stage 4 primary for movement at K\*: met in BS and in SV.**
- **SR, Stage 4 (BS K=50 and K=30): met.**
- **SRW, Stage 4 (K=50 warm): met in BS and in SV.** By the 00:29 interpretation rule, real-state
  prototypes in SV are supported with a warm-start refit. The cold Gate 2 outcome (00:21) is
  reported unchanged next to it.
- **K=30 block: met, including snapped retention >= 0.5** (0.93). The snapped readout itself is a
  real-state model at K=30 in BS.
- **Gate 2's snapping criterion at K\* fails on the confirmation seeds as on development:** snapped
  retention 0.28 (BS) and -4.73 (SV).
- No job is added, removed or reordered because of these results. Stage 3 continues: 205 lines
  pending, 88 of them short mechanism readouts.

## 2026-11-19 01:25 - Stage 3 complete; registered test-set analyses (W1-W4, M1-M3, S1-S2)

**Inputs.** The whole queue (665 lines) finished at 01:14:33 with no failed job. At 01:24 the
registered commands ran officially: `when --set test --step 0.1` (`summary/when_test_s0.1.json`)
and `snapfit --set test --step 0.1` (`summary/snapfit_test.json`). Test set = the Stage 0
100,000-path test sets; development replicates (paper, r1, r2; r3, r4 at K=50). Gaps and B in % of
abs(U_DH).

**Moving minus fixed twin (B), test set, k-means start:**

| world, layer | K: fixed gap -> B (lower90) |
|---|---|
| BS plain | 10: 20.74 -> +20.80 (+20.64); 30: 18.55 -> +18.74 (+17.53); 50: 1.54 -> +1.76 (+1.36); 100: 0.05 -> +0.26 (+0.20) |
| BS MLP | 10: +5.27 (-18.67); 30: +11.45 (-14.36); 50: -1.26 (-6.40); 100: +4.89 (-12.20) |
| SV plain | 50: 4.63 -> +3.07 (+1.85); 100: 5.21 -> +3.64 (+2.26); 250: 4.11 -> +1.15 (-0.61); 500: 3.57 -> +0.31 (-2.11) |
| SV MLP | 50: -0.64 (-1.36); 100: -0.47 (-1.48); 250: +2.79 (-0.65); 500: -0.20 (-0.40) |

**Registered tests.**
- **W1 (B decreases with K):** Spearman rho(K, mean B): BS plain -1.0 (units -0.96); SV plain -0.8
  (units -0.48); BS MLP -0.6 (units -0.17); SV MLP +0.8 (units +0.22). **Holds for the plain layer in
  both worlds; not for the MLP layer.**
- **W2 (B larger under plain than MLP):** pooled +3.47% (lower90 +0.60), 19/28 positive:
  **supported pooled**; SV +1.96% (lower90 +0.91), 10/14: supported; BS +4.98% (lower90 -0.90), 9/14:
  not supported alone (the MLP arms' failures make B_mlp very noisy).
- **W3 (distillation gap predicts B better than log K):** rho 0.550 against 0.533, difference +0.017
  (bootstrap 90% [-0.153, +0.217]). **Not supported**: the gap predicts B, but no better than K.
  Exploratory: spacing 0.36, quantization error 0.19; with random placement, +0.005.
- **W4 (worse-placed bank gains more, equal K):** BS K=30 +17.15% (lower90 +16.48); SV K=100 +2.21%
  (lower90 +0.33). **Supported in both worlds.**
- **M1 (movement brings prototypes together, BS plain K=10 and 30, all 3 replicates):** K=10 3/3,
  K=30 0/3. **Not supported.**
- **M2 (movement raises max |action|, same arms):** K=10 3/3, K=30 3/3. **Supported.**
- **M3:** BS 7/7 registered arms (rule 6 of 7): **supported**. SV 8/8 K=50/100 moving arms (rule: at
  most one failure): **supported**.

**Snap-and-refit across K (S1, S2; descriptive).**

| world | K | cold R (m), positive, refit retention | warm R (m), positive, refit retention |
|---|---|---|---|
| BS | 10 | +49.6, 3/3, 0.95 | +49.6, 3/3, 0.95 |
| BS | 30 | +46.8, 3/3, 1.00 | +46.8, 3/3, 1.00 |
| BS | 50 | +4.4, 5/5, 0.99 | +4.4, 5/5, 0.99 |
| BS | 100 | +0.7, 3/3, 1.02 | +0.6, 3/3, 0.99 |
| SV | 50 | -6.3, 4/5, -0.82 | +6.8, 5/5, 0.88 |
| SV | 100 | +8.0, 3/3, 0.88 | +6.7, 3/3, 0.74 |
| SV | 250 | +1.6, 1/3, 0.56 | -0.8, 1/3, -0.29 |
| SV | 500 | +0.9, 2/3, 1.18 | +1.1, 2/3, 1.34 |

- **S1:** BS rho(K, mean R) -1.0 (cold and warm); SV +0.2 (cold, pulled by the r4 stall at K=50) and
  -0.8 (warm).
- **S2** (retention >= 0.8 where B meets the primary rule): BS 3/3 (K=10, 30, 50; B at K=100 is
  below m); SV cold 1/2, warm 1/2 (K=50 and 100).

**Efficiency (descriptive).**
- BS plain: moving K=10 is ahead of fixed K=100 (+0.29 m, lower90 +0.10). Moving K=30 and K=50 are
  ahead of fixed K=100 (+0.60 m and +0.64 m). Snapped readouts are not non-inferior to K=100.
- SV plain: moving K=50 is ahead of fixed plain K=500 (+5.32 m, lower90 +3.68, n=3), but every plain
  model stays 1.6-3.6% below DH. Fixed MLP K=100 is at +0.04% and K=500 at -0.51%.
- SV moving gaps worsen with K: -1.56, -1.57, -2.95, -3.26% at K = 50, 100, 250, 500.

**Not looked at before this entry:** every test-set number above. Nothing is queued after this;
the runner is idle.
