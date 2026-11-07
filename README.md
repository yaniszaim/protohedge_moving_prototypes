# Moving ProtoHedge

Research code for learning prototype locations in interpretable deep hedging.
We study whether controlled movement improves hedging over **equally trained
static prototypes**, and whether policy and market information can identify
when movement is useful. Decisions remain weighted combinations of reference
trades, with learned locations constrained near training-state examples.

This research extends [ProtoHedge](https://www.doc.ic.ac.uk/~cg1710/pub/2025/icaif25lf.pdf)
and [Deep Hedging](https://arxiv.org/abs/1802.03042). It is not a production trading system.

## Start Here

- **Latest findings:** [completed V14 review](docs/reports/v14-2026-11-07/RESULTS_INTERPRETATION.md).
- **Main experiment:** [V14 controlled movement and deployment](notebooks/moving-prototypes-v14-controlled-movement-deployment.ipynb).
- **Completed recovery:** [V14 selector resume notebook](notebooks/moving-prototypes-v14-resume-selector.ipynb).
- **Run instructions:** [V14 setup, workload, and resumption](docs/V14_STUDY.md).
- **Documentation and history:** [documentation index](docs/README.md).

## Current Results: V14 Complete

The main and recovery notebooks completed **140 fits and 2,400 selector contexts**.
This is stochastic-volatility development, not fresh Black-Scholes or empirical
confirmation. The study used four seeds, six prototype counts, 20,000 fitting
paths and 8,000 validation paths per seed, 800 base epochs, 400 continuation
epochs, and 100,000 paired evaluation paths per seed. Selector contexts each
have 50,000 simulated futures.

The primary outcome is **CVaR50 of gains**, the average in the worst half of
outcomes; higher is better. CVaR5, mean gain, costs, stability, and explanation
fidelity are secondary. Differences are normalized gains, not percentage returns.

| Prototypes | Accepted moving minus matched accepted static: mean CVaR50 | Seeds improved |
| ---: | ---: | ---: |
| 50 | -0.00000300 | 2/4 |
| 100 | -0.00000142 | 1/4 |
| 150 | +0.00014430 | 1/4 |
| 250 | -0.00007391 | 0/4 |
| 350 | -0.00012345 | 0/4 |
| 500 | +0.00003027 | 4/4 |

K=500 is a small, consistent **development lead**, not established superiority:
an exploratory four-seed interval includes zero. K=150's positive average is
driven by one seed. All 136 prototype checkpoints passed the implemented
explanation/proximity audit, not a human or causal-explanation evaluation.

The selector used **K=250**, selected using validation before selector testing.
Benefit prediction did not transfer reliably between fitted pairs. The primary
calibrated rule always chose static and added no financial benefit. There is
**no certified population-CVaR safety guarantee**. More simulated paths do not
replace independent trained policies.

Compact simulation tables and figures are included in the
[V14 report directory](docs/reports/v14-2026-11-07/). Full checkpoints remain local.

## Repository Layout

| Location | Purpose |
| --- | --- |
| `notebooks/` | Original notebooks and V1-V14 studies, with saved outputs preserved |
| `*_torch.py` | PyTorch policies, objectives, environments, data processing, and training |
| `moving_prototypes_v*_*.py` | Versioned studies, movement rules, inference, and recovery |
| `tests/` | Accounting, methodology, rollback, leakage, and resume checks |
| `docs/` | Protocols, mathematical notes, related work, and historical workflows |
| `docs/reports/` | Retained V12-V14 scientific analyses and compact results |
| `paper/` | Historical empirical manuscript drafts and assets, not current validated claims |
| `Data/` | Data-preparation notebooks and local datasets; datasets excluded from Git |
| `.deephedging_real_runs/` | Local models, checkpoints, logs, and full results; excluded from Git |

Original TensorFlow source and earlier Python modules remain for provenance.
Modules retain their paths to preserve imports and source-fingerprinted resume.
[Network.md](Network.md) is the original architecture reference, not a
specification of every moving-prototype variant.

## Installation and Execution

Run from the repository root. Python 3.10/3.12 have been used locally; dependency
ranges are not an exact environment lockfile.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyter lab
```

Select that environment's kernel. Current PyTorch experiments do not require
TensorFlow; `requirements-tensorflow.txt` is for historical workflows only.

Open V14 and execute its setup/timing cells first. **The default is large:**
Run All starts a multi-day study, not a demo. Completed fits logged about 238
aggregate training hours, excluding selector work and interruptions.
For a reduced engineering run, set the profile before launching the kernel:

```bash
MOVING_PROTOHEDGE_V14_PROFILE=smoke python -m jupyter lab
```

Keep the notebook's pre-import native-thread limits. Setup locates the repo from
the working directory or `PROTOHEDGE_REPO_ROOT`. Smoke results are not research evidence.

Unchanged completed fits and context batches are reused after integrity checks.
Do not delete outputs, change scientific settings midway, or run two kernels
against one output root. See [recovery instructions](docs/V14_STUDY.md).

The resume-selector notebook targets the original local run
`large/4544f72040e0` and requires its saved artifacts. A fresh GitHub clone has
compact summaries, **not** these checkpoints. The main notebook retains its
historical disk-full error; recovery completed successfully in the second notebook.

## Tests

Focused V14 engineering checks, without bytecode or pytest caches:

```bash
PYTHONDONTWRITEBYTECODE=1 LOKY_MAX_CPU_COUNT=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLCONFIGDIR=/tmp/protohedge-mpl python -m pytest -q -p no:cacheprovider tests/test_moving_prototypes_v14.py tests/test_moving_prototypes_v14_recovery.py
```

The broader suite is in `tests/`. One historical V13 test expects an unexecuted
notebook; its empty-output assertion conflicts with preserving research outputs.
Do not clear old notebooks merely to satisfy it. Tests do not establish model superiority.

## Next Research Steps

1. Diagnose why validation selected K=250 despite its negative held-out movement effect.
2. Develop K=500 movement against matched controls with a practically meaningful effect target.
3. Test pair-specific selector adaptation rather than assuming transfer between trained policies.
4. Evaluate selected-policy CVaR, useful authorization, explanation fidelity, and a precisely defined harm risk.
5. Freeze the resulting method before confirmation on fresh seeds and contexts.

The combined movement-plus-deployment claim remains a research goal.

## Data and Sharing

Simulation studies generate their own paths. Historical empirical work uses
CRSP and OptionMetrics data obtained separately under authorized access.
Do not upload licensed data or assume redistribution rights. The current
empirical pipeline requires fixed-contract `protohedge.contract_episode.v3`
episodes; earlier arrays are historical, not valid current paper inputs.
See [data notes](Data/README.md) and [historical workflows](docs/HISTORICAL_WORKFLOWS.md).

Local datasets, artifacts, editor settings, and caches are excluded from Git.
Some data/results were tracked in older commits: removing them from the current
index **does not erase history**. Review old commits and notebook outputs for
licensed rows, credentials, and personal paths before public release. A new
remote with the old history still carries that history. Cleanup does not rewrite
history, change remotes, commit, or push.

See the [cleanup inventory](docs/REPOSITORY_CLEANUP.md) for removals and preserved
material. This project builds on the ProtoHedge authors' work and the Deep
Hedging implementation by Hans Buehler and contributors.
The retained [LICENSE](LICENSE) is MIT.
