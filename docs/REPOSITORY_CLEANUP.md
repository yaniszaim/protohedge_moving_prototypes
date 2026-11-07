# Repository cleanup: November 7, 2026

Scope: remove disposable or superseded material, improve navigation, and prepare
the current tree for sharing without destroying research provenance. No model,
optimizer, objective, notebook, or experimental output was edited. Git history,
remotes, and commits were not rewritten or published.

## Deleted files (13)

| File | Reason |
| --- | --- |
| `.vscode/settings.json` | Machine-specific editor configuration |
| `Data/.DS_Store` | Finder metadata |
| `Data/NEW DATA/.DS_Store` | Finder metadata |
| `docs/CLEANUP_2026-10-24.md` | Superseded disposable-cache inventory, not scientific evidence |
| `docs/reports/progress-2026-10-06/README.md` | Superseded short progress report instructions |
| `docs/reports/progress-2026-10-06/moving_prototypes_progress.tex` | Superseded short progress summary |
| `docs/reports/progress-2026-10-06/moving_prototypes_progress.pdf` | Superseded short progress summary |
| `docs/reports/progress-2026-10-24/README.md` | Superseded short progress report instructions |
| `docs/reports/progress-2026-10-24/moving_prototypes_project_summary.tex` | Superseded short progress summary |
| `docs/reports/progress-2026-10-24/moving_prototypes_project_summary.pdf` | Superseded short progress summary |
| `docs/reports/progress-2026-10-24/results_table.tex` | Regenerable progress-report table; numerical evidence retained |
| `docs/reports/progress-2026-10-24/v13_summary_figure.pdf` | Regenerable progress-report figure |
| `docs/reports/progress-2026-10-24/v13_summary_figure.png` | Regenerable progress-report figure |

The empty `.vscode/` and `docs/reports/progress-2026-10-06/` directories were
removed. No Python bytecode or LaTeX build files were present outside the run
cache at inspection; exclusions prevent adding regenerated caches later.

## Moved, not deleted

| Original | New location | Reason |
| --- | --- | --- |
| `paper1.txt` | `paper/empirical_draft_expanded.tex` | Substantive LaTeX manuscript, not a disposable text file |
| `CODEX_HANDOFF_REGIME_PROTOTYPE_RL.md` | `.local_archive/CODEX_HANDOFF_REGIME_PROTOTYPE_RL.md` | Separate research project's notes; retained locally, excluded from Git |
| `homework3_problem1_distribution.png` | `.local_archive/homework3_problem1_distribution.png` | Unrelated coursework; retained locally, excluded from Git |

## Removed from Git tracking, not from disk (332)

- 325 previously tracked files under `.deephedging_real_runs/`.
- Three data CSVs: `Data/clean_spy_data.csv`, `Data/kxhzuzwygkynusep.csv`, and `Data/spy_option_features.csv`.
- Four historical outputs under `bad/stale/path/`.

Every local file was verified to exist after `git rm --cached`. The complete
per-file inventory, byte counts, and SHA-256 values are in
[cleanup_untracked_files.csv](cleanup_untracked_files.csv). Git will show these
as staged deletions; this does not mean the local research artifacts were deleted.
All other local datasets and model checkpoints were left in place as well.

## Preserved and added

All original Python files, V1-V14 notebooks, original notebooks, and data-cleaning
notebooks remain unchanged at their original paths. V12/V13 scientific reviews,
numerical tables, plots, and analysis scripts remain because they contain distinct
historical evidence. The October 24 figure script and `report_data.json` are also
retained. Original manuscript assets, `Network.md`, requirements, and the license
are not junk and were retained.

README and documentation navigation now describe completed V14 results rather
than a run waiting to start. V14 run/design documents retain the protocol but
update completion status. Compact V14 simulation summaries and figures are
exported under `docs/reports/v14-2026-11-07/`, with a hash manifest. Only the
machine-specific `path` column is omitted from the exported context CSV. The
original full run artifacts are unchanged.

## Before publishing

`.gitignore` now excludes all raw/derived files under `Data/` while keeping
data-preparation notebooks and the data README. It also excludes local archives,
stale outputs, editor settings, credentials, and LaTeX build products without
blanket-excluding useful `.tex`, `.txt`, or `.md` sources.

**Index cleanup does not remove data from older commits.** The current repository
already has an `origin`; it was not changed. Before making any repository public,
review old history and saved empirical notebook outputs for licensed rows or
private information. A new remote does not by itself remove old history. Use a
reviewed clean source snapshot or a separately planned history cleanup if needed;
do not blindly publish the existing history. No push or commit was performed.

## Verification

- SHA-256 comparison: all 115 pre-existing Python files and notebooks checked are unchanged; none was removed or relocated.
- All 332 index-only removals still exist locally and are listed in the CSV inventory.
- Focused V14 and recovery tests: 26 passed in 45.65 seconds, using temporary test artifacts rather than the completed production run.
- Updated documentation links resolve; `git diff --check` passes.
- No candidate source-tree file exceeds 50 MiB. Exported V14 tables contain no `/Users/` or `/home/` paths; this is not a full secret or licensing audit.
