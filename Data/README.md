# Local empirical data

This directory retains the original data-preparation notebooks. Raw CRSP and
OptionMetrics exports, cleaned CSVs, and derived episode arrays are local-only
and excluded from Git. Obtain data through your own authorized access; this
repository does not grant redistribution rights.

Existing datasets have not been deleted or moved. Historical experiments can
still resolve their original paths. The current empirical pipeline is
`panel_data_pipeline.py`, using fixed-contract `protohedge.contract_episode.v3`
episodes; earlier arrays are preserved for provenance, not current confirmation.

V14 simulation does not require these datasets. See the
[historical workflows](../docs/HISTORICAL_WORKFLOWS.md) for empirical instructions.
Saved notebook outputs and older Git history need a licensing/privacy review
before public release, even though CSVs are excluded from new commits.
