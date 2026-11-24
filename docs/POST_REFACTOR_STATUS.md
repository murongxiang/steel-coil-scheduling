# Post-refactor status

Refactor completed: code under `src/steel_coil_scheduling/`, synthetic data under `data/`, generated evidence under `artifacts/`, docs under `docs/`, old pilot/results under `legacy/`.

## Verified after refactor

- `python3 scripts/run_unified.py` — `OPTIMAL`, `all_pass=true`.
- `python3 scripts/run_verification.py` — verifier, causal, catalog, 15/15 negative controls and ledger audit all pass.
- `ledger_audit` tally: 30 VALID / 1 REDUCED (the declared out-of-scope full-column equivalence premise).

## 2026-11-16 CP 12×4 recheck

The previously recorded U3 regression no longer reproduces on the current checkout:

- Command: `python3 scripts/run_scale.py 12 4 180`
- `artifacts/runs/scale_run.json`: `FEASIBLE`, wall 180.2 s, 15 trips, 6 completed.
- `replay_valid=true`, `all_pass=true`, no replay errors.
- `python3 scripts/run_verification.py`: all_pass=true; catalog 72 patterns / 40 templates, negative controls 15/15, ledger 30 VALID / 1 REDUCED.

Conclusion: small closure checks, the 12×4 throughput replay, and the independent
verification gates are green on the current checkout. 40×6 remains a
search-budget boundary record, not a solved/optimal claim.

## Constructive heuristic

The heuristic baseline is documented in `docs/HEURISTIC_STATUS.md`; its
9-case matrix is in `artifacts/reports/heuristic_acceptance.json` (6 formal
cases + 3 stress cases with explicit fleet fallback).