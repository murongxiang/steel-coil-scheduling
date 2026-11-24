# Steel-Coil Scheduling Reference Implementation

This project separates the **reference model**, **verification harness**, **synthetic data contract**, and **run artifacts**.

## Layout

```text
src/steel_coil_scheduling/
  data_contract/     full-schema schema and synthetic instances
  model/             CP models: full_cp, unified, unified_batch, unified_full
  verification/      independent verifier, negative controls, ledger audit
  objective/         causal U3 attribution
  catalog/           loading catalog and equivalence checks
  experiments/       exact benchmarks, scale run, online contract, algorithm gate
  legacy/            preserved old pilot code and audit contracts
scripts/             runnable entry points
data/synthetic/      generated full-schema instances
artifacts/           verification JSON, reports, run outputs
docs/                model spec, derivation, closure scope, reports, reviews
legacy/              preserved old experiments/results
configs/              reserved for future instance/config files
tests/               smoke tests
```

## Quick start

```bash
python3 -m pip install -r requirements.txt
export PYTHONPATH=$PWD/src

python3 scripts/run_unified.py       # unified model + replay gate
python3 scripts/run_verification.py  # certificates, negative controls, ledger audit
python3 scripts/run_scale.py 12 4 120
python3 scripts/run_scale_sweep.py --budget 120
python3 scripts/run_heuristic.py --seed 0 --vehicles 4
```

The constructive heuristic (12-coil, 4/6-vehicle acceptance cases) is documented
in [docs/HEURISTIC_STATUS.md](docs/HEURISTIC_STATUS.md). It runs in well under
0.2 s per feasible instance and passes `replay_full`; artifacts and the Gantt
chart are written to a timestamped `artifacts/runs/heuristic_*/` directory.

`--vehicles N` means "at most N available". If the initial fleet exceeds G/B
parking capacity, the runner first tries the full fleet, then retries with the
largest feasible active fleet and records `requested/active/idle` plus
`fallback_reason` in `meta.json`. Use `--no-fallback` to disable that retry and
`--stall-limit` to tune the fail-fast watchdog.

Run the fixed acceptance matrix (add `--include-stress` for seed 4/7/8):

```bash
python3 scripts/run_heuristic_suite.py --include-stress
```

Output: `artifacts/reports/heuristic_acceptance.json` and `.md`.

Optional scale-search controls: `--warm-start`, `--incumbent` (objective cut plus
solution hints from a replay-valid heuristic solution), and `--trip-cap`
(restricted search; mark the result restricted). `--symmetry` is an experimental
trip-symmetry switch and is off by default because it degraded the 12×4 search.

## DRL MVP

Install the optional RL dependencies and run the environment/training pipeline:

```bash
python3 -m pip install -r requirements-rl.txt
python3 scripts/run_rl_smoke.py
python3 scripts/train_rl_bc.py --epochs 40
python3 scripts/train_rl_ppo.py --iterations 30
python3 scripts/evaluate_rl.py
python3 scripts/train_rl_graph_bc.py
python3 scripts/train_rl_graph_ppo.py --iterations 8 --valid-only \
  --anchor-coef 0.2 --lr 1e-4 --out artifacts/rl/ppo_model_graph_anchor.pt
python3 scripts/run_rl_gates.py --graph-model artifacts/rl/ppo_model_graph_anchor.pt
python3 scripts/run_rl_baselines.py
python3 scripts/run_rl_stats.py
python3 scripts/run_cp_action_labels.py --state-policy cp --future-shifts
python3 scripts/train_rl_cp_bc.py
python3 scripts/train_rl_dqn.py --episodes 50
python3 scripts/run_rl_ablation.py
python3 scripts/run_alns.py --cases 6x2,12x4,16x4 --seeds 9 --iterations 4
python3 scripts/train_rl_alns_ruin.py --epochs 2 --iterations 4
python3 scripts/train_rl_alns_ruin.py --eval-only --load artifacts/rl/alns_ruin_policy_v2.pt --val-seeds 12,13,14,15
python3 scripts/train_rl_alns_ruin.py --eval-only --load artifacts/rl/alns_ruin_policy_v2.pt --val-seeds 9,10,11,12,13,14,15,17,18 --hybrid
python3 scripts/train_rl_alns_ruin_bc.py --cases 6x2,12x4 --seeds 0..15 --candidates 6
python3 scripts/train_rl_alns_ruin_rank.py --cases 6x2,12x4 --seeds 0..9 --candidates 6
python3 scripts/train_rl_alns_pair.py --cases 6x2,12x4 --seeds 0..9 --candidates 6
python3 scripts/eval_rl_alns_pair.py
python3 scripts/eval_rl_alns_ensemble.py
python3 scripts/train_rl_alns_operator.py --epochs 30 --iterations 4
python3 scripts/eval_rl_alns_anytime.py --cases 6x2,12x4
python3 scripts/eval_rl_alns_anytime.py --cases 16x4 --seeds 9,10,11,12,13,15,17,18 --out artifacts/rl/alns_anytime_16x4.json
python3 scripts/eval_rl_alns_anytime_expanded.py
python3 scripts/eval_rl_alns_lookahead.py
python3 scripts/eval_alns_oracle.py --cases 12x4 --seeds 10,11 --iterations 2
# strict capacity masking is in rl/env.py; retrain PPO with filtered actions
python3 scripts/train_rl_graph_alns_bc.py --epochs 60 --out artifacts/rl/bc_model_graph_alns_filtered.pt
python3 scripts/eval_rl_graph_bestofn.py --samples 32
python3 scripts/eval_rl_graph_bestofn.py --cases 16x4,20x4 --samples 256 --seeds 6,7
python3 scripts/eval_beam_alns.py --cases 16x4 --seeds 6,7,20 --beam 4 --k 4 --iterations 4
python3 scripts/eval_mcts_alns.py --cases 16x4 --seeds 0,1,2,3,4,5,6,7,8,9,20 --simulations 96 --roots 4
python3 scripts/train_rl_graph_alns_bc.py
python3 scripts/train_rl_graph_ppo.py --init artifacts/rl/bc_model_graph_alns.pt --cases 6x2,12x4,16x4,20x4 --train-seeds 0,1,2,3,4,5 --val-seeds 6,7,20 --iterations 30 --episodes-per-iter 8 --valid-only
python3 scripts/train_rl_graph_ppo.py --init artifacts/rl/bc_model_graph_alns.pt --cases 6x2,12x4,16x4,20x4 --train-seeds 0,1,2,3,4,5 --val-seeds 6,7,20 --iterations 30 --episodes-per-iter 8 --valid-only --reward-mode terminal_objective --reward-scale 1000 --invalid-penalty 100000
python3 scripts/train_rl_alns_ruin.py --eval-only --load artifacts/rl/alns_ruin_bc_v2.pt --val-seeds 10,11,12,13,14,15,17,18 --greedy --hybrid
python3 scripts/run_alns.py --cases 16x4 --seeds 11,14,15 --iterations 15 --ruin 3 --temperature 3000
```

Status, action/feature dimensions, BC/PPO results and known limits are in
[docs/RL_STATUS.md](docs/RL_STATUS.md). The environment wraps the heuristic
discrete-event simulator; every returned schedule is still checked by
`replay_full`, with an explicit heuristic fallback for invalid raw policies.

Or directly:

```bash
PYTHONPATH=src python3 -m steel_coil_scheduling.model.unified_full
PYTHONPATH=src python3 -m steel_coil_scheduling.verification.negcontrols
PYTHONPATH=src python3 -m steel_coil_scheduling.verification.ledger_audit
```

## Scope

The declared finite class X is defined in [docs/CLOSURE_SCOPE.md](docs/CLOSURE_SCOPE.md): integer time, finite templates, finite loading catalog, single shared hub topology, synthetic full-schema instances. This is a model-closure artifact, not a real-factory deployment or performance claim.

Current verified status and the remaining experiment route are tracked in
[docs/CURRENT_ROUTE.md](docs/CURRENT_ROUTE.md).

The old third/fourth-round experiments and results are preserved under `legacy/` and are not part of the closure claim.

## Current verification note

Small/closure checks pass after the refactor. The 12×4 throughput run was
rechecked on 2026-11-16: `FEASIBLE`, `replay_valid=true`, `all_pass=true`
(see `docs/POST_REFACTOR_STATUS.md`). The 40×6 run remains a search-budget
boundary, not a solved/optimal claim.

## Gantt chart

```bash
python3 scripts/run_gantt.py 6 2 30       # generate + solve + render
python3 scripts/render_gantt.py           # re-render saved solution
```

Output: `artifacts/reports/gantt.png`. Classic JSP style: one colour per coil,
coil index on each bar, light-hour gridlines, light gray dashes for empty
moves (E), dark gray for mixed-load trips (T#), and orange for maintenance
windows. It fits the observed makespan rather than the full 20 h horizon.

## Data templates

`data/templates/` contains CSV headers for coil master data, orders, vehicles,
routes and stock; field provenance is documented in `docs/DATA_DICTIONARY.md`.

## English figure

`docs/FIGURE_CAPTION.md` contains a submission-ready caption. The latest
`artifacts/reports/gantt.png` / `.pdf` uses English axis labels, product names,
and legend entries.
