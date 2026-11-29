#!/usr/bin/env python3
"""Staged lexicographic CP baseline: minimise U1, then U2, then U3.

Why this exists
---------------
The paper originally ran a *scalarised* objective ``F = A*U1 + Q*U2 + U3``.
That encoding destroys CP-SAT's dual bound (objective 65 vs bound 6 on 12x4),
so the solver spends its budget chasing tier-1/tier-2 terms it cannot bound and
returns weak schedules. Solving the tiers *in sequence* is the standard way to
handle a lexicographic objective and gives the model a fair chance.

Protocol: same instance, same 120 s total, one worker (wall-clock bound, so this
script must be run SERIALLY - never in parallel, or the budget is meaningless).

Usage: PYTHONPATH=src:scripts python3 scripts/compare_staged.py <scale> [n_seeds]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401
from ortools.sat.python import cp_model

from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.alns import tiers_of
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.verification.replays import replay_full

SCALES = {"6x2": (6, 2), "8x2": (8, 2), "10x3": (10, 3), "12x4": (12, 4)}
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 20]
SHARES = (0.15, 0.45, 0.40)      # U1 / U2 / U3 share of the 120 s


def _phase(ins, fixed, tier, limit, seed, hint=None):
    m = FullModel(ins)
    for t, v in fixed:
        m.add_tier_bound(t, v)
    m.minimize_tier(tier)
    if hint is not None:
        try:
            m.add_solution_hints(hint)
        except Exception:
            pass
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(2.0, float(limit))
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = seed
    status = solver.Solve(m.cp_model)
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    return (solver.StatusName(status), m.extract(solver) if feasible else None)


def run(ins, total=120.0, seed=0):
    budgets = [total * x for x in SHARES]
    st1, s1 = _phase(ins, [], 1, budgets[0], seed)
    if s1 is None:
        return {"F": None, "fail": f"phase1:{st1}"}
    t1 = tiers_of(ins, s1)
    st2, s2 = _phase(ins, [(1, t1[0])], 2, budgets[1], seed, hint=s1)
    if s2 is None:
        return {"F": scalar_objective(ins, s1), "tiers": t1, "note": f"phase2:{st2}"}
    t2 = tiers_of(ins, s2)
    st3, s3 = _phase(ins, [(1, t2[0]), (2, t2[1])], 3, budgets[2], seed, hint=s2)
    best, tiers, note = s2, t2, f"phase3:{st3}"
    if s3 is not None and scalar_objective(ins, s3) <= scalar_objective(ins, s2):
        best, tiers, note = s3, tiers_of(ins, s3), "ok"
    rep = replay_full(ins, best)
    return {"F": scalar_objective(ins, best), "tiers": tiers,
            "replay_valid": rep["valid"], "note": note,
            "phases": [st1, st2, st3]}


def main():
    scale = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    coils, veh = SCALES[scale]
    out = Path("artifacts/runs/staged_cp")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in SEEDS[:n]:
        raw = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=veh)
        ins = with_active_fleet(raw, max_feasible_fleet(raw))
        row = {"scale": scale, "seed": seed, **run(ins, 120.0, seed)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    (out / f"{scale}.json").write_text(json.dumps({"scale": scale, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()