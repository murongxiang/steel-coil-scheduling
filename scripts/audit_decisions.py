#!/usr/bin/env python3
"""Decision-layer equivalence audit: pin decisions, free the times, then ask the
independent replay checker whether the schedule CP produced is physically valid.

This is the form the paper needs.  replay_full is a *decider* (given a schedule,
check a set of inequalities) while FullModel is an *optimiser*; pinning the
heuristic's exact times into the model would add a constraint replay never has
("must equal this value") and an INFEASIBLE there says nothing about
equivalence.  So: pin only what the heuristic *decided* (how many trips each
route group uses, which coils ride together, source / machine / packaging
machine), let CP schedule the times, then replay the result.

Usage: PYTHONPATH=src:scripts python3 scripts/audit_decisions.py 12 4 10
"""
import json
import sys

import _bootstrap  # noqa: F401
from ortools.sat.python import cp_model

from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.runner import run_with_fallback
from steel_coil_scheduling.model.unified import FullModel
from steel_coil_scheduling.verification.replays import replay_full
import check_cp_replay_consistency as chk


def run_one(seed, coils, vehicles, budget=300):
    base = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=vehicles)
    out = run_with_fallback(base, seed=seed)
    if not out["valid"]:
        return {"seed": seed, "heuristic_valid": False, "errors": out["errors"][:2]}
    sol, inst = out["chosen"]["solution"], out["chosen"]["instance"]
    model = FullModel(inst)
    chk.freeze_solution(model, sol, level="decisions")
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = budget
    solver.parameters.num_search_workers = 8
    status = solver.Solve(model.cp_model)
    name = solver.StatusName(status)
    if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return {"seed": seed, "heuristic_valid": True, "cp": name, "equiv": False}
    got = model.extract(solver)
    got["u3"]["clamped_total"] = solver.Value(model.u3_clamped)
    got["u3"]["total"] = (got["u3"]["T_move"] + got["u3"]["W_traffic"]
                          + got["u3"]["W_dock"] + got["u3"]["B_machine"])
    got["makespan"] = max(r["packaging"][1] for r in got["jobs"].values())
    rep = replay_full(inst, got)
    return {"seed": seed, "heuristic_valid": True, "cp": name,
            "replay_valid": rep["valid"], "errors": rep["errors"][:3],
            "equiv": rep["valid"], "cp_u3": got["u3"]["clamped_total"],
            "heur_u3": sol["u3"]["clamped_total"]}


def main():
    coils = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    vehicles = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    ok = 0
    for seed in range(n):
        row = run_one(seed, coils, vehicles)
        ok += bool(row.get("equiv"))
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(f"\nCP schedule passes replay: {ok}/{n}")
    return 0 if ok == n else 1


if __name__ == "__main__":
    sys.exit(main())
