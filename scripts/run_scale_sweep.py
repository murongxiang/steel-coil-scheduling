#!/usr/bin/env python3
"""Run a fixed-budget scale sweep for the unified CP model and write one report."""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401: adds src/ to sys.path
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.runner import run_with_fallback
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.paths import RUNS_DIR
from steel_coil_scheduling.verification.replays import replay_full

DEFAULT_CONFIGS = "6x2,12x4,16x4,20x4,24x6"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", default=DEFAULT_CONFIGS,
                        help="comma-separated COILSxVEHICLES values")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--instance-seed", type=int, default=7)
    parser.add_argument("--solver-seed", type=int, default=0)
    parser.add_argument("--warm-start", action="store_true",
                        help="use the model's soft greedy hints before solving")
    parser.add_argument("--symmetry", action="store_true",
                        help="enable trip permutation symmetry breaking (optional)")
    parser.add_argument("--incumbent", action="store_true",
                        help="add an objective cut from a replay-valid heuristic solution")
    parser.add_argument("--trip-cap", action="store_true",
                        help="also cap total trips at the heuristic incumbent count")
    parser.add_argument("--stall-limit", type=int, default=20,
                        help="heuristic watchdog limit used by --incumbent")
    parser.add_argument("--out", type=Path, default=RUNS_DIR / "scale_sweep.json")
    parser.add_argument("--resume", action="store_true",
                        help="reuse completed cases from --out with matching budget/workers/seeds")
    return parser.parse_args()


def parse_configs(text):
    out = []
    for raw in text.split(","):
        raw = raw.strip().lower()
        if not raw:
            continue
        coils, vehicles = raw.split("x")
        out.append((int(coils), int(vehicles)))
    if not out:
        raise ValueError("no configs supplied")
    return out


def run_case(coils, vehicles, args):
    instance = semi_real_instance(seed=args.instance_seed, n_coils=coils,
                                  n_vehicles=vehicles)
    incumbent, objective_cap, trip_cap, hint_solution = None, None, None, None
    if args.incumbent:
        hout = run_with_fallback(instance, seed=args.instance_seed,
                                 stall_limit=args.stall_limit)
        if hout["valid"]:
            hsol = hout["chosen"]["solution"]
            hint_solution = hsol
            objective_cap = scalar_objective(instance, hsol)
            trip_cap = len(hsol["trips"]) if args.trip_cap else None
            incumbent = {
                "source": "constructive_heuristic",
                "valid": True,
                "active_vehicles": hout["fleet"]["active"],
                "makespan": hout["stats"]["makespan"],
                "trips": len(hsol["trips"]),
                "objective_cap": objective_cap,
                "trip_cap": trip_cap,
            }
        else:
            incumbent = {"source": "constructive_heuristic", "valid": False,
                         "errors": hout["errors"][:3]}
    started = time.time()
    try:
        model = FullModel(instance, symmetry=args.symmetry)
        status, solution, _ = model.solve(limit=args.budget, workers=args.workers,
                                          seed=args.solver_seed,
                                          warm_start=args.warm_start,
                                          objective_cap=objective_cap,
                                          trip_cap=trip_cap,
                                          hint_solution=hint_solution)
        error = None
    except Exception as exc:
        status, solution = "BUILD_ERROR", None
        error = repr(exc)[:400]
    wall = round(time.time() - started, 1)

    if solution is None:
        replay = {"valid": False, "errors": [error or "no solution"]}
    else:
        replay = replay_full(instance, solution)

    record = {
        "coils": coils,
        "vehicles": vehicles,
        "status": status,
        "wall": wall,
        "budget": args.budget,
        "workers": args.workers,
        "instance_seed": args.instance_seed,
        "solver_seed": args.solver_seed,
        "warm_start": args.warm_start,
        "symmetry": args.symmetry,
        "restricted": trip_cap is not None,
        "hints_from_incumbent": hint_solution is not None,
        "incumbent": incumbent,
        "trips": 0 if solution is None else len(solution["trips"]),
        "completed": None if solution is None else solution["completed"],
        "replay_valid": replay["valid"],
        "replay_errors": replay.get("errors", [])[:8],
        "u3": None if solution is None else solution["u3"],
        "all_pass": solution is not None and replay["valid"],
        "error": error,
    }
    print(json.dumps({k: record[k] for k in (
        "coils", "vehicles", "status", "wall", "trips", "replay_valid",
        "all_pass", "error")}, ensure_ascii=False), flush=True)
    return record


def markdown(payload):
    lines = [
        "# Unified CP scale sweep",
        "",
        f"Generated: {payload['generated_at']}",
        "",
        "| coils | vehicles | status | wall (s) | trips | replay | all_pass |",
        "|---:|---:|---|---:|---:|:---:|:---:|",
    ]
    for row in payload["cases"]:
        lines.append(
            f"| {row['coils']} | {row['vehicles']} | {row['status']} | "
            f"{row['wall']:.1f} | {row['trips']} | "
            f"{'yes' if row['replay_valid'] else 'NO'} | "
            f"{'yes' if row['all_pass'] else 'NO'} |")
    lines += [
        "",
        f"- all replay-valid: **{payload['summary'].get('all_replay_valid', False)}**",
        f"- budget per case: {payload['summary']['budget']} s",
        f"- workers: {payload['summary']['workers']}",
        f"- warm start: {payload['summary'].get('warm_start', False)}",
        f"- symmetry breaking: {payload['summary'].get('symmetry', False)}",
        f"- heuristic incumbent cut: {payload['summary'].get('incumbent', False)}",
        f"- solution hints from incumbent: {payload['summary'].get('incumbent', False)}",
        f"- trip cap from incumbent: {payload['summary'].get('trip_cap', False)}",
        "",
    ]
    return "\n".join(lines)


def save(payload, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    out.with_suffix(".md").write_text(markdown(payload) + "\n")


def main():
    args = parse_args()
    configs = parse_configs(args.configs)
    reused = {}
    if args.resume and args.out.exists():
        previous = json.loads(args.out.read_text())
        for row in previous.get("cases", []):
            if (row.get("budget") == args.budget
                    and row.get("workers") == args.workers
                    and row.get("instance_seed") == args.instance_seed
                    and row.get("solver_seed") == args.solver_seed
                    and row.get("warm_start", False) == args.warm_start
                    and row.get("warm_start", False) == args.warm_start
                    and row.get("symmetry", False) == args.symmetry
                    and (row.get("incumbent") or {}).get("valid", False) == args.incumbent
                    and row.get("restricted", False) == args.trip_cap):
                reused[(row["coils"], row["vehicles"])] = row

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params": vars(args) | {"out": str(args.out),
                                "configs": [f"{c}x{v}" for c, v in configs]},
        "summary": {
            "budget": args.budget,
            "workers": args.workers,
            "warm_start": args.warm_start,
            "symmetry": args.symmetry,
            "incumbent": args.incumbent,
            "trip_cap": args.trip_cap,
            "case_count": len(configs),
        },
        "cases": [],
    }
    for coils, vehicles in configs:
        if (coils, vehicles) in reused:
            print(json.dumps({"reused": f"{coils}x{vehicles}"}, ensure_ascii=False),
                  flush=True)
            payload["cases"].append(reused[(coils, vehicles)])
        else:
            payload["cases"].append(run_case(coils, vehicles, args))
        payload["summary"]["all_replay_valid"] = all(
            row["replay_valid"] for row in payload["cases"])
        save(payload, args.out)

    payload["summary"]["all_replay_valid"] = all(
        row["replay_valid"] for row in payload["cases"])
    save(payload, args.out)
    print(json.dumps({"summary": payload["summary"], "out": str(args.out),
                      "markdown": str(args.out.with_suffix('.md'))},
                     ensure_ascii=False, indent=2))
    return 0 if payload["summary"]["all_replay_valid"] else 2


if __name__ == "__main__":
    sys.exit(main())