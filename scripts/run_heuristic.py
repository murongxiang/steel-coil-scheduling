#!/usr/bin/env python3
"""Run the constructive heuristic with fleet fallback, replay it, and save artifacts."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401: adds src/ to sys.path
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.experiments.gantt import render_gantt, save_solution
from steel_coil_scheduling.heuristic.runner import attempt_summary, run_with_fallback


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--vehicles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--machine-rule", choices=("spt", "edd", "atc"), default="spt")
    parser.add_argument("--vehicle-rule", choices=("nearest", "earliest_due", "max_load"),
                        default="nearest")
    parser.add_argument("--stall-limit", type=int, default=50,
                        help="consecutive no-progress iterations before failing fast")
    parser.add_argument("--no-fallback", action="store_true",
                        help="do not retry with the maximum feasible active fleet")
    parser.add_argument("--no-gantt", action="store_true")
    return parser.parse_args()


def unique_run_dir(base):
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = base / f"heuristic_{stamp}"
    suffix = 1
    while path.exists():
        path = base / f"heuristic_{stamp}_{suffix}"
        suffix += 1
    path.mkdir(parents=True)
    return path


def main():
    args = parse_args()
    instance = semi_real_instance(seed=args.seed, n_coils=args.coils,
                                  n_vehicles=args.vehicles)
    run_dir = unique_run_dir(Path(__file__).resolve().parents[1] / "artifacts" / "runs")

    outcome = run_with_fallback(
        instance,
        machine_rule=args.machine_rule,
        vehicle_rule=args.vehicle_rule,
        seed=args.seed,
        stall_limit=args.stall_limit,
        allow_fallback=not args.no_fallback,
    )
    chosen = outcome["chosen"]

    (run_dir / "instance.json").write_text(
        json.dumps(chosen["instance"], ensure_ascii=False, indent=2) + "\n")

    result = {
        "valid": outcome["valid"],
        "errors": outcome["errors"],
        "sim_seconds": round(outcome["sim_seconds"], 6),
        "replay_seconds": round(outcome["replay_seconds"], 6),
        "stats": outcome["stats"],
        "params": vars(args),
        "fleet": outcome["fleet"],
        "attempts": [attempt_summary(a) for a in outcome["attempts"]],
        "run_dir": str(run_dir),
    }

    if chosen["solution"] is not None:
        save_solution(chosen["instance"], chosen["solution"], run_dir / "solution.json")
        (run_dir / "replay.json").write_text(
            json.dumps(chosen["replay"], ensure_ascii=False, indent=2) + "\n")
        if not args.no_gantt:
            chart = render_gantt(chosen["instance"], chosen["solution"],
                                 run_dir / "gantt.png",
                                 title="Constructive heuristic schedule",
                                 narrow_labels=args.coils > 8)
            result["gantt_png"] = str(chart)
            result["gantt_pdf"] = str(chart.with_suffix(".pdf"))

    (run_dir / "meta.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if outcome["valid"] else 2


if __name__ == "__main__":
    sys.exit(main())