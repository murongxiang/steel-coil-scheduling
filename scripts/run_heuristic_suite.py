#!/usr/bin/env python3
"""Run the reproducible heuristic acceptance matrix and write one summary artifact."""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401: adds src/ to sys.path
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.runner import run_with_fallback
from steel_coil_scheduling.paths import REPORTS_DIR

ACCEPTANCE_CASES = [(0, 4), (0, 6), (1, 4), (1, 6), (2, 4), (2, 6)]
STRESS_CASES = [(4, 6), (7, 6), (8, 6)]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--machine-rule", choices=("spt", "edd", "atc"), default="spt")
    parser.add_argument("--vehicle-rule", choices=("nearest", "earliest_due", "max_load"),
                        default="nearest")
    parser.add_argument("--stall-limit", type=int, default=50)
    parser.add_argument("--include-stress", action="store_true",
                        help="also run the extra seed 4/7/8 six-vehicle instances")
    parser.add_argument("--out", type=Path,
                        default=REPORTS_DIR / "heuristic_acceptance.json")
    return parser.parse_args()


def one_case(seed, vehicles, args, group):
    instance = semi_real_instance(seed=seed, n_coils=args.coils,
                                  n_vehicles=vehicles)
    outcome = run_with_fallback(
        instance,
        machine_rule=args.machine_rule,
        vehicle_rule=args.vehicle_rule,
        seed=seed,
        stall_limit=args.stall_limit,
    )
    fleet, stats = outcome["fleet"], outcome["stats"] or {}
    row = {
        "group": group,
        "seed": seed,
        "requested_vehicles": len(instance["vehicles"]),
        "active_vehicles": fleet["active_vehicles"],
        "idle_vehicles": fleet["idle_vehicles"],
        "active_count": fleet["active"],
        "valid": outcome["valid"],
        "makespan": stats.get("makespan"),
        "ticks": stats.get("ticks"),
        "trips": stats.get("trips"),
        "sim_seconds": round(outcome["sim_seconds"], 6),
        "replay_seconds": round(outcome["replay_seconds"], 6),
        "fallback_used": fleet["fallback_used"],
        "fallback_reason": fleet.get("fallback_reason"),
        "initial_parking_counts": fleet["initial_parking_counts"],
        "initial_parking_capacity": fleet["initial_parking_capacity"],
        "errors": outcome["errors"],
        "attempts": [
            {"label": a["label"], "valid": a["valid"],
             "sim_seconds": round(a["sim_seconds"], 6),
             "replay_seconds": round(a["replay_seconds"], 6)}
            for a in outcome["attempts"]
        ],
    }
    print(json.dumps({k: row[k] for k in (
        "group", "seed", "requested_vehicles", "active_count", "valid",
        "makespan", "sim_seconds", "fallback_used")}, ensure_ascii=False),
        flush=True)
    return row


def markdown(rows, summary):
    lines = [
        "# Heuristic acceptance matrix",
        "",
        f"Generated: {summary['generated_at']}",
        "",
        "| group | seed | requested | active | valid | makespan | sim (s) | fallback |",
        "|---|---:|---:|---:|:---:|---:|---:|:---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['group']} | {row['seed']} | {row['requested_vehicles']} | "
            f"{row['active_count']} | {'yes' if row['valid'] else 'NO'} | "
            f"{row['makespan']} | {row['sim_seconds']:.6f} | "
            f"{'yes' if row['fallback_used'] else 'no'} |")
    lines += [
        "",
        f"- all valid: **{summary['all_valid']}**",
        f"- acceptance valid: **{summary['acceptance_all_valid']}**",
        f"- stress valid: **{summary['stress_all_valid']}**",
        f"- max sim seconds: **{summary['max_sim_seconds']:.6f}**",
        "",
    ]
    return "\n".join(lines)


def main():
    args = parse_args()
    cases = [(s, v, "acceptance") for s, v in ACCEPTANCE_CASES]
    if args.include_stress:
        cases += [(s, v, "stress") for s, v in STRESS_CASES]

    rows = [one_case(seed, vehicles, args, group) for seed, vehicles, group in cases]
    acceptance = [r for r in rows if r["group"] == "acceptance"]
    stress = [r for r in rows if r["group"] == "stress"]
    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params": vars(args) | {"out": str(args.out)},
        "case_count": len(rows),
        "all_valid": all(r["valid"] for r in rows),
        "acceptance_all_valid": all(r["valid"] for r in acceptance),
        "stress_all_valid": all(r["valid"] for r in stress),
        "max_sim_seconds": max(r["sim_seconds"] for r in rows),
        "fallback_count": sum(1 for r in rows if r["fallback_used"]),
    }
    payload = {"summary": summary, "cases": rows}

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    md_path = args.out.with_suffix(".md")
    md_path.write_text(markdown(rows, summary) + "\n")

    print(json.dumps({"summary": summary, "json": str(args.out),
                      "markdown": str(md_path)}, ensure_ascii=False, indent=2))
    return 0 if summary["all_valid"] else 2


if __name__ == "__main__":
    sys.exit(main())