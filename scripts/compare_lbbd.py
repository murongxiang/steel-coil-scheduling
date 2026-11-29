#!/usr/bin/env python3
"""LBBD-RC pilot: 4 scales x N seeds, same 120 s budget as the other two methods.

Usage: PYTHONPATH=src:scripts python3 scripts/compare_lbbd.py [n_seeds] [scale]
Writes artifacts/runs/lbbd_rc/<scale>.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import _bootstrap  # noqa: F401

from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.heuristic.alns import tiers_of
from steel_coil_scheduling.model.unified import scalar_objective
from steel_coil_scheduling.verification.replays import replay_full
from lbbd_rc import run_lbbd

SCALES = {"6x2": (6, 2), "8x2": (8, 2), "10x3": (10, 3), "12x4": (12, 4)}
SEEDS = [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14, 20]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    only = sys.argv[2] if len(sys.argv) > 2 else None
    out_dir = Path("artifacts/runs/lbbd_rc")
    out_dir.mkdir(parents=True, exist_ok=True)
    for scale, (coils, veh) in SCALES.items():
        if only and scale != only:
            continue
        rows = []
        for seed in SEEDS[:n]:
            ins = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=veh)
            active = max_feasible_fleet(ins)
            inst = with_active_fleet(ins, active)
            o = run_lbbd(inst, total_budget=120.0, seed=seed, workers=1)
            row = {"scale": scale, "seed": seed, "n_vehicles": len(active),
                   "F": o["F"], "rounds": o["rounds"], "cuts": o["cuts"],
                   "seconds": o["seconds"]}
            if o["sol"] is not None:
                rep = replay_full(inst, o["sol"])
                row["replay_valid"] = rep["valid"]
                row["tiers"] = tiers_of(inst, o["sol"])
                row["F_check"] = scalar_objective(inst, o["sol"])
            rows.append(row)
            print(json.dumps(row), flush=True)
        (out_dir / f"{scale}.json").write_text(
            json.dumps({"scale": scale, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()