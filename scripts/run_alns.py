#!/usr/bin/env python3
"""Operator-pool LNS command-line entry (thin wrapper): argument parsing and
output handling only; all search logic lives in heuristic/alns.

Each (case, seed) first normalizes the fleet via ``max_feasible_fleet`` /
``with_active_fleet``, then runs one search on the normalized instance.
Feasibility is decided independently by :func:`replays.replay_full` and the
objective by :func:`model.unified.scalar_objective`; neither is recomputed here.

Legacy flags keep a semantic mapping: ``--iterations`` -> iteration cap (the
decode budget is the primary termination; this is the fallback), ``--ruin`` ->
upper bound on the destroy size, ``--temperature`` -> multiple of T0/B
(0 selects the default 1.5).
"""
import argparse
import json
import sys
import time

from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic import alns
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.paths import ARTIFACTS_DIR
from steel_coil_scheduling.verification.replays import replay_full


def repair_priority(instance, base_order, windows=None):
    """Legacy entry point: find a replay-valid (pi, w) for a static attribute order.

    Used by exploratory drivers to turn a statically ranked order into a
    decodable starting point. The contract returns ``(order, source)`` or
    ``(None, 'unrepaired')`` on failure; the implementation delegates to
    :func:`alns.initial_incumbent` (static orders x W(n), with adjacent-swap
    and rotation fallbacks on base_order), so there is no second starting-point
    logic.
    """
    evaluator = alns.Evaluator(instance, alns.AlnsConfig(cache_limit=64))
    found = alns.initial_incumbent(instance, evaluator, windows=windows)
    if found is not None:
        return found[0], 'priority_window'
    n = len(base_order)
    for i in range(n):
        for j in range(i + 1, min(n, i + 4)):
            cand = list(base_order)
            cand[i], cand[j] = cand[j], cand[i]
            for window in (windows or alns.windows_for(n)):
                if evaluator(cand, window) is not None:
                    return cand, 'priority_swap'
    for shift in range(1, n):
        cand = list(base_order[shift:]) + list(base_order[:shift])
        for window in (windows or alns.windows_for(n)):
            if evaluator(cand, window) is not None:
                return cand, 'priority_rotate'
    return None, 'unrepaired'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", default="6x2,12x4,16x4",
                        help="comma-separated list of <coils>x<vehicles>")
    parser.add_argument("--seeds", default="9", help="comma-separated instance seeds")
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "rl" / "alns_v2.json"))
    # Legacy flags (kept for compatibility)
    parser.add_argument("--iterations", type=int, default=5000,
                        help="iteration cap (fallback; the primary termination is the decode budget of --eval-budget)")
    parser.add_argument("--time-budget", type=float, default=0.0,
                        help="per-(case,seed) wall-clock safety valve in seconds; when >0 the row is marked "
                             "deterministic=false because the clock enters the termination rule")
    parser.add_argument("--ruin", type=int, default=3,
                        help="upper bound on the destroy size (caps k in D1/D2/D3)")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="multiple of T0/B; 0 selects the default 1.5 (T0 = 1.5*(H+2))")
    parser.add_argument("--seed", type=int, default=None,
                        help="search RNG seed; defaults to the instance seed (neither reads the clock)")
    # Current parameters
    parser.add_argument("--eval-budget", type=int, default=0,
                        help="decode budget; 0 selects the scale default (n<=12: 20000, else 15000)")
    parser.add_argument("--window", default="",
                        help="comma-separated window set; defaults to W(n)={1,2,3,ceil(n/2),n}")
    parser.add_argument("--seg", "--segment", dest="segment", type=int, default=0,
                        help="segment length: iterations for n<=12 (default 100), else decodes (default 2000)")
    parser.add_argument("--rho", type=float, default=0.10, help="weight smoothing coefficient")
    parser.add_argument("--stall", type=int, default=0,
                        help="consecutive non-improving threshold; 0 selects max(250, 4*100)")
    parser.add_argument("--sigma", default="33,9,13",
                        help="segment rewards sigma_1,sigma_2,sigma_3 (new best / improved incumbent / accepted plateau move)")
    parser.add_argument("--include-baseline-incumbent", action="store_true",
                        help="enter the constructive SPT order as an additional initial candidate "
                             "(its (pi,w) counterpart is the SPT ranking with w=n)")
    parser.add_argument("--operators-stats", action="store_true",
                        help="print per-operator calls, decodes, average score, and weights to stdout")
    parser.add_argument("--telemetry", choices=("full", "minimal"), default="full",
                        help="minimal skips writing segments and history")
    return parser.parse_args(argv)


def _parse_cases(raw):
    cases = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        coils, vehicles = (int(x) for x in chunk.lower().split("x"))
        cases.append((coils, vehicles, chunk))
    return cases


def _parse_ints(raw):
    return [int(x) for x in raw.split(",") if x.strip()]


def _make_config(args, n_coils, seed, sigma):
    windows = tuple(_parse_ints(args.window)) if args.window else ()
    return alns.AlnsConfig(
        eval_budget=args.eval_budget,
        max_iterations=args.iterations,
        stall=args.stall,
        time_budget=args.time_budget,
        seed=seed,
        ruin=args.ruin,
        window_set=windows,
        rho=args.rho,
        segment=args.segment,
        sigma=sigma,
        t0_factor=args.temperature if args.temperature > 0 else 1.5,
        include_baseline_incumbent=args.include_baseline_incumbent,
    )


def _row(instance, case, seed, result, replay, seconds, args):
    """Flatten an AlnsResult into one table row: legacy keys kept, new keys appended."""
    row = {
        "case": case,
        "seed": seed,
        "valid": bool(result.valid),
        "objective": result.best_objective,
        "tiers": result.tiers,
        "makespan": (result.best_solution or {}).get("makespan"),
        "baseline_objective": result.baseline.get("objective"),
        "baseline_valid": bool(result.baseline.get("valid")),
        "order": list(result.best_perm),
        "window": result.best_window,
        "replay_valid": bool(replay.get("valid")),
        "replay_errors": list(replay.get("errors") or []),
        "iterations": result.iterations,
        "decodes": result.decodes,
        "invalid_candidates": result.invalid_candidates,
        "reheats": result.reheats,
        "stop_reason": result.stop_reason,
        "seeded_with_baseline": bool(result.seeded_with_baseline),
        "seconds": round(seconds, 3),
        "deterministic": bool(result.deterministic),
        "start_source": result.start_source,
        "init_objective": result.init_objective,
        "operators": result.operator_stats,
        "segments": result.segments if args.telemetry == "full" else [],
        "history": result.history if args.telemetry == "full" else [],
    }
    if not result.valid:
        row["errors"] = list(result.errors) or ["no replay-valid initial solution"]
    return row


def run_case(instance, case, seed, args, sigma):
    config = _make_config(args, len(instance["jobs"]), seed, sigma)
    started = time.perf_counter()
    result = alns.run_alns(instance, config)
    seconds = time.perf_counter() - started
    if result.best_solution is None:
        replay = {"valid": False, "errors": ["no solution produced"]}
    else:
        replay = replay_full(instance, result.best_solution)
    return _row(instance, case, seed, result, replay, seconds, args)


def main(argv=None):
    args = parse_args(argv)
    sigma = tuple(_parse_ints(args.sigma))
    if len(sigma) != 3:
        raise SystemExit("--sigma must be three comma-separated integers")
    cases = _parse_cases(args.cases)
    seeds = _parse_ints(args.seeds)
    rows = []
    for seed in seeds:
        for coils, vehicles, case in cases:
            instance = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=vehicles)
            active = max_feasible_fleet(instance)
            if len(active) < len(instance["vehicles"]):
                instance = with_active_fleet(instance, active)
            row = run_case(instance, case, seed, args, sigma)
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("case", "seed", "valid", "objective",
                                                  "baseline_objective", "iterations",
                                                  "decodes", "stop_reason", "seconds")},
                             ensure_ascii=False), flush=True)
            if args.operators_stats:
                for group in ("destroy", "repair"):
                    for stat in row["operators"].get(group, []):
                        print(f"  {group:7s} {stat['name']:10s} calls={stat['calls']:5d} "
                              f"dec={stat['decodes']:6d} avg={stat['avg_score']:.2f} "
                              f"w={stat['weight']:.3f} trace={[round(x, 3) for x in stat['weight_trace']]}",
                              flush=True)

    # The metadata must record the effective cap, not the nominal argument:
    # AdaptiveWeights raises p_max to max(p_max, 1.5/|pool|), so the 3-operator
    # repair pool gets 0.5 rather than 0.35.
    p_max_repair = max(0.35, 1.5 / 3.0)
    p_max_destroy = max(0.35, 1.5 / 5.0)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params": {
            "cases": args.cases,
            "seeds": args.seeds,
            "eval_budget": args.eval_budget,
            "max_iterations": args.iterations,
            "stall": args.stall,
            "rho": args.rho,
            "segment": args.segment,
            "sigma": list(sigma),
            "p_min": 0.02,
            "p_max_repair": p_max_repair,
            "p_max_destroy": p_max_destroy,
            "ruin": args.ruin,
            "destroy_pool": ["random", "expensive", "shaw", "block", "window"],
            "repair_pool": ["greedy", "regret2", "random"],
            "window_set": _parse_ints(args.window) if args.window else "W(n)",
            "temperature": {"t0_factor": args.temperature if args.temperature > 0 else 1.5,
                            "t_end_factor": 0.02},
            "seed": args.seed,
            "include_baseline_incumbent": args.include_baseline_incumbent,
            "time_budget": args.time_budget,
            "telemetry": args.telemetry,
            "algorithm": "alns-v2",
            "solution_representation": "(pi, window) decoded by sim.run(alns_window)",
            "termination": "decode budget (n<=12: 20000, else 15000) > iterations "
                           "(5000) > stall (max(250,400), 2 reheats)",
            "determinism": "single rng seeded by (seed|n x m|alns-v2); clock only "
                           "in seconds/history unless --time-budget > 0",
        },
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())