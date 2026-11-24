"""One heuristic attempt plus the auditable fleet fallback policy."""
import time

from steel_coil_scheduling.heuristic.fleet import (
    initial_fleet_report,
    max_feasible_fleet,
    with_active_fleet,
)
from steel_coil_scheduling.heuristic.sim import run
from steel_coil_scheduling.verification.replays import replay_full


def attempt_fleet(instance, machine_rule, vehicle_rule, seed, stall_limit, label):
    """Run one fleet attempt; a stalled simulation is a normal failed attempt."""
    started = time.perf_counter()
    try:
        solution, stats = run(instance, machine_rule=machine_rule,
                              vehicle_rule=vehicle_rule, seed=seed,
                              stall_limit=stall_limit)
    except RuntimeError as exc:
        return {
            "label": label,
            "instance": instance,
            "solution": None,
            "stats": None,
            "replay": None,
            "valid": False,
            "errors": [f"{type(exc).__name__}: {exc}"],
            "sim_seconds": time.perf_counter() - started,
            "replay_seconds": 0.0,
        }
    sim_seconds = time.perf_counter() - started
    replay_started = time.perf_counter()
    replay = replay_full(instance, solution)
    replay_seconds = time.perf_counter() - replay_started
    return {
        "label": label,
        "instance": instance,
        "solution": solution,
        "stats": stats,
        "replay": replay,
        "valid": replay["valid"],
        "errors": replay.get("errors", []),
        "sim_seconds": sim_seconds,
        "replay_seconds": replay_seconds,
    }


def attempt_summary(attempt):
    return {
        "label": attempt["label"],
        "active_vehicles": [v["id"] for v in attempt["instance"]["vehicles"]],
        "valid": attempt["valid"],
        "errors": attempt["errors"],
        "sim_seconds": round(attempt["sim_seconds"], 6),
        "replay_seconds": round(attempt["replay_seconds"], 6),
        "stats": attempt["stats"],
    }


def _fallback_reason(requested_report, full_attempt):
    over = requested_report["overcommitted_initial_nodes"]
    if over:
        parts = [f"{node}={count}/{requested_report['initial_parking_capacity'][node]}"
                 for node, count in sorted(over.items())]
        return "initial parking over capacity: " + ", ".join(parts)
    return "full fleet failed: " + (full_attempt["errors"][0]
                                    if full_attempt["errors"] else "unknown error")


def run_with_fallback(instance, machine_rule="spt", vehicle_rule="nearest",
                      seed=0, stall_limit=50, allow_fallback=True):
    """Run full fleet first; retry with the largest feasible active fleet on failure."""
    requested_ids = [v["id"] for v in instance["vehicles"]]
    requested_report = initial_fleet_report(instance, requested_ids)

    attempts = [attempt_fleet(instance, machine_rule, vehicle_rule, seed,
                              stall_limit, "full")]
    chosen = attempts[0]
    if not chosen["valid"] and allow_fallback:
        feasible_ids = max_feasible_fleet(instance)
        if len(feasible_ids) < len(requested_ids):
            active_instance = with_active_fleet(instance, feasible_ids)
            fallback = attempt_fleet(active_instance, machine_rule, vehicle_rule,
                                     seed, stall_limit, "max_feasible_fleet")
            attempts.append(fallback)
            if fallback["valid"]:
                chosen = fallback

    chosen_ids = [v["id"] for v in chosen["instance"]["vehicles"]]
    fleet = initial_fleet_report(instance, chosen_ids)
    fleet["fallback_attempted"] = len(attempts) > 1
    fleet["fallback_used"] = chosen_ids != requested_ids
    if fleet["fallback_attempted"]:
        fleet["fallback_reason"] = _fallback_reason(requested_report, attempts[0])

    return {
        "valid": chosen["valid"],
        "errors": chosen["errors"],
        "sim_seconds": chosen["sim_seconds"],
        "replay_seconds": chosen["replay_seconds"],
        "stats": chosen["stats"],
        "chosen": chosen,
        "fleet": fleet,
        "attempts": attempts,
    }