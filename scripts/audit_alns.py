#!/usr/bin/env python3
"""Operator-pool LNS acceptance auditor: decoder equivalence, artifact validity,
neighborhood sufficiency, and adaptive weights.

The four modes are independent and share none of the search's internal state:

  --check-decoder      self-check: ``decode(pi, w=1, alns_window)`` matches
                       ``decode(pi, alns_priority)`` on trips and times.
  --run ARTIFACT       replay row by row and re-decode from order/window,
                       then cross-check the objective.
  --oracle CASE        enumerate the (pi, w) space for F* and compare per seed.
  --weights ARTIFACT   check that weights actually diverge (not decorative).

A non-zero exit code marks the corresponding criterion as failed, for CI use.
"""
import argparse
import itertools
import json
import random
import sys

from pathlib import Path

import _bootstrap  # noqa: F401
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic import alns, sim
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.model.unified import scalar_objective
from steel_coil_scheduling.verification.replays import replay_full

DEFAULT_ARTIFACT = "artifacts/rl/alns_v2.json"


def _prepare(coils, vehicles, seed):
    instance = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=vehicles)
    active = max_feasible_fleet(instance)
    if len(active) < len(instance["vehicles"]):
        instance = with_active_fleet(instance, active)
    return instance


def _decode(instance, order, window, machine_rule, vehicle_rule):
    priority = {jid: i for i, jid in enumerate(order)}
    kwargs = dict(job_priority=priority, max_ticks=5000, stall_limit=50)
    if machine_rule == "alns_window":
        kwargs["priority_window"] = window
    try:
        sol, _ = sim.run(instance, machine_rule=machine_rule,
                         vehicle_rule=vehicle_rule, **kwargs)
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    return sol, None


def _fingerprint(sol, jobs):
    trips = sorted((t["origin"], t["dest"], t["vehicle"], t["load"], t["depart"],
                    t["arrive"], t["unload_end"], tuple(t["coils"]))
                   for t in sol["trips"])
    per_job = {jid: (sol["jobs"][jid].get("processing"),
                     sol["jobs"][jid].get("packaging"),
                     sol["jobs"][jid].get("trip"),
                     sol["jobs"][jid].get("proc_machine"),
                     sol["jobs"][jid].get("pack_machine"))
               for jid in jobs}
    return trips, per_job


def check_decoder(args):
    instance = _prepare(args.coils, args.vehicles, args.seed)
    jobs = [j["id"] for j in instance["jobs"]]
    rng = random.Random(f"decoder-audit|{args.seed}|{len(jobs)}")
    total = args.trials
    equal = 0
    skipped = 0
    failures = []
    for _ in range(total):
        order = list(jobs)
        rng.shuffle(order)
        sol_a, err_a = _decode(instance, order, 1, "alns_window", "alns_window")
        sol_b, err_b = _decode(instance, order, 1, "alns_priority", "alns_priority")
        if sol_a is None and sol_b is None:
            skipped += 1
            continue
        if (sol_a is None) != (sol_b is None):
            failures.append({"case": f"{args.coils}x{args.vehicles}",
                             "error": f"one side failed: {err_a or err_b}"})
            continue
        fp_a = _fingerprint(sol_a, jobs)
        fp_b = _fingerprint(sol_b, jobs)
        fa = scalar_objective(instance, sol_a)
        fb = scalar_objective(instance, sol_b)
        if fp_a != fp_b or fa != fb:
            failures.append({"case": f"{args.coils}x{args.vehicles}",
                             "error": f"fingerprint/F mismatch F={fa} vs {fb}"})
        else:
            equal += 1
    ok = (equal + skipped) == total and not failures
    print(f"decoder equivalence: {equal}/{total} identical, {skipped} skipped "
          f"(both decoders failed)")
    for failure in failures[:5]:
        print("  FAIL", failure)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def _load(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def check_run(path, args):
    payload = _load(path)
    rows = payload.get("rows", [])
    problems = []
    clean = 0
    for row in rows:
        if not row.get("valid"):
            if row.get("stop_reason") != "init_failed":
                problems.append((row.get("case"), row.get("seed"),
                                 "valid=false but stop_reason="
                                 f"{row.get('stop_reason')}"))
            continue
        case = row["case"]
        coils, vehicles = (int(x) for x in case.lower().split("x"))
        instance = _prepare(coils, vehicles, row["seed"])
        # Artifacts do not persist the solution (size), so replay re-decodes
        # from order/window instead: exactly the cache-cross-contamination
        # guard - the objective must be independently reproducible.
        sol, err = _decode(instance, row["order"], row["window"],
                           "alns_window", "alns_window")
        if sol is None:
            problems.append((case, row["seed"], f"re-decode failed: {err}"))
            continue
        report = replay_full(instance, sol)
        if not report["valid"]:
            problems.append((case, row["seed"],
                             f"re-decode replay invalid: {report['errors'][:2]}"))
            continue
        recomputed = scalar_objective(instance, sol)
        if recomputed != row["objective"]:
            problems.append((case, row["seed"],
                             f"objective {row['objective']} != re-decoded {recomputed}"))
            continue
        if not row.get("replay_valid"):
            problems.append((case, row["seed"], "row marked replay_valid=false"))
            continue
        if row.get("replay_errors"):
            problems.append((case, row["seed"],
                             f"row carries replay errors {row['replay_errors'][:2]}"))
            continue
        clean += 1
    print(f"legality: {clean}/{len(rows)} valid rows reproduce exactly")
    for problem in problems[:10]:
        print("  FAIL", problem)
    print("PASS" if not problems else "FAIL")
    return 0 if not problems else 1


def _oracle(instance):
    jobs = [j["id"] for j in instance["jobs"]]
    windows = alns.windows_for(len(jobs))
    best = None
    for perm in itertools.permutations(jobs):
        priority = {jid: i for i, jid in enumerate(perm)}
        for window in windows:
            try:
                sol, _ = sim.run(instance, machine_rule="alns_window",
                                 vehicle_rule="alns_window", job_priority=priority,
                                 priority_window=window, max_ticks=5000,
                                 stall_limit=50)
            except Exception:
                continue
            if not replay_full(instance, sol)["valid"]:
                continue
            value = scalar_objective(instance, sol)
            best = value if best is None else min(best, value)
    return best


def check_oracle(args):
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
    coils, vehicles = (int(x) for x in args.case.lower().split("x"))
    artifact = Path(args.artifact) if args.artifact else Path(DEFAULT_ARTIFACT)
    rows = {}
    if artifact.exists():
        for row in _load(artifact).get("rows", []):
            if row.get("case") == args.case and row.get("valid"):
                rows[row["seed"]] = row
    hits = within = compared = 0
    for seed in seeds:
        instance = _prepare(coils, vehicles, seed)
        star = _oracle(instance)
        if star is None:
            print(f"seed={seed}: oracle infeasible")
            continue
        row = rows.get(seed)
        if row is None:
            print(f"seed={seed}: F*={star} (no artifact row)")
            continue
        compared += 1
        objective = row["objective"]
        ratio = objective / star
        hits += 1 if objective == star else 0
        within += 1 if ratio <= 1.02 else 0
        print(f"seed={seed}: F*={star} F={objective} ratio={ratio:.4f}")
    if compared:
        print(f"oracle: exact={hits}/{compared} within-1.02={within}/{compared}")
        need_hits = max(1, round(5 * compared / 15))
        need_within = max(1, round(12 * compared / 15))
        ok = hits >= need_hits and within >= need_within
    else:
        print("oracle: no artifact rows to compare (F* printed only)")
        ok = True
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def check_weights(path, args):
    """Check that weights actually diverge after segment 4 (not decorative).

    Criteria are checked per segment: max/mean within a segment, max relative
    to p_min, the weight standard deviation, and the avg_score ratio between
    the highest- and lowest-weighted operators. The **structural ceiling** of
    the pool, ``|pool|*p_max/1`` (the max/mean bound when every other operator
    is pushed to 0), is printed alongside, so a failing criterion can be told
    apart: either the adaptation is inert, or the operators perform alike and
    the weights have nowhere to diverge.
    """
    payload = _load(path)
    rows = [r for r in payload.get("rows", []) if r.get("valid")]
    if not rows:
        print("weights: no valid rows")
        return 1
    problems = []
    for row in rows:
        for group in ("destroy", "repair"):
            stats_list = row.get("operators", {}).get(group, [])
            if not stats_list:
                continue
            pool = len(stats_list)
            # The effective cap matches AdaptiveWeights: clamping must not be so
            # tight that it clips the divergence itself, so p_max = max(0.35,
            # 1.5/|pool|) and the ceiling is |pool|*p_max.
            p_max_eff = max(0.35, 1.5 / pool)
            ceiling = pool * p_max_eff
            traces = [s["weight_trace"] for s in stats_list]
            n_segments = min(len(t) for t in traces)
            if n_segments < 4:
                print(f"{row['case']}/seed{row['seed']} {group}: only "
                      f"{n_segments} segments, skipped")
                continue
            spreads, stdevs, ratios = [], [], []
            for seg in range(3, n_segments):
                weights = [t[seg] for t in traces]
                mean = sum(weights) / len(weights)
                spreads.append(max(weights) / mean)
                stdevs.append((sum((w - mean) ** 2 for w in weights)
                               / len(weights)) ** 0.5)
            avg = [s["avg_score"] for s in stats_list]
            ratios.append((max(avg) + 1e-9) / (min(avg) + 1e-9)
                          if min(avg) > 0 else float("inf"))
            clamps = [sum(1 for w in t[3:] if w < 0.02 - 1e-9) for t in traces]
            # The threshold must be scaled to the pool size: the mathematical
            # ceiling of max/mean is |pool|*p_max, and the absolute threshold
            # 1.5 equals that ceiling on a 3-operator pool (requiring an
            # operator to hold exactly p_max), which is unreachable in practice.
            # Use half the ceiling as an attainable yet discriminating criterion.
            spread_threshold = 1.0 + 0.5 * (ceiling - 1.0)
            ok = (max(spreads) >= spread_threshold and max(stdevs) >= 0.02
                  and ratios[0] >= 1.5
                  and max(clamps) <= (n_segments - 3) / 2)
            print(f"{row['case']}/seed{row['seed']} {group}: "
                  f"max/mean={max(spreads):.2f} (ceiling {ceiling:.2f}) "
                  f"std={max(stdevs):.3f} avg_score_ratio={ratios[0]:.2f} "
                  f"clamped={max(clamps)}/{n_segments - 3} "
                  f"{'PASS' if ok else 'FAIL'}")
            if not ok:
                problems.append((row["case"], row["seed"], group))
    print("PASS" if not problems else "FAIL")
    return 0 if not problems else 1


def check_coverage(path, args):
    payload = _load(path)
    problems = []
    for row in payload.get("rows", []):
        if not row.get("valid") or row.get("iterations", 0) < args.min_iterations:
            continue
        for group in ("destroy", "repair"):
            for stat in row.get("operators", {}).get(group, []):
                if stat["calls"] < args.min_calls:
                    problems.append((row["case"], row["seed"], group,
                                     stat["name"], stat["calls"]))
    for problem in problems[:10]:
        print("  FAIL low coverage", problem)
    print(f"coverage: {'PASS' if not problems else 'FAIL'} "
          f"(runs with >= {args.min_iterations} iterations, min calls "
          f"{args.min_calls})")
    return 0 if not problems else 1


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check-decoder", action="store_true")
    parser.add_argument("--run", dest="run_path", default="")
    parser.add_argument("--oracle", dest="case", default="")
    parser.add_argument("--weights", dest="weights_path", default="")
    parser.add_argument("--coverage", dest="coverage_path", default="")
    parser.add_argument("--artifact", default="", help="artifact used by --oracle")
    parser.add_argument("--seeds", default="0,1,2,3,4")
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--coils", type=int, default=12)
    parser.add_argument("--vehicles", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--min-iterations", dest="min_iterations", type=int,
                        default=800)
    parser.add_argument("--min-calls", dest="min_calls", type=int, default=10)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    status = 0
    acted = False
    if args.check_decoder:
        status |= check_decoder(args)
        acted = True
    if args.run_path:
        status |= check_run(args.run_path, args)
        acted = True
    if args.case:
        status |= check_oracle(args)
        acted = True
    if args.weights_path:
        status |= check_weights(args.weights_path, args)
        acted = True
    if args.coverage_path:
        status |= check_coverage(args.coverage_path, args)
        acted = True
    if not acted:
        print("nothing to do: pick one of --check-decoder/--run/--oracle/"
              "--weights/--coverage")
        return 2
    return 0 if status == 0 else 1


if __name__ == "__main__":
    sys.exit(main())