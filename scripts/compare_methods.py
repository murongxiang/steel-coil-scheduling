#!/usr/bin/env python3
"""Same-instance, same-replay comparison of unified CP against heuristics.

Methods:
  rule      constructive heuristic (spt / nearest)
  alns      priority-sequence ALNS on the same simulator
  unified   unified CP-SAT model at a fixed budget
All solutions are checked by replay_full and scored by the same lexicographic
scalar objective. Results are written as one JSON record per (case, seed).
"""
import argparse, json, sys, time
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic import sim
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.heuristic.runner import run_with_fallback
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.verification.replays import replay_full


def active_instance(inst):
    active = max_feasible_fleet(inst)
    if len(active) < len(inst['vehicles']):
        inst = with_active_fleet(inst, active)
    return inst


def eval_solution(inst, sol):
    if sol is None:
        return None
    rep = replay_full(inst, sol)
    if not rep['valid']:
        return None
    return scalar_objective(inst, sol)


def run_rule(inst, seed):
    out = run_with_fallback(inst, machine_rule='spt', vehicle_rule='nearest', seed=seed)
    return out['chosen']['solution'] if out['valid'] else None, out['sim_seconds'] + out['replay_seconds']


def run_alns(inst, seed, iterations, time_budget):
    """Operator-pool LNS (heuristic/alns.py).

    Solutions are (pi, window) pairs; the operator pool holds five destroy and
    three repair families with weights adapted to segment scores. The primary
    termination is the decode budget; ``time_budget`` is only a wall-clock
    safety valve, and on these scales the decode budget arrives first, so the
    trajectory of a given seed is reproducible (the ``deterministic`` field
    records whether the valve fired).
    """
    from steel_coil_scheduling.heuristic import alns
    t0 = time.perf_counter()
    cfg = alns.AlnsConfig(seed=seed, time_budget=float(time_budget))
    res = alns.run_alns(inst, cfg)
    wall = time.perf_counter() - t0
    meta = {'decodes': res.decodes, 'iterations': res.iterations,
            'stop_reason': res.stop_reason, 'deterministic': res.deterministic,
            'window': res.best_window}
    sol = res.best_solution if res.valid else None
    return sol, wall, meta


def run_unified(inst, seed, budget):
    t0 = time.perf_counter()
    model = FullModel(inst)
    status, sol, _ = model.solve(limit=budget, workers=1, seed=seed)
    wall = time.perf_counter() - t0
    obj = eval_solution(inst, sol) if sol is not None else None
    return sol, wall, status, obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', default='6x2,8x2,10x3,12x4')
    ap.add_argument('--seeds', default='0,1,2,3,4,5,6,7,9,10,11,12,13,14,20')
    ap.add_argument('--budget', type=float, default=120.0)
    ap.add_argument('--out', default='artifacts/runs/method_compare.json')
    args = ap.parse_args()

    rows = []
    for raw in args.cases.split(','):
        c, v = (int(x) for x in raw.lower().split('x'))
        for seed in (int(x) for x in args.seeds.split(',')):
            inst = active_instance(semi_real_instance(seed=seed, n_coils=c, n_vehicles=v))
            row = {'case': raw, 'seed': seed}
            # rule
            sol, t = run_rule(inst, seed)
            obj = eval_solution(inst, sol)
            row['rule'] = {'native_obj': obj, 'wall': round(t, 3), 'valid': obj is not None}
            # alns with the same budget
            sol, t, alns_meta = run_alns(inst, seed, 6, args.budget)
            obj = eval_solution(inst, sol)
            row['alns'] = {'native_obj': obj, 'wall': round(t, 3),
                           'valid': obj is not None, **alns_meta}
            # unified
            sol, t, status, obj = run_unified(inst, seed, args.budget)
            row['unified'] = {'native_obj': obj, 'wall': round(t, 3), 'status': status,
                              'valid': obj is not None}
            rows.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'generated_at': datetime.now().isoformat(timespec='seconds'),
                               'params': vars(args), 'rows': rows}, ensure_ascii=False, indent=2) + '\n')
    print('saved', out)


if __name__ == '__main__':
    sys.exit(main())
