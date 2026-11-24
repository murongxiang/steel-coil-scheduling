#!/usr/bin/env python3
"""Exhaustive ruin oracle: at each step evaluate every job pair."""
import argparse, itertools, json, random, sys, time
from pathlib import Path

import _bootstrap  # noqa: F401
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_rl_alns_ruin import evaluate, random_run, ruin_and_recreate
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.paths import ARTIFACTS_DIR


def initial(inst):
    due = {o['id']: o['due'] for o in inst['orders']}
    order = sorted([j['id'] for j in inst['jobs']],
                   key=lambda j: (due[next(x['order'] for x in inst['jobs']
                                            if x['id'] == j)], j))
    e = evaluate(inst, order)
    return (order, e[0], e[1]) if e else None


def oracle(inst, iterations):
    init = initial(inst)
    if init is None: return None
    current, sol, best = init; repairs = 0
    for _ in range(iterations):
        pairs = list(itertools.combinations(range(len(current)), 2))
        step = None
        for a, b in pairs:
            rebuilt, s, o = ruin_and_recreate(inst, current, [current[a], current[b]])
            repairs += 1
            if s is not None and (step is None or o < step[2]):
                step = (rebuilt, s, o)
        if step is None: break
        current, sol, o = step; best = min(best, o)
    return {'objective': best, 'repairs': repairs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cases', default='12x4')
    ap.add_argument('--seeds', default='10,11')
    ap.add_argument('--iterations', type=int, default=2)
    ap.add_argument('--rng', type=int, default=1)
    ap.add_argument('--out', default=str(ARTIFACTS_DIR / 'rl' / 'alns_oracle.json'))
    args = ap.parse_args()
    rows = []
    for raw in args.cases.split(','):
        c, v = (int(x) for x in raw.lower().split('x'))
        for seed in [int(x) for x in args.seeds.split(',')]:
            inst = semi_real_instance(seed=seed, n_coils=c, n_vehicles=v)
            active = max_feasible_fleet(inst)
            if len(active) < len(inst['vehicles']): inst = with_active_fleet(inst, active)
            t = time.perf_counter(); o = oracle(inst, args.iterations); dt = time.perf_counter()-t
            if o is None: rows.append({'case': raw, 'seed': seed, 'valid': False}); continue
            rr = [random_run(inst, o['repairs'], 2, random.Random(8000+i))
                  for i in range(args.rng)]
            rr = [x for x in rr if x is not None]
            row = {'case': raw, 'seed': seed, 'valid': True,
                   'oracle_objective': o['objective'], 'repairs': o['repairs'],
                   'random_equal_repair_mean': sum(rr)/len(rr) if rr else None,
                   'random_equal_repair_runs': rr,
                   'oracle_seconds': round(dt, 3)}
            rows.append(row); print(row, flush=True)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'rows': rows}, indent=2) + '\n')
    print(f'saved {out}')


if __name__ == '__main__': sys.exit(main())
