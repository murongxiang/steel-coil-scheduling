"""Tightness sweep: how scaling the promised lead time moves the three tiers.

Purpose: establish that the second, lexicographic tier is a real decision axis.
Default instances draw ``lead in [30, 90]`` (loose against H=240), so most
instances see zero tardiness and the U2 median collapses to 0. This script
scales only the lead time (``lead_scale``), leaving every other field and the
random stream untouched, and observes how U1 / U2 / U3 respond.

Usage:
  PYTHONPATH=src:scripts .venv/bin/python scripts/tightness_sweep.py \
      --case 12x4 --levels 1.0,0.7,0.4 --seeds 0,1,2,3,4,5 \
      --out artifacts/runs/tightness/tightness_12x4.json
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic import alns, sim
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.model.unified import scalar_objective
from steel_coil_scheduling.verification.replays import replay_full


def tiers(inst, sol):
    """Decompose the objective on the scalar_objective convention and report the share of tardy orders."""
    H = inst['H']
    U1 = U2 = 0
    late = 0
    for order in inst['orders']:
        end = max(sol['jobs'][j]['packaging'][1] for j in order['jobs'])
        on_time = end <= H
        tard = max(0, min(end, H) - order['due'])
        U1 += 0 if on_time else 1
        U2 += order['weight'] * (tard + inst['kappa'] * (0 if on_time else 1))
        late += 1 if end > order['due'] else 0
    u3 = sol.get('u3') or {}
    U3 = u3.get('clamped_total')
    if U3 is None:
        U3 = min(u3.get('total', 0), H)
    return {'U1': U1, 'U2': U2, 'U3': int(U3),
            'late_orders': late, 'orders': len(inst['orders'])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--case', default='12x4')
    ap.add_argument('--levels', default='1.0,0.7,0.4')
    ap.add_argument('--seeds', default=','.join(str(s) for s in range(6)))
    ap.add_argument('--alns-budget', type=int, default=3000)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    coils, vehicles = (int(x) for x in args.case.lower().split('x'))
    levels = [float(x) for x in args.levels.split(',')]
    seeds = [int(x) for x in args.seeds.split(',')]
    rows = []
    for level in levels:
        for seed in seeds:
            inst = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=vehicles,
                                     lead_scale=level)
            active = max_feasible_fleet(inst)
            if len(active) < len(inst['vehicles']):
                inst = with_active_fleet(inst, active)
            row = {'case': args.case, 'lead_scale': level, 'seed': seed,
                   'n_vehicles': len(inst['vehicles'])}
            t0 = time.perf_counter()
            sol, _ = sim.run(inst, machine_rule='spt', vehicle_rule='nearest',
                             max_ticks=5000, stall_limit=50)
            row['rule'] = (dict(tiers(inst, sol), obj=scalar_objective(inst, sol),
                                wall=round(time.perf_counter() - t0, 3))
                           if replay_full(inst, sol)['valid'] else None)
            t0 = time.perf_counter()
            res = alns.run_alns(inst, alns.AlnsConfig(seed=seed,
                                                     eval_budget=args.alns_budget))
            row['alns'] = (dict(tiers(inst, res.best_solution),
                                obj=res.best_objective, decodes=res.decodes,
                                wall=round(time.perf_counter() - t0, 3))
                           if res.valid else None)
            rows.append(row)
            print(json.dumps({k: row[k] for k in ('case', 'lead_scale', 'seed')}
                             | {'rule': row['rule'], 'alns': row['alns']},
                             ensure_ascii=False), flush=True)

    out = Path(args.out or f'artifacts/runs/tightness/tightness_{args.case}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'generated_at': datetime.now().isoformat(timespec='seconds'),
                               'params': vars(args), 'rows': rows},
                              ensure_ascii=False, indent=1) + '\n')
    print('WROTE', out)


if __name__ == '__main__':
    main()
