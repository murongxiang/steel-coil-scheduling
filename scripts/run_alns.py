#!/usr/bin/env python3
"""Priority-sequence ALNS: ruin jobs, recreate by best insertion, full sim+replay."""
import argparse
import json
import math
import random
import sys
import time

from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic import sim
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.model.unified import scalar_objective
from steel_coil_scheduling.paths import ARTIFACTS_DIR
from steel_coil_scheduling.verification.replays import replay_full


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", default="6x2,12x4,16x4")
    parser.add_argument("--seeds", default="9")
    parser.add_argument("--iterations", type=int, default=6)
    parser.add_argument("--time-budget", type=float, default=0.0,
                        help="per-(case,seed) wall-clock budget in seconds; "
                             "overrides --iterations when >0")
    parser.add_argument("--ruin", type=int, default=2)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "rl" / "alns_baseline.json"))
    return parser.parse_args()


def evaluate(instance, order):
    priority = {jid: i for i, jid in enumerate(order)}
    try:
        sol, _ = sim.run(instance, machine_rule='alns_priority',
                         vehicle_rule='alns_priority', job_priority=priority,
                         max_ticks=5000, stall_limit=50)
        rep = replay_full(instance, sol)
        if not rep['valid']:
            return None
        return sol, scalar_objective(instance, sol)
    except Exception:
        return None




def repair_priority(instance, base_order):
    """Deterministically repair the priority sequence itself.

    Tries static-attribute orders first, then adjacent/rotation swaps of the
    due order.  No Graph solution and no random multi-start is used.
    """
    jobs = {j['id']: j for j in instance['jobs']}
    rel = {o['id']: o['release'] for o in instance['orders']}
    def release(jid):
        return rel[jobs[jid]['order']]
    variants = [
        ('release', sorted(jobs, key=lambda j: (release(j), jobs[j]['order']))),
        ('product', sorted(jobs, key=lambda j: (jobs[j]['product'], release(j)))),
        ('mass', sorted(jobs, key=lambda j: (-jobs[j]['mass'], release(j)))),
        ('processing', sorted(jobs, key=lambda j: (min(jobs[j]['processing_by_machine'].values(), default=0), j))),
        ('due_release', sorted(jobs, key=lambda j: (jobs[j]['order'], release(j)))),
    ]
    for label, order in variants:
        if evaluate(instance, order) is not None:
            return order, f'priority_{label}'
    # local priority repair: adjacent swaps and single-job rotations
    n = len(base_order)
    for i in range(n):
        for j in range(i + 1, min(n, i + 4)):
            cand = list(base_order)
            cand[i], cand[j] = cand[j], cand[i]
            if evaluate(instance, cand) is not None:
                return cand, 'priority_swap'
    for shift in range(1, n):
        cand = base_order[shift:] + base_order[:shift]
        if evaluate(instance, cand) is not None:
            return cand, 'priority_rotate'
    return None, 'unrepaired'

def main():
    args = parse_args()
    cases = []
    for raw in args.cases.split(','):
        c, v = (int(x) for x in raw.lower().split('x'))
        cases.append((c, v, raw))
    rows = []
    for seed in [int(x) for x in args.seeds.split(',')]:
        rng = random.Random(seed)
        for c, v, raw in cases:
            t0 = time.perf_counter()
            inst = semi_real_instance(seed=seed, n_coils=c, n_vehicles=v)
            active = max_feasible_fleet(inst)
            if len(active) < len(inst['vehicles']):
                inst = with_active_fleet(inst, active)
            due = {o['id']: o['due'] for o in inst['orders']}
            job_order = {j['id']: j['order'] for j in inst['jobs']}
            order = sorted(job_order, key=lambda jid: (due[job_order[jid]], jid))
            base = evaluate(inst, order)
            start_source = 'priority'
            if base is None:
                repaired, source = repair_priority(inst, order)
                if repaired is not None:
                    order = repaired
                    base = evaluate(inst, order)
                    start_source = source
            if base is None:
                rows.append({'case': raw, 'seed': seed, 'valid': False,
                             'errors': ['initial priority schedule invalid'],
                             'start_source': start_source})
                print(rows[-1], flush=True)
                continue
            best_sol, best_obj = base
            best_order = list(order)
            current = list(order)
            current_obj = best_obj
            max_it = args.iterations
            if args.time_budget > 0:
                max_it = 10 ** 9
            history = [{'iteration': 0, 'objective': best_obj, 'elapsed': 0.0}]
            for it in range(1, max_it + 1):
                if args.time_budget > 0 and time.perf_counter() - t0 > args.time_budget:
                    break
                if len(current) <= args.ruin:
                    break
                prev_current = list(current)
                ruined = rng.sample(current, args.ruin)
                partial = [j for j in current if j not in ruined]
                rebuilt = list(partial)
                for jid in ruined:
                    best_insert = None
                    for pos in range(len(rebuilt) + 1):
                        cand = rebuilt[:pos] + [jid] + rebuilt[pos:]
                        out = evaluate(inst, cand)
                        if out is None:
                            continue
                        if best_insert is None or out[1] < best_insert[2]:
                            best_insert = (cand, out[0], out[1])
                    if best_insert is None:
                        rebuilt.append(jid)
                    else:
                        rebuilt, sol, obj = best_insert
                        if obj < best_obj:
                            best_sol, best_obj = sol, obj
                current = rebuilt
                out = evaluate(inst, current)
                if out is not None and out[1] < best_obj:
                    best_sol, best_obj = out
                    best_order = list(current)
                # simulated annealing acceptance on the priority sequence
                if out is not None:
                    delta = out[1] - current_obj
                    temp = args.temperature * (1.0 - (it - 1) / max(1, args.iterations))
                    if delta <= 0 or (temp > 0 and rng.random() < math.exp(-delta / temp)):
                        current_obj = out[1]
                    else:
                        current = prev_current
                else:
                    current = prev_current
                history.append({'iteration': it, 'objective': best_obj,
                                'ruined': ruined,
                                'elapsed': round(time.perf_counter() - t0, 3)})
                print({'case': raw, 'seed': seed, 'iteration': it,
                       'objective': best_obj}, flush=True)
            rows.append({'case': raw, 'seed': seed, 'valid': True,
                         'objective': best_obj,
                         'start_source': start_source,
                         'order': best_order,
                         'makespan': best_sol['makespan'],
                         'history': history,
                         'seconds': round(time.perf_counter() - t0, 3),
                         'replay_valid': replay_full(inst, best_sol)['valid']})
    payload = {'generated_at': datetime.now().isoformat(timespec='seconds'),
               'params': vars(args), 'rows': rows}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    print(f'saved {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())