#!/usr/bin/env python3
"""Full comparison table: objective, U1/U2/completed, trips, replay, wall."""
import json, sys, random, time
from datetime import datetime
from pathlib import Path
import _bootstrap  # noqa
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic import sim
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.heuristic.runner import run_with_fallback
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.verification.replays import replay_full


def active(inst):
    a = max_feasible_fleet(inst)
    return with_active_fleet(inst, a) if len(a) < len(inst['vehicles']) else inst


def metrics(inst, sol, wall):
    if sol is None:
        return None
    rep = replay_full(inst, sol)
    if not rep['valid']:
        return None
    H = inst['H']
    U1 = U2 = 0
    for o in inst['orders']:
        end = max(sol['jobs'][j]['packaging'][1] for j in o['jobs'])
        done = end <= H
        U1 += 0 if done else 1
        U2 += o.get('weight', 1.0) * (max(0, min(end, H) - o['due']) + inst.get('kappa', 0) * (0 if done else 1))
    return {'obj': scalar_objective(inst, sol), 'U1': U1, 'U2': round(U2, 3),
            'completed': sum(1 for o in inst['orders']
                             if max(sol['jobs'][j]['packaging'][1] for j in o['jobs']) <= H),
            'orders': len(inst['orders']), 'trips': len(sol['trips']),
            'wall': round(wall, 2)}


def rule(inst, seed):
    t = time.perf_counter()
    out = run_with_fallback(inst, machine_rule='spt', vehicle_rule='nearest', seed=seed)
    w = time.perf_counter() - t
    return (out['chosen']['solution'] if out['valid'] else None), w


def alns(inst, seed, budget):
    rng = random.Random(seed); t0 = time.perf_counter()
    due = {o['id']: o['due'] for o in inst['orders']}
    jo = {j['id']: j['order'] for j in inst['jobs']}
    cur = sorted(jo, key=lambda j: (due[jo[j]], j))
    def ev(order):
        pr = {j: i for i, j in enumerate(order)}
        try:
            s, _ = sim.run(inst, machine_rule='alns_priority', vehicle_rule='alns_priority',
                           job_priority=pr, max_ticks=5000, stall_limit=50)
        except Exception:
            return None
        if not replay_full(inst, s)['valid']:
            return None
        return s, scalar_objective(inst, s)
    base = ev(cur)
    if base is None:
        return None, time.perf_counter() - t0
    best_s, best_o = base
    while time.perf_counter() - t0 < budget:
        if len(cur) <= 2:
            break
        ruined = rng.sample(cur, 2)
        rebuilt = [j for j in cur if j not in ruined]
        for jid in ruined:
            b = None
            for pos in range(len(rebuilt) + 1):
                cand = rebuilt[:pos] + [jid] + rebuilt[pos:]
                o = ev(cand)
                if o and (b is None or o[1] < b[2]):
                    b = (cand, o[0], o[1])
            if b is None:
                rebuilt.append(jid)
            else:
                rebuilt, s, ob = b
                if ob < best_o:
                    best_s, best_o = s, ob
        o = ev(rebuilt)
        if o:
            if o[1] < best_o:
                best_s, best_o = o
            cur = rebuilt
    return best_s, time.perf_counter() - t0


def unified(inst, seed, budget):
    t = time.perf_counter()
    m = FullModel(inst)
    st, sol, _ = m.solve(limit=budget, workers=1, seed=seed)
    w = time.perf_counter() - t
    return sol, w, st


def main():
    cases = [(6,2),(8,2),(10,3),(12,4),(16,4)]
    seeds = [0,1,2,3,4]
    budget = 60.0
    out_path = Path('artifacts/runs/method_metrics.json')
    rows = []
    done = set()
    if out_path.exists():
        try:
            prev = json.loads(out_path.read_text())
            rows = prev.get('rows', [])
            done = {(r['case'], r['seed']) for r in rows}
        except Exception:
            rows, done = [], set()
    for c, v in cases:
        for s in seeds:
            key = (f'{c}x{v}', s)
            if key in done:
                continue
            inst = active(semi_real_instance(seed=s, n_coils=c, n_vehicles=v))
            row = {'case': f'{c}x{v}', 'seed': s}
            sol, w = rule(inst, s); row['rule'] = metrics(inst, sol, w)
            sol, w = alns(inst, s, budget); row['alns'] = metrics(inst, sol, w)
            sol, w, st = unified(inst, s, budget); row['unified'] = metrics(inst, sol, w)
            if row['unified']: row['unified']['status'] = st
            rows.append(row)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps({'rows': rows}, ensure_ascii=False, indent=2) + '\n')
            print(json.dumps({'case': row['case'], 'seed': s,
                              'rule': (row['rule'] or {}).get('obj'),
                              'alns': (row['alns'] or {}).get('obj'),
                              'unified': (row['unified'] or {}).get('obj')}), flush=True)
    out_path.write_text(json.dumps({'generated_at': datetime.now().isoformat(timespec='seconds'),
                                    'params': {'cases': cases, 'seeds': seeds, 'budget': budget},
                                    'rows': rows}, ensure_ascii=False, indent=2) + '\n')
    print('saved', out_path)

if __name__ == '__main__':
    sys.exit(main())
