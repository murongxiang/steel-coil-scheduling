"""Operator-pool LNS ablation and baseline comparison.

Purpose: answer whether the adaptive weighting and the operator pool actually
matter. Each mechanism is switched off in isolation, and objectives are
compared on the same instances, the same active fleet, and the same decode
budget; a best-of-K static-rule baseline is included as the non-strawman
control.

Usage:
  PYTHONPATH=src:scripts .venv/bin/python scripts/ablate_alns.py \
      --config full --case 12x4 --seeds 0,1,2 --out artifacts/runs/ablate_full.json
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

# Each entry changes one dimension only; everything else keeps the reference defaults.
CONFIGS = {
    'full': {},
    'rho0': {'rho': 0.0},                            # weights degenerate to a uniform roulette (adaptive off)
    'single_repair': {'repair_pool': ('greedy',)},   # a single repair operator
    'single_destroy': {'destroy_pool': ('random',)}, # a single destroy operator
    'no_window': {'window_set': (1,)},               # priority window off (pure pi)
}

MACHINE_RULES = ('spt', 'edd', 'atc')
VEHICLE_RULES = ('nearest', 'earliest_due', 'max_load')


def prepare(coils, vehicles, seed):
    inst = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=vehicles)
    active = max_feasible_fleet(inst)
    if len(active) < len(inst['vehicles']):
        inst = with_active_fleet(inst, active)
    return inst


def tiers(inst, F):
    """Invert F into (U1, U2, U3) using the same coefficients as scalar_objective."""
    B, A = alns.lexical_scalar(inst) if hasattr(alns, 'lexical_scalar') else (None, None)
    from steel_coil_scheduling.model.unified import lexical_scalar
    B, A = lexical_scalar(inst)
    return F // A, (F % A) // B, (F % A) % B


def best_of_k(inst):
    best = None
    for mk in MACHINE_RULES:
        for vk in VEHICLE_RULES:
            try:
                sol, _ = sim.run(inst, machine_rule=mk, vehicle_rule=vk,
                                 max_ticks=5000, stall_limit=50)
            except Exception:
                continue
            if not replay_full(inst, sol)['valid']:
                continue
            F = scalar_objective(inst, sol)
            if best is None or F < best['F']:
                best = {'F': F, 'machine_rule': mk, 'vehicle_rule': vk}
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, choices=sorted(CONFIGS) + ['best_of_k'])
    ap.add_argument('--case', default='12x4')
    ap.add_argument('--seeds', default=','.join(str(s) for s in range(15)))
    ap.add_argument('--eval-budget', type=int, default=0, help='0 selects the scale default')
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    coils, vehicles = (int(x) for x in args.case.lower().split('x'))
    rows = []
    for seed in (int(s) for s in args.seeds.split(',')):
        inst = prepare(coils, vehicles, seed)
        t0 = time.perf_counter()
        bk = best_of_k(inst)
        if args.config == 'best_of_k':
            rows.append({'config': 'best_of_k', 'case': args.case, 'seed': seed,
                         'F': bk['F'] if bk else None,
                         'tiers': list(tiers(inst, bk['F'])) if bk else None,
                         'machine_rule': bk['machine_rule'] if bk else None,
                         'vehicle_rule': bk['vehicle_rule'] if bk else None,
                         'n_vehicles': len(inst['vehicles']),
                         'seconds': round(time.perf_counter() - t0, 2)})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
            continue

        cfg = alns.AlnsConfig(seed=seed, eval_budget=args.eval_budget, **CONFIGS[args.config])
        res = alns.run_alns(inst, cfg)
        payload = {'config': args.config, 'case': args.case, 'seed': seed,
                   'F': res.best_objective if res.valid else None,
                   'tiers': list(tiers(inst, res.best_objective)) if res.valid else None,
                   'replay_valid': bool(res.valid and replay_full(inst, res.best_solution)['valid']),
                   'iterations': res.iterations, 'decodes': res.decodes,
                   'invalid_candidates': getattr(res, 'invalid_candidates', None),
                   'stop_reason': getattr(res, 'stop_reason', None),
                   'baseline_F': bk['F'] if bk else None,
                   'n_vehicles': len(inst['vehicles']),
                   'seconds': round(time.perf_counter() - t0, 2)}
        # Record the late-segment weight dispersion of destroy/repair operators
        # to see whether convergence actually used the adaptive weights.
        for group in ('destroy', 'repair'):
            stats = (res.operator_stats or {}).get(group) or []
            traces = [s.get('weight_trace') or [] for s in stats]
            if traces and all(traces):
                last = [t[-1] for t in traces]
                mean = sum(last) / len(last)
                payload[f'{group}_spread'] = round(max(last) / mean, 3) if mean else None
                payload[f'{group}_last'] = [round(v, 4) for v in last]
        rows.append(payload)
        print(json.dumps(payload, ensure_ascii=False), flush=True)

    out = Path(args.out or f'artifacts/runs/ablate_{args.config}_{args.case}.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'generated_at': datetime.now().isoformat(timespec='seconds'),
                               'params': vars(args), 'rows': rows}, ensure_ascii=False, indent=1))
    print('WROTE', out)


if __name__ == '__main__':
    main()
