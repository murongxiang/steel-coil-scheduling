"""ALNS 消融与基线对照。

目的：回答「adaptive 与 large 是否真的成立」这一审稿问题。把每个机制单独关掉，
在同一实例、同一活跃车队、同一解码预算下比较目标值；并给出 best-of-K 静态规则
基线（审稿人要求的“不是稻草人”的对照）。

用法：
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

# 每个条目只改一个维度，其余保持论文默认口径。
CONFIGS = {
    'full': {},
    'rho0': {'rho': 0.0},                            # 权重退化为均匀轮盘（关掉自适应）
    'single_repair': {'repair_pool': ('greedy',)},   # 只剩一个修复算子
    'single_destroy': {'destroy_pool': ('random',)}, # 只剩一个毁坏算子
    'no_window': {'window_set': (1,)},               # 关掉优先级窗口（退化为纯 pi）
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
    """把 F 反解成 (U1, U2, U3)，与 scalar_objective 用的是同一组系数。"""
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
    ap.add_argument('--eval-budget', type=int, default=0, help='0 = 按规模默认')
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
        # 收敛是否真在自适应：记录 destroy/repair 的末段权重离散度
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
