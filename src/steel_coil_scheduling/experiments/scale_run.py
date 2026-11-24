"""F5 规模运行：在半真实规模实例上跑总耦合模型 + 独立回放。

模型必须能构建、求解（预算内不要求最优）并通过规模上的独立回放。默认 12 卷 / 4
车；报告写入 scale_run.json。
"""
import json
import sys
import time

from ..data.generator import semi_real_instance
from ..model.unified import FullModel
from ..paths import RUNS_DIR
from ..verification.replays import replay_full


def main():
    n_coils = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    n_vehicles = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    budget = float(sys.argv[3]) if len(sys.argv) > 3 else 120.0
    inst = semi_real_instance(seed=7, n_coils=n_coils, n_vehicles=n_vehicles)
    t0 = time.time()
    try:
        model = FullModel(inst)
        status, sol, _ = model.solve(limit=budget)
    except Exception as e:            # 规模上的结构性失败本身也是可报告的结果
        out = {'build_or_solve_error': repr(e)[:400], 'all_pass': False,
               'wall': round(time.time() - t0, 1)}
        (RUNS_DIR / 'scale_run.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return
    wall = round(time.time() - t0, 1)
    rep = replay_full(inst, sol) if sol else {'valid': False, 'errors': ['no solution']}
    out = {'status': status, 'wall': wall,
           'scale': {'coils': len(inst['jobs']), 'vehicles': len(inst['vehicles']),
                     'trips': 0 if sol is None else len(sol['trips']),
                     'completed': None if sol is None else sol['completed']},
           'replay_valid': rep['valid'], 'errors': rep['errors'][:8],
           'u3': None if sol is None else sol['u3'],
           'all_pass': sol is not None and rep['valid']}
    (RUNS_DIR / 'scale_run.json').write_text(json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': status, 'wall': wall,
                      'scale': out['scale'], 'replay_valid': rep['valid'],
                      'all_pass': out['all_pass'],
                      'errors': rep['errors'][:5]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
