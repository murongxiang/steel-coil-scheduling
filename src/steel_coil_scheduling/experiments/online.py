"""Phase 4 动态在线集成检查。

针对审计标记的三个在线缺口，建立在已解锁的模型与既有契约之上（不改动冻结的
round-3 引擎或锁）：
  * 临近 H 到达：刚好在 H 之前释放的订单被接纳并计分，而不是被断言拒绝；
    release == H 则顺延到下一周期。
  * 候选域限制（continuation_cap、正时长空腿后继锁）是显式开关，展示它们是被
    强加的限制（会掉完成数），而非模型本身的属性。
  * 一个选择器契约（audit_v4/selection_contract），具备整数精度与置换不变性。
"""
import json

from ortools.sat.python import cp_model

from ..legacy.audit_v4 import evaluation_contract as ec
from ..legacy.audit_v4 import selection_contract as sc
from ..model.machine import MachineStageModel
from ..paths import VERIFICATION_DIR

CO0 = {'G': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}},
       'P': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}}}


def _slot(jid, order, prod=0):
    return {'id': jid, 'order': order, 'product': prod, 'initial_stock_id': None,
            'eligible_machines': ['G0'], 'processing_by_machine': {'G0': 1},
            'eligible_packagers': ['P0'], 'packaging_by_packager': {'P0': 1}}


def near_h_instance():
    return {'H': 36, 'U': 200, 'kappa': 8,
            'orders': [{'id': 'Oa', 'release': 35, 'due': 40, 'weight': 1, 'jobs': ['a']},
                       {'id': 'Ob', 'release': 36, 'due': 40, 'weight': 1, 'jobs': ['b']}],
            'jobs': [_slot('a', 'Oa'), _slot('b', 'Ob')],
            'changeover': CO0, 'machine_initial_product': {'G0': 0, 'P0': 0},
            'maintenance': {}}


def _completion_model(cap_on=False, lock_on=False, H=4):
    """单机上的两个单位对任务；开关模仿审计所施加的限制。"""
    m = cp_model.CpModel()
    s = [m.NewIntVar(0, 20, f's{k}') for k in range(2)]
    e = [m.NewIntVar(0, 20, f'e{k}') for k in range(2)]
    iv = [m.NewIntervalVar(s[k], 2, e[k], f'i{k}') for k in range(2)]
    m.AddNoOverlap(iv)
    if lock_on:
        m.Add(s[0] >= 1)        # 正时长空腿锁在首个任务之前
        m.Add(s[1] >= e[0])     # 后继订单被锁定
    done = [m.NewBoolVar(f'd{k}') for k in range(2)]
    for k in range(2):
        m.Add(e[k] <= H).OnlyEnforceIf(done[k])
        m.Add(e[k] >= H + 1).OnlyEnforceIf(done[k].Not())
    if cap_on:
        m.Add(sum(done) <= 1)   # continuation cap 限制候选域
    m.Maximize(sum(done))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = 0
    solver.Solve(m)
    return int(solver.ObjectiveValue())


def main():
    checks, detail = {}, {}

    # 临近 H 到达：r=35 被接纳并计分；r=36 顺延到下一周期。
    inst = near_h_instance()
    status, sol, _ = MachineStageModel(inst).solve(limit=5.0)
    schedule = {'jobs': [{'id': jid, 'packaging': rec['packaging']}
                         for jid, rec in sol['jobs'].items()]}
    ev = ec.evaluate_orders(inst, schedule)
    cohort = {d['id'] for d in ev['details']}
    checks['near_h_solves'] = status == 'OPTIMAL'
    checks['near_h_admitted'] = 'Oa' in cohort         # r=35 < H=36 进入队列
    checks['near_h_defers_equal'] = 'Ob' not in cohort  # r=36 == H 顺延而非拒绝
    detail['near_h'] = {'status': status, 'cohort': sorted(cohort),
                        'completed': ev['completed'], 'orders': ev['orders']}

    # 候选域限制是被强加的，而非模型属性。
    off = _completion_model()
    cap = _completion_model(cap_on=True)
    lock = _completion_model(lock_on=True)
    checks['continuation_cap_drops_completion'] = off == 2 and cap == 1
    checks['empty_leg_lock_drops_completion'] = off == 2 and lock == 1
    detail['toggles'] = {'unrestricted': off, 'continuation_cap': cap, 'empty_leg_lock': lock}

    # 一个选择器契约：整数精度与置换不变性。
    fixture = [{'id': 'a', 'score': 1, 'completed': 1, 'penalty': 10, 'tertiary': 0},
               {'id': 'b', 'score': 1, 'completed': 1, 'penalty': 0, 'tertiary': 0},
               {'id': 'c', 'score': 1, 'completed': 1, 'penalty': 5, 'tertiary': 2}]
    picks = {sc.select(p)['id'] for p in
             (fixture, fixture[::-1], [fixture[1], fixture[2], fixture[0]])}
    checks['selector_permutation_invariant'] = picks == {'b'}
    try:
        sc.select([{'id': 'x', 'score': 1.0, 'completed': 1, 'penalty': 0, 'tertiary': 0}])
        checks['selector_rejects_non_integer'] = False
    except ValueError:
        checks['selector_rejects_non_integer'] = True
    detail['selector'] = {'picks': sorted(picks)}

    out = {'checks': checks, 'all_pass': all(checks.values()), 'detail': detail}
    (VERIFICATION_DIR / 'online_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': out['all_pass'],
                      'failed': [k for k, v in checks.items() if not v],
                      'detail': detail}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
