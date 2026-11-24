"""Phase 3 小规模精确基准。

两个基准，之后用以判定 CP 系统与价值标签：
  * 全信息下的离线最优，用穷举枚举交叉验证，使 CP 最优是被证实而非被假设。
  * 情景树非预期最优：共享相同已揭示历史的情景之间共享决策，只在揭示之后分叉，
    从而得到正确的非预期价值标签。完美信息最优给出远见差距。

两者都使用精确算术或 OPTIMAL CP，并复现既有 exact_references.reposition_tree
夹具（1/2 vs 1）作为 sanity 锚点。
"""
from fractions import Fraction as Frac
from itertools import permutations, product

from ..data.contract import changeover_cost
from ..model.machine import MachineStageModel
from ..paths import VERIFICATION_DIR
from .closure import _job, _inst


def earliest_fit(start, dur, windows):
    """返回使 [t, t+dur) 不与任何维护窗口重叠的最小 t >= start。"""
    while True:
        hit = next(((a, b) for a, b in windows if start < b and a < start + dur), None)
        if hit is None:
            return start
        start = hit[1]


def _schedule(instance, proc_of, pack_of, proc_seq, pack_seq):
    data = {j['id']: j for j in instance['jobs']}
    rel = {o['id']: o['release'] for o in instance['orders']}
    maint = instance.get('maintenance', {})
    init = instance.get('machine_initial_product', {})
    proc_end = {}
    for machine, seq in proc_seq.items():
        t, prev = 0, init.get(machine)
        for jid in seq:
            j = data[jid]
            dur = j['processing_by_machine'][machine]
            sw = changeover_cost(instance, 'G', prev, j['product']) if prev is not None else 0
            est = max(rel[j['order']], t + sw)
            s = earliest_fit(est, dur, maint.get('machine:' + machine, []))
            proc_end[jid] = s + dur
            t, prev = s + dur, j['product']
    objective = 0
    for machine, seq in pack_seq.items():
        t, prev = 0, init.get(machine)
        for jid in seq:
            j = data[jid]
            dur = j['packaging_by_packager'][machine]
            sw = changeover_cost(instance, 'P', prev, j['product']) if prev is not None else 0
            ready = proc_end.get(jid, rel[j['order']])
            s = earliest_fit(max(ready, t + sw), dur, maint.get('machine:' + machine, []))
            objective += s + dur
            t, prev = s + dur, j['product']
    return objective


def brute_force_machine(instance):
    """在机器选择与排序上穷举，求包装完成之和的最小值。"""
    jobs = instance['jobs']
    proc_opts = [j['eligible_machines'] if not j.get('initial_stock_id') else [None] for j in jobs]
    pack_opts = [j['eligible_packagers'] for j in jobs]
    best = None
    for proc_pick in product(*proc_opts):
        for pack_pick in product(*pack_opts):
            proc_of = {jobs[k]['id']: proc_pick[k] for k in range(len(jobs))}
            pack_of = {jobs[k]['id']: pack_pick[k] for k in range(len(jobs))}
            proc_groups, pack_groups = {}, {}
            for jid, mc in proc_of.items():
                if mc is not None:
                    proc_groups.setdefault(mc, []).append(jid)
            for jid, mc in pack_of.items():
                pack_groups.setdefault(mc, []).append(jid)
            proc_perms = [[(m, list(p)) for p in permutations(js)] for m, js in proc_groups.items()]
            pack_perms = [[(m, list(p)) for p in permutations(js)] for m, js in pack_groups.items()]
            for pc in product(*proc_perms) if proc_perms else [()]:
                for kc in product(*pack_perms) if pack_perms else [()]:
                    obj = _schedule(instance, proc_of, pack_of, dict(pc), dict(kc))
                    best = obj if best is None else min(best, obj)
    return best


def na_value(node):
    """共享节点决策的情景树逆向归纳最优。"""
    if node['type'] == 'leaf':
        return node['payoff']
    if node['type'] == 'decision':
        return max(na_value(c) for c in node['children'].values())
    return sum(p * na_value(c) for p, c in node['children'])


def clairvoyant_value(scenarios):
    """完美信息最优：每个已揭示情景选各自最优动作。"""
    return sum(p * max(pay.values()) for p, pay in scenarios)


def reposition_fixture():
    """exact_references.reposition_tree 夹具转为通用树。"""
    completion = [[7, 9, 8], [9, 7, 8]]  # 动作 B0,B1,waitP 的 ready+4
    horizon, actions = 7, ['B0', 'B1', 'waitP']
    idx = {a: k for k, a in enumerate(actions)}

    def payoff(s, a):
        return Frac(int(completion[s][idx[a]] <= horizon))

    root = {'type': 'decision', 'children': {
        a: {'type': 'chance', 'children': [
            (Frac(1, 2), {'type': 'leaf', 'payoff': payoff(s, a)}) for s in range(2)]}
        for a in actions}}
    labels = {a: na_value(root['children'][a]) for a in actions}  # 承诺到 a 的价值
    scenarios = [(Frac(1, 2), {a: payoff(s, a) for a in actions}) for s in range(2)]
    return {'na': na_value(root), 'clairvoyant': clairvoyant_value(scenarios),
            'action_value_labels': {a: str(v) for a, v in labels.items()}}


def main():
    checks, detail = {}, {}
    co2 = {'G': {'0': {'0': 0, '1': 2}, '1': {'0': 2, '1': 0}},
           'P': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}}}
    co0 = {'G': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}},
           'P': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}}}
    init0 = {'G0': 0, 'G1': 0, 'P0': 0, 'P1': 0}

    # 离线最优：CP 的 OPTIMAL 必须等于小实例上的穷举枚举。
    cases = {
        'switch_single_machine': _inst(
            [_job('j0', 0, ['G0'], 2, ['P0'], 2),
             _job('j1', 1, ['G0'], 2, ['P0'], 2)], co2, init0),
        'heterogeneous_two_machines': _inst(
            [_job('j0', 0, ['G0', 'G1'], 2, ['P0', 'P1'], 2),
             _job('j1', 1, ['G0', 'G1'], 3, ['P0', 'P1'], 2)], co2, init0),
        'maintenance_case': _inst(
            [_job('j0', 0, ['G0', 'G1'], 2, ['P0'], 2)], co0, init0,
            {'machine:G0': [[0, 20]]}),
    }
    offline = {}
    for name, inst in cases.items():
        st, sol, _ = MachineStageModel(inst).solve(limit=10.0)
        brute = brute_force_machine(inst)
        offline[name] = {'status': st, 'cp': None if sol is None else sol['objective'], 'brute': brute}
        checks[f'offline_{name}'] = st == 'OPTIMAL' and sol['objective'] == brute
    detail['offline'] = offline

    # 情景树非预期最优复现已知夹具。
    fx = reposition_fixture()
    checks['na_equals_half'] = fx['na'] == Frac(1, 2)
    checks['clairvoyant_equals_one'] = fx['clairvoyant'] == Frac(1)
    checks['foresight_gap_positive'] = fx['clairvoyant'] > fx['na']
    detail['scenario_tree'] = {'na': str(fx['na']), 'clairvoyant': str(fx['clairvoyant']),
                               'labels': fx['action_value_labels']}

    out = {'checks': checks, 'all_pass': all(checks.values()), 'detail': detail}
    (VERIFICATION_DIR / 'benchmarks_verification.json').write_text(
        __import__('json').dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(__import__('json').dumps(
        {'all_pass': out['all_pass'], 'failed': [k for k, v in checks.items() if not v],
         'detail': detail}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
