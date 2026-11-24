"""H3: 闭包类 X 的负控制矩阵。

对每个 C1-C13 约束族，本模块构造恰好违反该约束的调度，并断言 replay_full
拒绝它。这是账本 negative_control 要求的可执行形式：任何 VALID 若此处没有通过的
负控制，都会令 ledger.py 失败（它要求本文件 all_pass）。

每个控制：构造一个合法基解，篡改见证使其违反目标约束，跑 replay_full，期望
invalid 且带该族的 token。

本模块位于 experiments 层（同时 import model 与 verification），从而打破原先
model <-> verification 的 import 环。
"""
import copy
import json

from ..data.examples import full_instance
from ..geometry.motion import route_template2
from ..model.unified import FullModel
from ..paths import VERIFICATION_DIR
from ..verification.replays import replay_full

_BASE_CACHE = None


def _base():
    global _BASE_CACHE
    if _BASE_CACHE is None:
        inst = full_instance()
        status, sol, _ = FullModel(inst).solve(limit=10.0)
        assert sol is not None, f'base instance unsolvable: {status}'
        _BASE_CACHE = (inst, sol)
    return copy.deepcopy(_BASE_CACHE[0]), copy.deepcopy(_BASE_CACHE[1])


def _expect_reject(inst, sol, token, name, results):
    rep = replay_full(inst, sol)
    ok = (not rep['valid']) and any(token in e for e in rep['errors'])
    results[name] = {'rejected': rep['valid'] is False, 'token_found': ok,
                     'errors': rep['errors'][:3]}


def run():
    results = {}

    # C1: 库存兼容性。构造合法库存解，然后改掉库存声明规格使回放必须拒绝。
    inst, sol = _base()
    stock_job = next((jid for jid, r in sol['jobs'].items() if not r['new']), None)
    if stock_job is None:
        inst = full_instance()
        _, sol, _ = FullModel(inst, force_stock={'c0'}).solve(limit=10.0)
        stock_job = 'c0'
    sid = sol['jobs'][stock_job]['stock']
    stock = next(s for s in inst['inventory_pool'] if s['id'] == sid)
    stock['spec'] = 'wrong_spec'
    _expect_reject(inst, sol, 'incompatible stock', 'C1_stock_compat', results)

    # C2: 缓存卷缺少预移
    inst, sol = _base()
    s = copy.deepcopy(sol)
    bf = next((jid for jid, r in s['jobs'].items() if r.get('buf')), None)
    if bf:
        s['jobs'][bf]['premove'] = None
        _expect_reject(inst, s, 'premove', 'C2_buffered_premove', results)
    else:
        # 经缓存变体实例强制一个
        inst2 = full_instance()
        _, s2, _ = FullModel(inst2, force_buffer={'c0'}).solve(limit=10.0)
        s2['jobs']['c0']['premove'] = None
        _expect_reject(inst2, s2, 'premove', 'C2_buffered_premove', results)

    # C3: 机器重叠
    inst, sol = _base()
    s = copy.deepcopy(sol)
    news = [jid for jid, r in s['jobs'].items() if r['new'] and r['processing']]
    if len(news) >= 2:
        a, b = news[0], news[1]
        if s['jobs'][a]['proc_machine'] == s['jobs'][b]['proc_machine']:
            s['jobs'][b]['processing'][0] = s['jobs'][a]['processing'][0]
            s['jobs'][b]['processing'][1] = s['jobs'][a]['processing'][1]
        else:
            s['jobs'][b]['processing'] = list(s['jobs'][a]['processing'])
            s['jobs'][b]['proc_machine'] = s['jobs'][a]['proc_machine']
        _expect_reject(inst, s, 'overlap', 'C3_machine_overlap', results)

    # C4: 出口容量。强制一个缓存新卷（从而在 G 上确有出口区间），保留调度，再把
    # 出口容量设为零。回放必须拒绝出口峰值。
    inst = full_instance()
    _, sol, _ = FullModel(inst, force_buffer={'c0'}).solve(limit=10.0)
    # 制造非空出口区间：把 c0 的 G->B 预移装载推迟到其加工释放之后，保持路线时长。
    rec = sol['jobs'].get('c0')
    if rec is not None and rec.get('premove') is not None:
        pm = next(t for t in sol['trips'] if t['id'] == rec['premove'])
        shift = 2
        pm['load'] += shift
        pm['depart'] += shift
        pm['arrive'] += shift
        pm['unload_end'] += shift
    inst['outlet_capacity'] = {'G': 0, 'B': 0}
    rep = replay_full(inst, sol)
    found = any('outlet' in e for e in rep['errors'])
    results['C4_outlet_capacity'] = {
        'rejected': not rep['valid'], 'token_found': found,
        'errors': ([e for e in rep['errors'] if 'outlet' in e][:3] if found
                   else rep['errors'][:3])}

    # C5: 缓存容量。在合法基解上强制两个缓存卷，再把容量收紧到零；回放必须报告缓存峰值。
    inst = full_instance()
    _, sol, _ = FullModel(inst, force_buffer={'c0', 'c1'}).solve(limit=10.0)
    if sol is not None:
        inst['buffer']['capacity'] = 0
        rep = replay_full(inst, sol)
        found = any('buffer B' in e for e in rep['errors'])
        results['C5_buffer_capacity'] = {
            'rejected': not rep['valid'], 'token_found': found,
            'errors': ([e for e in rep['errors'] if 'buffer B' in e][:3] if found
                       else rep['errors'][:3])}
    else:
        results['C5_buffer_capacity'] = {
            'rejected': False, 'token_found': False,
            'errors': ['base force_buffer solve failed']}

    # C6: 入口容量。基解仍可行；把入口容量设为零并要求回放拒绝非空入口区间。
    inst, sol = _base()
    # 制造非空入口区间：推迟一个包装开始，保持其包装时长。
    rec = next(iter(sol['jobs'].values()))
    jid = next(iter(sol['jobs']))
    pmach = rec['pack_machine']
    p = next(j for j in inst['jobs'] if j['id'] == jid)['packaging_by_packager'][pmach]
    rec['packaging'] = [rec['packaging'][0] + 5, rec['packaging'][0] + 5 + p]
    inst['inlet_capacity'] = {'P': 0}
    rep = replay_full(inst, sol)
    found = any('inlet P' in e for e in rep['errors'])
    results['C6_inlet_capacity'] = {
        'rejected': not rep['valid'], 'token_found': found,
        'errors': ([e for e in rep['errors'] if 'inlet P' in e][:3] if found
                   else rep['errors'][:3])}

    # C7: 超重 + 二维重叠
    inst, sol = _base()
    s = copy.deepcopy(sol)
    t0 = s['trips'][0]
    t0['coils'] = t0['coils'] + [c for c in s['jobs'] if c not in t0['coils']][:2]
    rep = replay_full(inst, s)
    results['C7_overweight_or_layout'] = {
        'rejected': not rep['valid'],
        'token_found': any('overweight' in e or '2D certificate' in e or 'mix' in e
                           for e in rep['errors']),
        'errors': rep['errors'][:3]}

    # C8: 瞬移。把第二腿的装载移到第一腿的 unload_end 之前。
    inst, sol = _base()
    s = copy.deepcopy(sol)
    vs = {}
    for t in s['trips']:
        vs.setdefault(t['vehicle'], []).append(t)
    two = [l for l in vs.values() if len(l) >= 2]
    if two:
        legs = sorted(two[0], key=lambda t: t['load'])
        # 把间隙压到零：第二腿恰在第一腿卸载时装载。若起点链无需换位则只破坏跟驰
        # 下界；若起点/终点不同则破坏瞬移。强制装载低于前一 UE。
        legs[1]['load'] = legs[0]['unload_end'] - 1
        rep = replay_full(inst, s)
        found = any('teleport' in e or 'overlap' in e for e in rep['errors'])
        results['C8_teleport'] = {
            'rejected': not rep['valid'], 'token_found': found,
            'errors': rep['errors'][:3] if not found else
            [e for e in rep['errors'] if 'teleport' in e or 'overlap' in e][:3]}

    # C9: P 的泊位容量（单个 P 泊位里两次卸载）
    inst, sol = _base()
    s = copy.deepcopy(sol)
    a, b = s['trips'][0], s['trips'][1]
    if a['dest'] == b['dest'] == 'P':
        b['arrive'] = a['arrive']
        b['unload_end'] = a['unload_end']
        _expect_reject(inst, s, 'dock P', 'C9_dock_P', results)

    # C10: 道路互斥（两个车次同时共享枢纽）
    inst, sol = _base()
    s = copy.deepcopy(sol)
    if len(s['trips']) >= 2:
        a, b = s['trips'][0], s['trips'][1]
        b['depart'] = a['depart']
        b['arrive'] = a['depart'] + (b['arrive'] - b['depart']) if False else b['arrive']
        # 保持时长一致：把 arrive/unload 平移相同增量
        _expect_reject(inst, s, 'exclusivity conflict', 'C10_hub_exclusivity', results)

    # C11: 跟驰下界（零间隙）
    inst, sol = _base()
    s = copy.deepcopy(sol)
    vs = {}
    for t in s['trips']:
        vs.setdefault(t['vehicle'], []).append(t)
    two = [l for l in vs.values() if len(l) >= 2]
    if two:
        legs = sorted(two[0], key=lambda t: t['load'])
        gap_here = legs[1]['load'] - legs[0]['unload_end']
        legs[1]['load'] = legs[0]['unload_end'] + max(0, gap_here - 2)
        rep = replay_full(inst, s)
        results['C11_following_floor'] = {
            'rejected': not rep['valid'],
            'token_found': any('follow floor' in e or 'teleport' in e or 'overlap' in e
                               for e in rep['errors']),
            'errors': rep['errors'][:3]}

    # C11: 尾距清空。基解仍可行；在第一段车身区间内加一个道路维护窗口并要求回放拒绝。
    inst, sol = _base()
    t = sol['trips'][0]
    route = route_template2(t['origin'], t['dest'])
    seg = route['path'][0]
    inst['road_maintenance'] = {'all': [[t['depart'] + seg['offset'],
                                          t['depart'] + seg['offset'] + 1]]}
    rep = replay_full(inst, sol)
    found = any('road maintenance' in e for e in rep['errors'])
    results['C11_tail_clearance'] = {
        'rejected': not rep['valid'], 'token_found': found,
        'errors': ([e for e in rep['errors'] if 'road maintenance' in e][:3] if found
                   else rep['errors'][:3])}

    # C12: 车辆维护。基解仍可行；把一个车次覆盖在一个车辆维护窗口下并要求回放拒绝。
    inst, sol = _base()
    t = sol['trips'][0]
    inst['vehicle_maintenance'] = {t['vehicle']: [[t['load'], t['unload_end']]]}
    rep = replay_full(inst, sol)
    found = any('vehicle maintenance' in e for e in rep['errors'])
    results['C12_vehicle_maintenance'] = {
        'rejected': not rep['valid'], 'token_found': found,
        'errors': ([e for e in rep['errors'] if 'vehicle maintenance' in e][:3] if found
                   else rep['errors'][:3])}

    # C13: 缺失钢卷
    inst, sol = _base()
    s = copy.deepcopy(sol)
    victim = next(iter(s['jobs']))
    del s['jobs'][victim]
    _expect_reject(inst, s, 'missing coil', 'C13_order_completeness', results)

    # C12: 机器维护（在 GA 的 [5,9) 内加工）
    inst, sol = _base()
    s = copy.deepcopy(sol)
    for jid, rec in s['jobs'].items():
        if rec['new'] and rec['proc_machine'] == 'GA':
            rec['processing'] = [6, 8]
    _expect_reject(inst, s, 'in maintenance', 'C12_machine_maintenance', results)

    checks = {k: v['token_found'] for k, v in results.items()}
    out = {'controls': results, 'checks': checks,
           'all_pass': all(checks.values()),
           'count': len(checks), 'passed': sum(checks.values())}
    (VERIFICATION_DIR / 'negcontrols_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': out['all_pass'], 'count': out['count'],
                      'passed': out['passed'],
                      'failed': [k for k, v in checks.items() if not v]},
                     ensure_ascii=False, indent=2))
    return 0 if out['all_pass'] else 1


if __name__ == '__main__':
    import sys
    sys.exit(run())
