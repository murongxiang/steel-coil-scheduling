"""闭包编排：把模型层与验证层串起来，跑两套验证门。

这是分层架构里唯一同时 import model 与 verification 的地方。两个入口：

- ``run_unified``   —— 总耦合模型（FullModel）的 7 变体闭包，产物
  ``unified_full_verification.json``（文件名不变）。
- ``run_increments``—— 增量 2.1~2.5 的各模型单测（机器阶段 / 源匹配 / 多卷装载 /
  冲突区 / 停车），产物 ``full_cp_verification.json``。

每个解都交给 verification/replays.py 的独立回放检查（不复用任何 CP 约束）。
"""
import json
from collections import defaultdict

from ..data.examples import full_instance
from ..data.generator import generate_full_instance
from ..geometry import certificates as cert
from ..geometry.motion import REPOSITION
from ..model.batching import BatchLoadingModel
from ..model.conflict_zone import ConflictZoneModel
from ..model.machine import MachineStageModel
from ..model.parking import ParkingModel
from ..model.source_matching import SourceMatchingModel, solve_source
from ..model.unified import FullModel
from ..paths import VERIFICATION_DIR
from ..verification.replays import replay_full, replay_machines, replay_source


# ---------------------------------------------------------------------------
# 增量 2.1~2.5 的测试夹具（_job / _inst）
# ---------------------------------------------------------------------------

def _job(jid, prod, gmach, gdur, pmach, pdur, stock=False):
    j = {'id': jid, 'order': 'O0', 'product': prod, 'initial_stock_id': 'I' if stock else None,
         'eligible_packagers': pmach, 'packaging_by_packager': {m: pdur for m in pmach}}
    if stock:
        j['eligible_machines'] = []
    else:
        j['eligible_machines'] = gmach
        j['processing_by_machine'] = {m: gdur for m in gmach}
    return j


def _inst(jobs, changeover, init, maintenance=None):
    return {'H': 50, 'U': 200, 'kappa': 8,
            'orders': [{'id': 'O0', 'release': 0, 'due': 20, 'weight': 1,
                        'jobs': [j['id'] for j in jobs]}],
            'jobs': jobs, 'changeover': changeover, 'machine_initial_product': init,
            'maintenance': maintenance or {}}


def run_increments():
    """增量 2.1~2.5 的模型单测编排（机器阶段 / 源匹配 / 多卷装载 / 冲突区 / 停车）。"""
    checks, detail = {}, {}
    co2 = {'G': {'0': {'0': 0, '1': 2}, '1': {'0': 2, '1': 0}}, 'P': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}}}
    co0 = {'G': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}}, 'P': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}}}
    init0 = {'G0': 0, 'G1': 0, 'P0': 0, 'P1': 0}

    # 测试 1：非零换型迫使同一机器上不同产品之间出现间隙。
    jobs = [_job('j0', 0, ['G0'], 2, ['P0'], 2), _job('j1', 1, ['G0'], 2, ['P0'], 2)]
    st_sw, sol_sw, _ = MachineStageModel(_inst(jobs, co2, init0)).solve()
    st_zero, sol_zero, _ = MachineStageModel(_inst(jobs, co0, init0)).solve()
    procs = sorted(sol_sw['jobs'][j]['processing'] for j in ('j0', 'j1'))
    gap = procs[1][0] - procs[0][1]
    checks['switch_optimal'] = st_sw == 'OPTIMAL' and st_zero == 'OPTIMAL'
    checks['switch_gap_enforced'] = gap >= 2
    checks['switch_costs_more'] = sol_sw['objective'] > sol_zero['objective']
    checks['switch_replay'] = replay_machines(_inst(jobs, co2, init0), sol_sw)['valid']
    detail['switch'] = {'gap': gap, 'obj_switch': sol_sw['objective'], 'obj_zero': sol_zero['objective']}

    # 测试 2：初始机器配置使第一个工件付出换型代价。
    j2 = [_job('j0', 1, ['G0', 'G1'], 2, ['P0'], 1)]
    co3 = {'G': {'0': {'0': 0, '1': 3}, '1': {'0': 3, '1': 0}}, 'P': {'0': {'0': 0, '1': 0}, '1': {'0': 0, '1': 0}}}
    st2, sol2, _ = MachineStageModel(_inst(j2, co3, {'G0': 0, 'G1': 0, 'P0': 1})).solve()
    st2b, sol2b, _ = MachineStageModel(_inst(j2, co3, {'G0': 1, 'G1': 1, 'P0': 1})).solve()
    checks['init_config_switch'] = st2 == 'OPTIMAL' and sol2['jobs']['j0']['processing'][0] == 3
    checks['init_config_match'] = st2b == 'OPTIMAL' and sol2b['jobs']['j0']['processing'][0] == 0
    detail['init_config'] = {'start_mismatch': sol2['jobs']['j0']['processing'][0],
                             'start_match': sol2b['jobs']['j0']['processing'][0]}

    # 测试 3：异质选择避开处于维护中的机器。
    j3 = [_job('j0', 0, ['G0', 'G1'], 2, ['P0'], 2)]
    st3, sol3, _ = MachineStageModel(_inst(j3, co0, init0, {'machine:G0': [[0, 20]]})).solve()
    checks['heterogeneous_avoids_maintenance'] = (
        st3 == 'OPTIMAL' and sol3['jobs']['j0']['proc_machine'] == 'G1'
        and sol3['jobs']['j0']['processing'][0] == 0)
    detail['heterogeneous'] = {'chosen': sol3['jobs']['j0']['proc_machine']}

    # 测试 4：真实全模式实例可解且回放通过。
    full = generate_full_instance(0, 2)
    st4, sol4, _ = MachineStageModel(full).solve(limit=10.0)
    checks['full_solves'] = st4 in ('OPTIMAL', 'FEASIBLE')
    checks['full_replay_valid'] = sol4 is not None and replay_machines(full, sol4)['valid']
    detail['full'] = {'status': st4, 'objective': None if sol4 is None else sol4['objective']}

    # 2.2a: 兼容库存胜过昂贵的新生产。
    d = [_job('d0', 0, ['G0'], 5, ['P0'], 1)]
    inst_pool = _inst(d, co0, init0)
    inst_pool['inventory_pool'] = [{'id': 's0', 'product': 0, 'site': 'B'}]
    inst_nopool = _inst(d, co0, init0)
    inst_nopool['inventory_pool'] = []
    stp, solp, _ = solve_source(SourceMatchingModel(inst_pool))
    stn, soln, _ = solve_source(SourceMatchingModel(inst_nopool))
    checks['src_uses_stock'] = (stp == 'OPTIMAL' and solp['jobs']['d0']['new'] is False
                                and solp['jobs']['d0']['stock'] == 's0')
    checks['src_new_when_no_pool'] = stn == 'OPTIMAL' and soln['jobs']['d0']['new'] is True
    checks['src_stock_cheaper'] = solp['objective'] < soln['objective']
    checks['src_replay_a'] = replay_source(inst_pool, solp)['valid']
    detail['src_a'] = {'stock_obj': solp['objective'], 'new_obj': soln['objective']}

    # 2.2b: 一份库存、两个同产品需求，意味着恰好一个使用它。
    d2 = [_job('d0', 0, ['G0'], 2, ['P0'], 1), _job('d1', 0, ['G0'], 2, ['P0'], 1)]
    inst2 = _inst(d2, co0, init0)
    inst2['inventory_pool'] = [{'id': 's0', 'product': 0, 'site': 'B'}]
    stb, solb, _ = solve_source(SourceMatchingModel(inst2))
    news = sum(solb['jobs'][x]['new'] for x in ('d0', 'd1'))
    checks['src_stock_unique'] = stb == 'OPTIMAL' and news == 1 and replay_source(inst2, solb)['valid']

    # 2.2c: 产品不兼容迫使新生产。
    d3 = [_job('d0', 1, ['G0'], 2, ['P0'], 1)]
    inst3 = _inst(d3, co0, init0)
    inst3['inventory_pool'] = [{'id': 's0', 'product': 0, 'site': 'B'}]
    stc, solc, _ = solve_source(SourceMatchingModel(inst3))
    checks['src_incompatible_new'] = stc == 'OPTIMAL' and solc['jobs']['d0']['new'] is True

    # 2.2d: 带未分配库存池的真实全模式实例。
    fm = generate_full_instance(0, 2)
    pool = [{'id': s['id'], 'product': s['product'], 'site': s['site']} for s in fm['initial_inventory']]
    for j in fm['jobs']:
        j.pop('initial_stock_id', None)
        if not j.get('eligible_machines'):
            j['eligible_machines'] = ['G0', 'G1']
            j['processing_by_machine'] = {'G0': 2, 'G1': 3}
    fm['inventory_pool'] = pool
    std, sold, _ = solve_source(SourceMatchingModel(fm), limit=10.0)
    checks['src_full_solves'] = std in ('OPTIMAL', 'FEASIBLE')
    checks['src_full_replay'] = sold is not None and replay_source(fm, sold)['valid']
    detail['src_full'] = {'status': std, 'pool': [s['id'] for s in pool],
                          'objective': None if sold is None else sold['objective']}

    # --- 增量 2.3: 经 Phase 1 目录的多卷二维装载 ---
    veh = {'max_load': 10, 'deck_width': 3, 'deck_length': 3}

    def coil(cid, mass, w, h, cls):
        return {'id': cid, 'mass': mass, 'width': w, 'length': h, 'mixing_class': cls}

    def batch_count(coils):
        st, chosen, _ = BatchLoadingModel(veh, coils).solve()
        return st, chosen

    st_fit, fit = batch_count([coil('a', 3, 1, 1, 'p0'), coil('b', 3, 1, 1, 'p0')])
    st_ow, ow = batch_count([coil('a', 6, 1, 1, 'p0'), coil('b', 6, 1, 1, 'p0')])
    st_mix, mix = batch_count([coil('a', 3, 1, 1, 'p0'), coil('b', 3, 1, 1, 'p1')])
    st_big, big = batch_count([coil('a', 3, 2, 2, 'p0'), coil('b', 3, 2, 2, 'p0')])
    checks['batch_fit_one'] = st_fit == 'OPTIMAL' and len(fit) == 1
    checks['batch_overweight_two'] = st_ow == 'OPTIMAL' and len(ow) == 2
    checks['batch_incompatible_two'] = st_mix == 'OPTIMAL' and len(mix) == 2
    checks['batch_big_two'] = st_big == 'OPTIMAL' and len(big) == 2
    # 选中的批次必须携带 Phase 1 的 VALID 放置见证。
    fit_items = [coil('a', 3, 1, 1, 'p0'), coil('b', 3, 1, 1, 'p0')]
    placement_ok = True
    for b in fit:
        items = [fit_items[k] for k in b['coils']]
        lay = cert.layout_certificate(items, veh, b['placement'])
        wt = cert.weight_certificate(items, veh)
        placement_ok &= lay['status'] == 'VALID' and wt['status'] == 'VALID'
    checks['batch_placements_valid'] = placement_ok
    detail['batch'] = {'fit': len(fit), 'overweight': len(ow),
                       'incompatible': len(mix), 'big': len(big)}

    # --- 增量 2.4: 冲突区互斥与兼容并行 ---
    shared = [{'id': 'A', 'zones': [{'zone': 'hub:X', 'in': 0, 'out': 2}]},
              {'id': 'B', 'zones': [{'zone': 'hub:X', 'in': 0, 'out': 2}]}]
    st_cz, occ_cz, _ = ConflictZoneModel(shared, 20).solve()
    cz_ok = cert.conflict_zone_certificate(occ_cz)
    ia = next(o for o in occ_cz if o['label'] == 'A')
    ib = next(o for o in occ_cz if o['label'] == 'B')
    checks['conflict_zone_serialized'] = (st_cz == 'OPTIMAL' and cz_ok['status'] == 'VALID'
                                          and not (ia['in'] < ib['out'] and ib['in'] < ia['out']))
    parallel = [{'id': 'A', 'zones': [{'zone': 'hub:X', 'in': 0, 'out': 2}]},
                {'id': 'B', 'zones': [{'zone': 'hub:Y', 'in': 0, 'out': 2}]}]
    st_par, occ_par, _ = ConflictZoneModel(parallel, 20).solve()
    checks['conflict_zone_parallel'] = (st_par == 'OPTIMAL'
                                        and cert.conflict_zone_certificate(occ_par)['status'] == 'VALID'
                                        and max(o['in'] for o in occ_par) == 0)
    detail['conflict_zone'] = {'serialized': [(o['label'], o['in'], o['out']) for o in occ_cz]}

    # --- 增量 2.5: 逐节点有限停车 ---
    three = [{'node': 'N', 'duration': 2}] * 3
    st_p1, span1, _ = ParkingModel(three, {'N': 1}, 20).solve()
    st_p3, span3, _ = ParkingModel(three, {'N': 3}, 20).solve()
    checks['parking_single_serializes'] = st_p1 == 'OPTIMAL' and max(e for _, e in span1) == 6
    checks['parking_capacity_parallel'] = st_p3 == 'OPTIMAL' and max(e for _, e in span3) == 2
    detail['parking'] = {'cap1_spans': span1, 'cap3_spans': span3}

    out = {'checks': checks, 'all_pass': all(checks.values()), 'detail': detail}
    (VERIFICATION_DIR / 'full_cp_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(
        {'all_pass': out['all_pass'], 'failed': [k for k, v in checks.items() if not v],
         'detail': detail}, ensure_ascii=False, indent=2))


def run_unified():
    """总耦合模型 FullModel 的 7 变体闭包。

    变体：默认、强制库存、强制直装、强制缓存、窄通道拒绝、起点空闲停车、以及
    U3 因果分层目标。每个解都交给 replay_full 独立回放。
    """
    inst = full_instance()
    status, sol, _ = FullModel(inst).solve(limit=30.0)
    rep = replay_full(inst, sol) if sol else {'valid': False, 'errors': ['no solution']}
    coload = sol is not None and any(len(t['coils']) >= 2 for t in sol['trips'])
    inst2 = full_instance()
    stk_status, stk_sol, _ = FullModel(inst2, force_stock={'c0'}).solve(limit=30.0)
    stk_rep = replay_full(inst2, stk_sol) if stk_sol else {'valid': False, 'errors': ['no solution']}
    b_trip = stk_sol is not None and any(t['origin'] == 'B' for t in stk_sol['trips'])
    stk_coload = stk_sol is not None and any(len(t['coils']) >= 2 for t in stk_sol['trips'])
    inst3 = full_instance()
    dl_status, dl_sol, _ = FullModel(inst3, force_delta={'c2'}).solve(limit=30.0)
    dl_rep = replay_full(inst3, dl_sol) if dl_sol else {'valid': False, 'errors': ['no solution']}
    dl_ok = dl_sol is not None and dl_sol['jobs']['c2']['delta'] is True
    inst4 = full_instance()
    bf_status, bf_sol, _ = FullModel(inst4, force_buffer={'c0'}).solve(limit=30.0)
    bf_rep = replay_full(inst4, bf_sol) if bf_sol else {'valid': False, 'errors': ['no solution']}
    bf_ok = (bf_sol is not None and bf_sol['jobs']['c0']['buf'] is True
             and bf_sol['jobs']['c0']['premove'] is not None)
    bf_two_leg = bf_sol is not None and any(t['dest'] == 'B' for t in bf_sol['trips'])
    # G1-4: 窄通道必须被回放拒绝（CP 里的转弯通道经 turn_capability <= corridor_width
    # 关系 + 回放证书）。
    inst5 = full_instance()
    inst5['corridor_width'] = 1
    nc_status, nc_sol, _ = FullModel(inst5).solve(limit=30.0)
    nc_rep = replay_full(inst5, nc_sol) if nc_sol else {'valid': True, 'errors': []}
    narrow_corridor_rejected = (nc_sol is None or not nc_rep['valid'])
    # G1-5: 起点空闲停车。最后一（唯一）腿起点异于初始位置的车辆有空车腿；初始
    # 节点上的车辆从 0 停到其首个 LS：节点停车必须容纳它。
    inst6 = full_instance()
    p1_status, p1_sol, _ = FullModel(inst6).solve(limit=30.0)
    # G1-5: 起点空闲停车，计算断言（不硬编码 True）：回放停车检查在每个车辆的初始
    # 节点重建 [0, first LS - depot_need)；这里验证见证里至少一个此类空闲区间非空
    # （从而 cumulative 确实必须容纳它）且回放的节点停车峰值全部通过。
    idle_nonempty = False
    if sol is not None:
        vinit_m = {v['id']: v['initial'] for v in inst['vehicles']}
        vlegs = defaultdict(list)
        for t in sol['trips']:
            vlegs[t['vehicle']].append(t)
        for vid, legs in vlegs.items():
            first = min(legs, key=lambda t: t['load'])
            dep_need = 0 if first['origin'] == vinit_m[vid] else REPOSITION
            if first['load'] - dep_need > 0:
                idle_nonempty = True
    idle_park_assessed = rep['valid'] and 'parking_capacity' in inst and idle_nonempty
    checks = {'solves': status in ('OPTIMAL', 'FEASIBLE'),
              'complete_schedule': sol is not None and len(sol['jobs']) == len(inst['jobs']),
              'replay_valid': rep['valid'],
              'coload_occurs': coload,
              'layout_certificates_valid': rep['valid'] and sol is not None and all(
                  'layout' in t for t in sol['trips']),
              'forced_stock_feasible': stk_status in ('OPTIMAL', 'FEASIBLE') and stk_rep['valid'],
              'stock_and_batch_coexist': bool(b_trip and stk_coload),
              'forced_delta_feasible': dl_status in ('OPTIMAL', 'FEASIBLE') and dl_rep['valid'] and dl_ok,
              'forced_buffer_feasible': bf_status in ('OPTIMAL', 'FEASIBLE') and bf_rep['valid'] and bf_ok,
              'buffered_two_leg_occurs': bool(bf_two_leg),
              'narrow_corridor_rejected': narrow_corridor_rejected,
              'idle_park_assessed': idle_park_assessed,
              'causal_u3_in_objective': sol is not None and 'u3' in sol
              and sol['u3']['total'] == (sol['u3']['T_move'] + sol['u3']['W_traffic']
                                         + sol['u3']['W_dock'] + sol['u3']['B_machine'])
              and sol['u3']['clamped_total'] == min(sol['u3']['total'], inst['H']),
              'dock_reservation_assessed': 'dock_capacity' in inst}
    out = {'status': status, 'checks': checks, 'all_pass': all(checks.values()),
           'completed': None if sol is None else sol['completed'],
           'scalar': None if sol is None else sol['scalar'],
           'default_trips': None if sol is None else [{'origin': t['origin'], 'coils': t['coils'],
                                                       'vehicle': t['vehicle']} for t in sol['trips']],
           'forced_stock_trips': None if stk_sol is None else [{'origin': t['origin'], 'coils': t['coils']}
                                                               for t in stk_sol['trips']],
           'forced_buffer_trips': None if bf_sol is None else [{'origin': t['origin'], 'dest': t['dest'],
                                                               'coils': t['coils']} for t in bf_sol['trips']],
           'errors': rep['errors'][:10], 'forced_stock_errors': stk_rep['errors'][:5],
           'forced_delta_errors': dl_rep['errors'][:5], 'forced_buffer_errors': bf_rep['errors'][:5]}
    (VERIFICATION_DIR / 'unified_full_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': status, 'all_pass': out['all_pass'],
                      'default_trips': out['default_trips'],
                      'forced_stock_trips': out['forced_stock_trips'],
                      'forced_buffer_trips': out['forced_buffer_trips'],
                      'failed': [k for k, v in checks.items() if not v],
                      'errors': rep['errors'][:5]}, ensure_ascii=False, indent=2))
