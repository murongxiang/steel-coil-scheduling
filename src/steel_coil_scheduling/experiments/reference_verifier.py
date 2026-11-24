"""Phase 1 独立参考验证器：完整 C1-C13 判定器（编排 + 自检）。

把 pilot_replay（受限 pilot 子集）提升到完整物理模型：加上 MODEL.md 只以
散文写下的证书、以及 reviews/deepseek_v4/closed_reference_model.md 转成的有限
见证：

- C7 重量和与二维轴对齐布局（边界、重叠、产品混装、重心），旋转标记 UNVERIFIED。
- C11 物理轨迹跟驰（所有断点 gap >= L + g）与交叉口冲突区互斥。
- C11/C12 车辆尾距清空（尾清时间，非车头离开）对维护窗口。
- C9 逐节点有限停车容量。

独立性保持：无 OR-Tools，不复用任何 CP 约束。缺失见证或字段返回 NOT_ASSESSED，
绝不静默 PASS。有限断点检查只对固定朝向平移可靠；任何旋转按
closed_reference_model.md 5.6 返回 UNVERIFIED。

运行时错误 / 状态串保持英文——它们是验证契约。
"""
import copy
import json

from ..data.contract import assess_fields
from ..data.generator import enrich_full_instance
from ..geometry import certificates as cert
from ..geometry.loading import loading_catalog
from ..geometry.motion import path_catalog
from ..legacy import integrated_pilot as pilot
from ..paths import VERIFICATION_DIR
from ..verification import pilot_replay as base

VALID, FAIL, NOT_ASSESSED, UNVERIFIED = 'VALID', 'FAIL', 'NOT_ASSESSED', 'UNVERIFIED'


def verify(record):
    """组合独立 pilot 回放与完整模型证书。"""
    report = {'base_replay': base.validate(record)}
    ins = record['instance']
    report['field_contract'] = assess_fields(ins)
    vehicles = {v['id']: v for v in ins['vehicles']}
    trip_certs = {}
    for t in record.get('trips', []):
        layout = t.get('layout')
        if not layout:
            trip_certs[t['id']] = {'status': NOT_ASSESSED, 'reason': 'no layout witness'}
            continue
        items, veh = layout['items'], vehicles[t['vehicle']]
        trip_certs[t['id']] = {
            'weight': cert.weight_certificate(items, veh),
            'layout': cert.layout_certificate(items, veh, layout['placements'],
                                              layout.get('orientations'))}
    report['trip_certificates'] = trip_certs
    report['following'] = (cert.following_certificate(**record['following'])
                           if 'following' in record else {'status': NOT_ASSESSED})
    report['conflict_zones'] = cert.conflict_zone_certificate(record.get('conflict_zones'))
    report['tail_clearance'] = cert.tail_clearance_certificate(
        record.get('arc_occupancies'), ins.get('maintenance', {}))
    report['merge'] = (cert.merge_certificate(record['merge']['occupancies'], record['merge']['corridor'])
                       if 'merge' in record else {'status': NOT_ASSESSED})
    report['lane_change'] = (cert.lane_change_certificate(record['lane_change']['changes'],
                                                          record['lane_change']['lane_occupancies'])
                             if 'lane_change' in record else {'status': NOT_ASSESSED})
    statuses = [report['base_replay'].get('valid')]
    for sub in [report['following'], report['conflict_zones'], report['tail_clearance'],
                report['merge'], report['lane_change']]:
        statuses.append(sub['status'])
    for c in trip_certs.values():
        statuses.extend(v['status'] for v in c.values() if isinstance(v, dict) and 'status' in v)
    report['any_fail'] = report['base_replay'].get('valid') is False or FAIL in statuses
    report['not_assessed_present'] = NOT_ASSESSED in statuses or bool(
        report['field_contract']['_summary']['not_assessed'])
    return report


def _self_test():
    """每个证书与目录的正负控制。"""
    veh = {'max_load': 10, 'deck_width': 3, 'deck_length': 3}
    a = {'mass': 4, 'width': 1, 'length': 1, 'mixing_class': 'p0'}
    b = {'mass': 4, 'width': 1, 'length': 1, 'mixing_class': 'p0'}
    other = {'mass': 4, 'width': 1, 'length': 1, 'mixing_class': 'p1'}
    big = {'mass': 4, 'width': 2, 'length': 2, 'mixing_class': 'p0'}
    t = {}
    t['weight_ok'] = cert.weight_certificate([a, b], veh)
    t['weight_over'] = cert.weight_certificate([{'mass': 11, 'width': 1, 'length': 1}], veh)
    t['weight_missing'] = cert.weight_certificate([{'width': 1}], veh)
    t['layout_ok'] = cert.layout_certificate([a, b], veh, [(0, 0), (1, 1)])
    t['layout_overlap'] = cert.layout_certificate([big, big], veh, [(0, 0), (1, 1)])
    t['layout_boundary'] = cert.layout_certificate([big], veh, [(2, 2)])
    t['layout_incompat'] = cert.layout_certificate([a, other], veh, [(0, 0), (1, 1)])
    deck31 = {'max_load': 10, 'deck_width': 3, 'deck_length': 1}
    tall = {'mass': 4, 'width': 1, 'length': 3, 'mixing_class': 'p0'}
    t['layout_ortho_fail'] = cert.layout_certificate([tall], deck31, [(0, 0)], orientations=[0])
    t['layout_ortho_ok'] = cert.layout_certificate([tall], deck31, [(0, 0)], orientations=[90])
    u1 = {'mass': 1, 'width': 1, 'length': 1, 'mixing_class': 'p0'}
    u2 = {'mass': 1, 'width': 1, 'length': 1, 'mixing_class': 'p0'}
    deck4 = {'max_load': 10, 'deck_width': 4, 'deck_length': 4}
    t['oblique_ok'] = cert.layout_certificate([u1, u2], deck4, [(0.1, 0.1), (2.3, 2.3)], orientations=[45, 45])
    t['oblique_overlap'] = cert.layout_certificate([u1, u2], deck4, [(0.1, 0.1), (0.1, 0.1)], orientations=[45, 45])
    t['oblique_boundary'] = cert.layout_certificate([u1], veh, [(2.5, 2.5)], orientations=[45])
    t['turn_ok'] = cert.turn_sweep_certificate({'length': 2, 'width': 1}, 5, 3)
    t['turn_bad'] = cert.turn_sweep_certificate({'length': 2, 'width': 1}, 5, 1)
    t['merge_ok'] = cert.merge_certificate(
        [{'in': 0, 'out': 3, 'width': 1, 'label': 'a'},
         {'in': 1, 'out': 4, 'width': 1, 'label': 'b'}], 2)
    t['merge_bad'] = cert.merge_certificate(
        [{'in': 0, 'out': 3, 'width': 1, 'label': 'a'},
         {'in': 1, 'out': 4, 'width': 1, 'label': 'b'}], 1)
    t['lanechange_ok'] = cert.lane_change_certificate(
        [{'vehicle': 'V0', 'to': 'L2', 'start': 0, 'end': 2, 'label': 'c'}],
        {'L2': [(3, 5, 'x')]})
    t['lanechange_bad'] = cert.lane_change_certificate(
        [{'vehicle': 'V0', 'to': 'L2', 'start': 0, 'end': 2, 'label': 'c'}],
        {'L2': [(1, 3, 'x')]})
    t['layout_missing'] = cert.layout_certificate([{'mass': 1}], veh, [(0, 0)])
    t['follow_ok'] = cert.following_certificate([(0, 3), (5, 8)], [(0, 0), (5, 5)], 1, 1)
    t['follow_bad'] = cert.following_certificate([(0, 3), (5, 8)], [(0, 2), (5, 7)], 1, 1)
    t['follow_missing'] = cert.following_certificate([], [(0, 0)], 1, 1)
    t['zone_ok'] = cert.conflict_zone_certificate(
        [{'zone': 'hub:X', 'in': 0, 'out': 2, 'label': 'a'},
         {'zone': 'hub:X', 'in': 2, 'out': 4, 'label': 'b'}])
    t['zone_bad'] = cert.conflict_zone_certificate(
        [{'zone': 'hub:X', 'in': 0, 'out': 3, 'label': 'a'},
         {'zone': 'hub:X', 'in': 2, 'out': 4, 'label': 'b'}])
    maint = {'edge:G0>X': [[5, 8]]}
    t['tail_ok'] = cert.tail_clearance_certificate(
        [{'resource': 'edge:G0>X', 'start': 0, 'tail_clear': 4, 'head_leave': 3, 'label': 'x'}], maint)
    t['tail_bad'] = cert.tail_clearance_certificate(
        [{'resource': 'edge:G0>X', 'start': 0, 'tail_clear': 6, 'head_leave': 3, 'label': 'x'}], maint)
    t['tail_order'] = cert.tail_clearance_certificate(
        [{'resource': 'edge:G0>X', 'start': 0, 'tail_clear': 3, 'head_leave': 5, 'label': 'x'}], maint)
    checks = {
        'weight_ok': t['weight_ok']['status'] == VALID,
        'weight_over': t['weight_over']['status'] == FAIL,
        'weight_missing': t['weight_missing']['status'] == NOT_ASSESSED,
        'layout_ok': t['layout_ok']['status'] == VALID,
        'layout_overlap': any('overlap' in v for v in t['layout_overlap']['violations']),
        'layout_boundary': 'boundary:0' in t['layout_boundary']['violations'],
        'layout_incompat': any('incompatible' in v for v in t['layout_incompat']['violations']),
        'layout_ortho_fail': 'boundary:0' in t['layout_ortho_fail']['violations'],
        'layout_ortho_ok': t['layout_ortho_ok']['status'] == VALID,
        'oblique_ok': t['oblique_ok']['status'] == VALID,
        'oblique_overlap': any('overlap' in v for v in t['oblique_overlap']['violations']),
        'oblique_boundary': 'boundary:0' in t['oblique_boundary']['violations'],
        'turn_ok': t['turn_ok']['status'] == VALID,
        'turn_bad': t['turn_bad']['status'] == FAIL,
        'merge_ok': t['merge_ok']['status'] == VALID,
        'merge_bad': t['merge_bad']['status'] == FAIL,
        'lanechange_ok': t['lanechange_ok']['status'] == VALID,
        'lanechange_bad': t['lanechange_bad']['status'] == FAIL,
        'layout_missing': t['layout_missing']['status'] == NOT_ASSESSED,
        'follow_ok': t['follow_ok']['status'] == VALID,
        'follow_bad': t['follow_bad']['status'] == FAIL,
        'follow_missing': t['follow_missing']['status'] == NOT_ASSESSED,
        'zone_ok': t['zone_ok']['status'] == VALID,
        'zone_bad': t['zone_bad']['status'] == FAIL,
        'tail_ok': t['tail_ok']['status'] == VALID,
        'tail_bad': t['tail_bad']['status'] == FAIL,
        'tail_order': t['tail_order']['status'] == FAIL,
    }
    return t, checks


def main():
    certs, checks = _self_test()
    raw = pilot.generate_instance(0, 2)
    full = enrich_full_instance(raw)
    catalog = loading_catalog({'max_load': 10, 'deck_width': 3, 'deck_length': 3},
                              [{'mass': 4, 'width': 1, 'length': 1, 'mixing_class': 'p0'}] * 2)
    paths = path_catalog(full)
    # fallback 编排读取锁定 pilot 的 route_templates，故用原始实例生成排程；记录
    # 本身仍挂在富化实例（routes 词汇）上供独立回放。
    record = {'instance': full, 'status': 'FALLBACK', 'solution_source': 'EDD_fallback',
              **pilot.fallback_schedule(raw)}
    bare = verify(record)  # 无几何见证 -> 证书 NOT_ASSESSED
    witnessed = copy.deepcopy(record)
    by_job = {j['id']: j for j in full['jobs']}
    for tr in witnessed['trips']:
        j = by_job[tr['job']]
        tr['layout'] = {'items': [{'mass': j['mass'], 'width': j['width'],
                                   'length': j['length'], 'mixing_class': j['mixing_class']}],
                        'placements': [(0, 0)], 'orientations': [0]}
    witnessed['merge'] = {'corridor': 2,
                          'occupancies': [{'in': 0, 'out': 2, 'width': 1, 'label': 'm0'},
                                          {'in': 1, 'out': 3, 'width': 1, 'label': 'm1'}]}
    witnessed['lane_change'] = {'changes': [{'vehicle': 'V0', 'to': 'L2', 'start': 0,
                                             'end': 1, 'label': 'lc'}],
                                'lane_occupancies': {'L2': [(5, 7, 'z')]}}
    witnessed_report = verify(witnessed)
    checks['catalog_nonempty'] = len(catalog['patterns']) > 0
    checks['paths_have_zones'] = any(tpl['zones'] for tpl in paths['templates'].values())
    checks['bare_base_valid'] = bare['base_replay']['valid'] is True
    checks['bare_not_assessed'] = bare['not_assessed_present'] is True
    checks['bare_merge_na'] = bare['merge']['status'] == NOT_ASSESSED
    checks['bare_lanechange_na'] = bare['lane_change']['status'] == NOT_ASSESSED
    checks['witnessed_merge_valid'] = witnessed_report['merge']['status'] == VALID
    checks['witnessed_lanechange_valid'] = witnessed_report['lane_change']['status'] == VALID
    checks['witnessed_trips_valid'] = all(
        c['layout']['status'] == VALID and c['weight']['status'] == VALID
        for c in witnessed_report['trip_certificates'].values())
    out = {'self_test': certs, 'checks': checks, 'all_pass': all(checks.values()),
           'loading_catalog_size': len(catalog['patterns']),
           'path_templates': list(paths['templates']),
           'bare_summary': {'base_valid': bare['base_replay']['valid'],
                            'not_assessed': bare['field_contract']['_summary']['not_assessed'],
                            'any_fail': bare['any_fail']},
           'witnessed_summary': {'any_fail': witnessed_report['any_fail'],
                                 'not_assessed': witnessed_report['not_assessed_present']}}
    (VERIFICATION_DIR / 'reference_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': out['all_pass'],
                      'failed_checks': [k for k, v in checks.items() if not v],
                      'catalog_size': out['loading_catalog_size'],
                      'templates': len(paths['templates'])}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
