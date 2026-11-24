"""数据字段契约：逐字段存在性检查 + 换型代价查询（纯函数，无求解器依赖）。

定义完整物理模型所需的每个字段（见 MODEL.md 符号表与
reviews/deepseek_v4/closed_reference_model.md），以及一份「存在性契约」：把每个
需求组标记为 PRESENT 或 NOT_ASSESSED（绝不静默通过）。生成器是
integrated_pilot.generate_instance 的严格超集，因此既有的独立检查器
（pilot_replay）仍能原样回放共享子集。

缺失字段会被报告，绝不被静默视为可行。
"""
PRESENT = 'PRESENT'
NOT_ASSESSED = 'NOT_ASSESSED'


def _jobs(ins):
    return ins.get('jobs', [])


def _new_jobs(ins):
    return [j for j in ins.get('jobs', []) if not j.get('initial_stock_id')]


def _vehicles(ins):
    return ins.get('vehicles', [])


# --- 需求组字段检查器：每个返回缺失字段列表。 ----------------------------------

def _weight(ins):
    miss = []
    if any('mass' not in j for j in _jobs(ins)):
        miss.append('job.mass (w_j)')
    if any('max_load' not in v for v in _vehicles(ins)):
        miss.append('vehicle.max_load (W_v)')
    return miss


def _footprint(ins):
    miss = []
    if any(not {'width', 'length'} <= j.keys() for j in _jobs(ins)):
        miss.append('job.width/length')
    if any(not {'deck_width', 'deck_length'} <= v.keys() for v in _vehicles(ins)):
        miss.append('vehicle.deck_width/deck_length')
    return miss


def _vehicle_geometry(ins):
    miss = []
    if any(not {'body_length', 'speed'} <= v.keys() and 'speed_factor' not in v
           for v in _vehicles(ins)):
        miss.append('vehicle.body_length (L_v)/speed')
    if 'safe_gap' not in ins.get('road', {}):
        miss.append('road.safe_gap (g_vu)')
    return miss


def _road_geometry(ins):
    road = ins.get('road')
    if not road:
        return ['road{arcs,conflict_zones}']
    miss = []
    arcs = road.get('arcs', {})
    if not arcs or any(not {'length', 'lane_width', 'direction'} <= a.keys()
                       for a in arcs.values()):
        miss.append('road.arcs[*].length/lane_width/direction')
    if 'conflict_zones' not in road:
        miss.append('road.conflict_zones')
    return miss


def _finite_parking(ins):
    cap = ins.get('parking_capacity')
    if not cap:
        return ['parking_capacity{node:cap}']
    if min(cap.values()) >= len(_vehicles(ins)):
        return ['parking_capacity non-binding (every node >= vehicle count)']
    return []


def _heterogeneous(ins):
    miss = []
    for j in _new_jobs(ins):
        if len(j.get('eligible_machines', [])) < 2 or 'processing_by_machine' not in j:
            miss.append('job.eligible_machines(>=2)/processing_by_machine')
            break
    if any(len(j.get('eligible_packagers', [])) < 2 for j in _jobs(ins)):
        miss.append('job.eligible_packagers(>=2)')
    return miss


def _switching(ins):
    miss = []
    co = ins.get('changeover')
    if not co:
        miss.append('changeover{stage:{f:{f2:s}}}')
    elif not any(s > 0 for stage in co.values()
                 for row in stage.values() for s in row.values()):
        miss.append('changeover has no positive entry (switching still zero)')
    if 'machine_initial_product' not in ins:
        miss.append('machine_initial_product')
    return miss


def _mixing(ins):
    miss = []
    if any('mixing_class' not in j for j in _jobs(ins)):
        miss.append('job.mixing_class')
    if 'mixing_rule' not in ins:
        miss.append('mixing_rule')
    return miss


GROUPS = {
    'weight': ('C7 total load: coil mass w_j and vehicle rated load W_v', _weight),
    'footprint_2d': ('C7 2D layout: coil footprint and vehicle deck size', _footprint),
    'vehicle_geometry': ('C11 following: body length L_v, speed, safe gap g_vu', _vehicle_geometry),
    'road_geometry': ('C10/C11 lane geometry and intersection conflict zones', _road_geometry),
    'finite_parking': ('C9 finite legal parking capacity per node', _finite_parking),
    'heterogeneous_machines': ('C3 multiple eligible same-spec machines', _heterogeneous),
    'switching': ('C3 non-zero product changeover and initial config', _switching),
    'mixing': ('C7 mixed-load compatibility class', _mixing),
}


def assess_fields(instance):
    """把每个需求组报告为 PRESENT 或 NOT_ASSESSED，并附缺失字段。"""
    report = {}
    for name, (desc, fn) in GROUPS.items():
        missing = fn(instance)
        report[name] = {'status': NOT_ASSESSED if missing else PRESENT,
                        'description': desc, 'missing': missing}
    report['_summary'] = {
        'present': [n for n in GROUPS if report[n]['status'] == PRESENT],
        'not_assessed': [n for n in GROUPS if report[n]['status'] == NOT_ASSESSED]}
    return report


# --- 完整模式字段清单（schema_full）与逐项存在性报告。 --------------------------

FULL_FIELDS = {
    'coil': ['id', 'order', 'product', 'grade', 'spec', 'surface', 'mass',
             'width', 'length', 'height', 'center_of_gravity', 'mixing_class'],
    'vehicle': ['id', 'initial', 'max_load', 'deck_width', 'deck_length',
                'body_length', 'vehicle_width', 'turn_capability', 'safe_gap',
                'speed_factor'],
    'road': ['id', 'source', 'destination', 'duration', 'lane_width', 'clearance',
             'length', 'conflict_zones', 'turn_radius', 'allowed_envelope'],
    'machine': ['id', 'stage', 'products', 'processing_time', 'changeover',
                'initial_product'],
    'stock': ['id', 'product', 'spec', 'surface', 'site'],
    'order': ['id', 'release', 'due', 'weight', 'kappa', 'jobs'],
    'resource_cap': ['parking_capacity', 'dock_capacity', 'outlet_capacity',
                     'inlet_capacity', 'buffer', 'reception_capacity',
                     'reception_time'],
    'maintenance': ['maintenance', 'vehicle_maintenance'],
}

def read_full_schema(inst):
    """逐项字段存在性报告。无默认值：缺失 -> NOT_ASSESSED。"""
    rep = {'missing': {}, 'counts': {}}
    rep['counts']['coils'] = len(inst.get('jobs', []))
    rep['counts']['vehicles'] = len(inst.get('vehicles', []))
    rep['counts']['orders'] = len(inst.get('orders', []))
    rep['counts']['stock'] = len(inst.get('inventory_pool', []))
    rep['counts']['routes'] = len(inst.get('routes', {}))
    for fld in FULL_FIELDS['coil']:
        miss = [j['id'] for j in inst.get('jobs', []) if fld not in j]
        if miss:
            rep['missing'][f'coil.{fld}'] = miss[:5] + (['...'] if len(miss) > 5 else [])
    for fld in FULL_FIELDS['vehicle']:
        miss = [v['id'] for v in inst.get('vehicles', []) if fld not in v]
        if miss:
            rep['missing'][f'vehicle.{fld}'] = miss[:5]
    for fld in FULL_FIELDS['order']:
        miss = [o['id'] for o in inst.get('orders', []) if fld not in o]
        if miss:
            rep['missing'][f'order.{fld}'] = miss[:5]
    for fld in FULL_FIELDS['stock']:
        miss = [s['id'] for s in inst.get('inventory_pool', []) if fld not in s]
        if miss:
            rep['missing'][f'stock.{fld}'] = miss[:5]
    for fld in FULL_FIELDS['road']:
        miss = [rid for rid, r in inst.get('routes', {}).items() if fld not in r]
        if miss:
            rep['missing'][f'road.{fld}'] = miss[:5]
    for fld in FULL_FIELDS['resource_cap']:
        if fld not in inst:
            rep['missing'][f'instance.{fld}'] = ['<absent>']
    for fld in FULL_FIELDS['maintenance']:
        if fld not in inst:
            rep['missing'][f'instance.{fld}'] = ['<absent>']
    rep['legacy_missing_note'] = (
        'legacy small instances (full_instance in data/examples.py) lack height, '
        'center_of_gravity, vehicle_width, speed_factor, lane_width, clearance, '
        'conflict_zones, allowed_envelope and are reported field-by-field here; '
        'they are NOT silently upgraded.')
    return rep


def changeover_cost(instance, stage, a, b):
    """查询 stage 上从产品 a 换型到产品 b 的换型代价（缺省为 0）。

    换型表的键既可能是整数（``semi_real_instance``）也可能是字符串
    （``enrich_full_instance``）。早先只用 ``str(a)`` 查，于是整数键的实例
    永远查不到、恒返回 0——CP 模型和 replay 校验器因此都以为换型不耗时。
    现在两种键都试（2026-11-24 修正）。
    """
    table = instance.get('changeover', {}).get(stage, {})
    for key_a in (a, str(a)):
        row = table.get(key_a)
        if row is None:
            continue
        for key_b in (b, str(b)):
            if key_b in row:
                return int(row[key_b])
    return 0
