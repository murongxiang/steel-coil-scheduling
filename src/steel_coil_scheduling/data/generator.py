"""实例生成器：全模式实例（enrich/generate_full_instance）与半真实规模实例。

``enrich_full_instance`` 在 pilot 实例之上叠加完整物理字段；``generate_full_instance``
是它的便捷入口（仍是 integrated_pilot.generate_instance 的严格超集，因此独立
检查器仍能原样回放共享子集）。``semi_real_instance`` 按钢卷物流口径（钢卷质量
8-25t、宽度 800-1600mm 离散化、平板约 3m x 12m、速度 ~30km/h 折算到 1 tick = 5
分钟网格）构建 40 卷 / 6 车的规模实例。

锁定工件不被修改：integrated_pilot.generate_instance、既有结果与配置锁保持不动。
"""
import copy
import sys

try:
    from ..legacy import integrated_pilot as pilot
except (ModuleNotFoundError, ImportError) as exc:
    _missing = (getattr(exc, 'name', '') or '') or 'integrated_pilot'
    # 异常暴露的 name 可能是叶子模块，也可能是父包（父包为命名空间包时），
    # 因此按路径中的任一段判断，而不按叶子名。
    if _missing.split('.')[0] == 'ortools' or 'legacy' in _missing.split('.'):
        # 两种可接受的降级：①环境缺 ortools，本层只用到纯辅助函数；
        # ②可选的 pilot 生成器缺失。后者仅 generate_full_instance() 依赖，
        # semi_real_instance() 不依赖，因此置空而不让整个 data 包 import 失败。
        if _missing.split('.')[0] == 'ortools':
            import types
            for mod in ('ortools', 'ortools.sat', 'ortools.sat.python',
                        'ortools.sat.python.cp_model'):
                sys.modules.setdefault(mod, types.ModuleType(mod))
            from ..legacy import integrated_pilot as pilot
        else:
            pilot = None
    else:
        raise


_VEHICLE_GEOMETRY = {
    'V0': dict(max_load=10, deck_width=3, deck_length=3, body_length=2, speed=1),
    'V1': dict(max_load=16, deck_width=4, deck_length=4, body_length=3, speed=1)}

# Minimal publication-facing master data: only fields used by the model or
# needed to identify a coil in the paper.  Time/document/logistics decorations
# are intentionally removed.
PRODUCT_MASTER = {
    0: dict(grade='DX51D+Z'),
    1: dict(grade='DC04'),
    2: dict(grade='S355MC'),
}

def enrich_full_instance(base):
    """在 pilot 实例之上原地复制并叠加全模型物理字段。"""
    ins = copy.deepcopy(base)
    for v in ins['vehicles']:
        v.update(_VEHICLE_GEOMETRY.get(
            v['id'], dict(max_load=12, deck_width=3, deck_length=4, body_length=2, speed=1)))
    for j in ins['jobs']:
        big = bool(j.get('large'))
        j.update(mass=6 if big else 3, width=2 if big else 1, length=2 if big else 1,
                 mixing_class=f"prod{j['product']}", eligible_packagers=['P0', 'P1'])
        j['packaging_by_packager'] = {'P0': j['packaging_duration'],
                                      'P1': j['packaging_duration'] + 1}
        if j.get('initial_stock_id'):
            j['eligible_machines'] = []
        else:
            j['eligible_machines'] = ['G0', 'G1']
            j['processing_by_machine'] = {'G0': j['processing_duration'],
                                          'G1': j['processing_duration'] + 1}
    ins['machine_initial_product'] = {m: 0 for m in ('G0', 'G1', 'P0', 'P1')}
    ins['changeover'] = {'G': {'0': {'0': 0, '1': 2}, '1': {'0': 2, '1': 0}},
                         'P': {'0': {'0': 0, '1': 1}, '1': {'0': 1, '1': 0}}}
    ins['mixing_rule'] = 'same mixing_class may share a loaded trip; different classes may not'
    # 统一路线词汇：pilot 的 route_templates（列表）在富化边界转为规范的 routes
    # 字典（按路线 id 键）。此后数据/几何/验证层只使用 routes 一种词汇，不再出现
    # route_templates 列表。
    ins['routes'] = {r['id']: r for r in ins['route_templates']}
    del ins['route_templates']
    arcs, hubs = {}, {}
    for route in ins['routes'].values():
        for seg in route['path']:
            res = seg['resource']
            if not res.startswith('edge:'):
                continue
            tail, head = res[len('edge:'):].split('>')
            arcs[res] = {'length': seg['duration'], 'lane_width': 2, 'direction': [tail, head]}
            for node in (tail, head):
                if node in ('X', 'Y'):
                    hubs.setdefault(node, set()).add(res)
    ins['road'] = {'arcs': arcs, 'safe_gap': 1,
                   'conflict_zones': [{'hub': f'hub:{h}', 'resources': sorted(rs)}
                                      for h, rs in sorted(hubs.items())]}
    nodes = list(ins['sites']) + ['X', 'Y']
    ins['parking_capacity'] = {n: (1 if n == 'B' else 2) for n in nodes}
    ins['schema'] = 'full_v0'
    return ins


def generate_full_instance(seed=0, n_orders=2):
    if pilot is None:
        raise RuntimeError(
            'generate_full_instance needs legacy/integrated_pilot.py, which is '
            'not present in this checkout; use semi_real_instance() instead')
    return enrich_full_instance(pilot.generate_instance(seed, n_orders))


def semi_real_instance(seed=7, n_coils=40, n_vehicles=6, n_galv=None, n_pack=None,
                       lead_scale=1.0):
    """半真实实例，按 tick 网格（1 tick = 5 分钟）。

    参数来自公开钢卷物流口径：钢卷质量 8-25t，宽度 0.8-1.6m -> 2-4 格单位，
    长度 1.2-1.9m -> 3-4 单位，平板货台 3m x 12m -> 6 x 24 单位，厂内运输
    30-45 分钟 -> 6-9 tick，加工 20-50 分钟 -> 4-10 tick，包装 15-40 分钟
    -> 3-8 tick，转弯半径 12m -> 12 单位，安全距离 2m -> 2 单位。

    规模口径：镀锌/包装机器台数随钢卷数缩放（目标 ~75% 利用率）；约 1/8 的卷由
    库存直接供货（绕开镀锌），库存项由对应卷派生以保证 product/spec/surface 全
    匹配；交期 = 释放 + 合理提前期；换型按阶段（G/P）组织，与 changeover_cost
    的查询契约一致。``n_galv`` / ``n_pack`` 可显式指定镀锌/包装机台数（与卷数
    解耦），供甘特图泳道版式等场景直接控制泳道比例。
    """
    import random
    rnd = random.Random(seed)
    if n_coils % 2:
        n_coils += 1                     # 订单两卷成对，奇数卷补成一对，避免孤儿卷
    products = [0, 1, 2]
    specs = ['SP-1250', 'SP-1000', 'SP-1500']
    surfaces = ['bright', 'matte']
    H = 240          # 20 h 视野
    U = 480          # 延续终界
    kappa = 30
    # 机器台数默认随卷数缩放（目标利用率 ~75%，加工均值 7、包装均值 5.5）；
    # 亦可用 n_galv / n_pack 显式指定泳道台数（与卷数解耦，供甘特图版式使用）。
    n_galv = n_galv if n_galv is not None else round(n_coils * 7.0 / (H * 0.75))
    n_pack = n_pack if n_pack is not None else round(n_coils * 5.5 / (H * 0.75))
    n_galv = max(2, int(n_galv))
    n_pack = max(2, int(n_pack))
    machines_g = [f'G{chr(65 + i)}' for i in range(n_galv)]
    machines_p = [f'P{chr(65 + i)}' for i in range(n_pack)]
    vehicles = []
    for i in range(n_vehicles):
        vehicles.append({
            'id': f'V{i}', 'initial': rnd.choice(['G', 'B']),
            'max_load': rnd.choice([60, 75, 90]),
            'deck_width': 6, 'deck_length': 24,
            'body_length': 4, 'vehicle_width': 3,
            'turn_capability': 12, 'safe_gap': 2, 'speed_factor': 1})
    jobs, orders = [], []
    for k in range(n_coils):
        p = rnd.choice(products)
        w = rnd.choice([2, 3, 4])
        length_u = rnd.choice([3, 4])
        mass = rnd.choice([8, 12, 16, 20, 25])
        jid = f'c{k}'
        meta = PRODUCT_MASTER[p]
        jobs.append({'id': jid, 'order': f'o{k // 2}', 'product': p,
                     'grade': meta['grade'], 'spec': specs[p],
                     'surface': surfaces[k % 2],
                     'mass': mass,
                     'width': w, 'length': length_u, 'height': 1,
                     'center_of_gravity': [0.5, 0.5],
                     'mixing_class': f'p{p}',
                     'eligible_machines': machines_g,
                     'processing_by_machine': {m: rnd.randint(4, 10) for m in machines_g},
                     'eligible_packagers': machines_p,
                     'packaging_by_packager': {m: rnd.randint(3, 8) for m in machines_p}})
    # 库存卷：约 1/8 的卷由库存直接供货（绕开镀锌）。库存项由对应卷派生，保证
    # 兼容维度全匹配；清空 eligible_machines 以强制走库存（与 full 世界同规约）。
    n_stock = max(2, n_coils // 8)
    stock = []
    for idx, j in enumerate(rnd.sample(jobs, n_stock)):
        sid = f's{idx}'
        j['initial_stock_id'] = sid
        j['eligible_machines'] = []
        j['processing_by_machine'] = {}
        stock.append({'id': sid, 'product': j['product'], 'spec': j['spec'],
                      'surface': j['surface'], 'site': 'B'})
    for k in range(0, n_coils, 2):
        rel = rnd.randint(0, 40)
        lead = rnd.randint(30, 90)        # 提前期覆盖加工 + 排队 + 运输 + 包装
        # ``lead_scale`` 只缩放提前期，不改变任何随机抽样次序：取 1.0 时生成结果
        # 与不传该参数逐字段相同，因此紧度扫描可以复用同一批实例的其余部分。
        due = rel + max(4, int(round(lead * lead_scale)))
        orders.append({'id': f'o{k // 2}', 'release': rel,
                       'due': due, 'weight': 1,
                       'kappa': kappa, 'jobs': [f'c{k}', f'c{k + 1}']})
    # 换型按阶段（G/P）组织，与 changeover_cost(instance, stage, a, b) 的查询契约一致。
    changeover = {
        'G': {p: {q: (0 if p == q else rnd.choice([2, 3])) for q in products}
              for p in products},
        'P': {p: {q: (0 if p == q else rnd.choice([2, 3])) for q in products}
              for p in products},
    }
    routes = {
        'G': {'id': 'G-P', 'source': 'G', 'destination': 'P', 'duration': 8,
              'lane_width': 6, 'clearance': 5, 'length': 10, 'turn_radius': 12,
              'allowed_envelope': {'width': 6, 'length': 28},
              'conflict_zones': [{'zone': 'hub:X', 'in': 4, 'out': 5}],
              'path': [{'resource': 'edge:G>X', 'offset': 0, 'duration': 4},
                       {'resource': 'hub:X', 'offset': 4, 'duration': 1},
                       {'resource': 'edge:X>P', 'offset': 5, 'duration': 3}]},
        'B': {'id': 'B-P', 'source': 'B', 'destination': 'P', 'duration': 6,
              'lane_width': 6, 'clearance': 5, 'length': 8, 'turn_radius': 12,
              'allowed_envelope': {'width': 6, 'length': 28},
              'conflict_zones': [{'zone': 'hub:X', 'in': 3, 'out': 4}],
              'path': [{'resource': 'edge:B>X', 'offset': 0, 'duration': 3},
                       {'resource': 'hub:X', 'offset': 3, 'duration': 1},
                       {'resource': 'edge:X>P', 'offset': 4, 'duration': 2}]},
        'GB': {'id': 'G-B', 'source': 'G', 'destination': 'B', 'duration': 7,
               'lane_width': 6, 'clearance': 5, 'length': 9, 'turn_radius': 12,
               'allowed_envelope': {'width': 6, 'length': 28},
               'conflict_zones': [{'zone': 'hub:X', 'in': 4, 'out': 5}],
               'path': [{'resource': 'edge:G>X', 'offset': 0, 'duration': 4},
                        {'resource': 'hub:X', 'offset': 4, 'duration': 1},
                        {'resource': 'edge:X>B', 'offset': 5, 'duration': 2}]},
    }
    # 从 routes 派生 road 几何（arcs + 冲突区），与 enrich_full_instance 一致，
    # 使运动模板 path_catalog 也能在半真实实例上工作。
    arcs, hubs = {}, {}
    for route in routes.values():
        for seg in route['path']:
            res = seg['resource']
            if not res.startswith('edge:'):
                continue
            tail, head = res[len('edge:'):].split('>')
            arcs[res] = {'length': seg['duration'], 'lane_width': 6,
                         'direction': [tail, head]}
            for node in (tail, head):
                if node == 'X':
                    hubs.setdefault(node, set()).add(res)
    road = {'arcs': arcs, 'safe_gap': 2,
            'conflict_zones': [{'hub': f'hub:{h}', 'resources': sorted(rs)}
                               for h, rs in sorted(hubs.items())]}
    # 维护：镀锌机与包装机各保留一段视野内维护窗，车辆维护稀疏但真实。
    maintenance = {f'machine:{machines_g[0]}': [[40, 46]],
                   f'machine:{machines_g[1]}': [[120, 126]],
                   f'machine:{machines_p[0]}': [[80, 84]]}
    vehicle_maintenance = {'V0': [[150, 158]]}
    if n_vehicles >= 4:
        vehicle_maintenance['V3'] = [[60, 66]]
    return {'H': H, 'U': U, 'kappa': kappa,
            'compat_dims': ['product', 'spec', 'surface'],
            'mixing_rule': 'same product/spec/surface may share a trip; otherwise separate',
            'sites': ['G', 'B', 'P', 'X'],
            'orders': orders, 'jobs': jobs, 'inventory_pool': stock,
            'routes': routes, 'road': road, 'vehicles': vehicles,
            'parking_capacity': {'G': 3, 'B': 2, 'P': 3, 'X': 1},
            'dock_capacity': {'G': 3, 'B': 3, 'P': 2},
            'reception_capacity': 2, 'reception_time': 1,
            'buffer': {'site': 'B', 'capacity': n_stock + 4},
            'outlet_capacity': {'G': 3, 'B': 3}, 'inlet_capacity': {'P': 3},
            'changeover': changeover,
            'machine_initial_product': {m: 0 for m in machines_g + machines_p},
            'maintenance': maintenance,
            'vehicle_maintenance': vehicle_maintenance,
            'turn_radius': 12, 'corridor_width': 7, 'body_length': 4, 'safe_gap': 2,
            'provenance': 'synthetic', 'tier': 'scale-boundary' if n_coils >= 40 else (
                'throughput' if n_coils >= 12 else 'closure')}
