"""车队初始可用性预检与活跃车队选择。

实例生成器允许 ``n_vehicles`` 大于厂区初始停车容量之和。此时不是整张排程
不可行，而是同时出现在 G/B 的车太多；只要少用几辆车，仍然可以得到合法解。
本模块只做数据层的筛选，不改变实例的订单、钢卷、机器、道路与容量。
"""
import copy
from collections import Counter, defaultdict


def initial_parking_counts(instance):
    """返回 {初始节点: 车辆数}。"""
    return dict(Counter(v['initial'] for v in instance['vehicles']))


def initial_fleet_report(instance, active_ids):
    """把活跃车队与原始车队放在一起，形成可落盘的审计信息。"""
    requested = [v['id'] for v in instance['vehicles']]
    active = list(active_ids)
    active_set = set(active)
    idle = [vid for vid in requested if vid not in active_set]
    caps = dict(instance.get('parking_capacity', {}))
    counts = initial_parking_counts(instance)
    over = {node: count for node, count in counts.items()
            if node in caps and count > caps[node]}
    return {
        'requested': len(requested),
        'active': len(active),
        'active_vehicles': active,
        'idle_vehicles': idle,
        'initial_parking_counts': counts,
        'initial_parking_capacity': caps,
        'overcommitted_initial_nodes': over,
        'static_initial_parking_feasible': not over,
        'static_check_note': (
            'static vehicle-count check only; replay can still accept a '
            'solution when some vehicles are unused or have zero-length '
            'initial parking intervals'),
    }


def max_feasible_fleet(instance):
    """按每个初始节点的停车容量保留尽可能多的车辆。

    初始停车只在车辆执行第一腿之前计数。某个节点的初始车辆超过容量时，
    必须把超出的车辆视为未投入车队；否则任何首腿都会补上无法避免的
    ``[0, 首装)`` 驻留区间，使回放中的停车峰值永久超过容量。

    选择顺序为 ``max_load`` 降序、车辆 id 升序，保证同一实例可复现。
    """
    by_node = defaultdict(list)
    for vehicle in instance['vehicles']:
        by_node[vehicle['initial']].append(vehicle)

    keep = set()
    caps = instance.get('parking_capacity', {})
    for node, vehicles in sorted(by_node.items()):
        cap = caps.get(node)
        limit = len(vehicles) if cap is None else max(0, min(len(vehicles), int(cap)))
        selected = sorted(vehicles,
                          key=lambda v: (-float(v.get('max_load', 0)), v['id']))
        keep.update(v['id'] for v in selected[:limit])

    # 保持实例原始的车辆顺序，后续车次编号与落盘结果更稳定。
    return [v['id'] for v in instance['vehicles'] if v['id'] in keep]


def with_active_fleet(instance, active_ids):
    """返回只保留指定车辆的深拷贝；不修改调用方传入的实例。"""
    allowed = set(active_ids)
    known = {v['id'] for v in instance['vehicles']}
    unknown = allowed - known
    if unknown:
        raise ValueError(f'unknown active vehicle ids: {sorted(unknown)}')
    if not allowed:
        raise ValueError('active fleet must contain at least one vehicle')
    result = copy.deepcopy(instance)
    result['vehicles'] = [v for v in instance['vehicles'] if v['id'] in allowed]
    return result