"""闭包小例：full_instance 合成参考实例。

这是总耦合模型的最小闭包实例：一个实例同时覆盖源匹配（C1）、多卷二维装载
（C7）、异质机器 + 换型 + 维护（C3）、包装、交叉口冲突区（C11）、有限停车
（C9）、无瞬移车辆回路（C8）以及字典序目标（U1/U2/U3）。

路线经几何层的 route_template / route_template2 生成（经共享枢纽 X 的三段模板）。
"""
from ..geometry.motion import route_template, route_template2


def full_instance():
    co = {'G': {'0': {'0': 0, '1': 2}, '1': {'0': 2, '1': 0}},
          'P': {'0': {'0': 0, '1': 1}, '1': {'0': 1, '1': 0}}}
    spec = [('c0', 0), ('c1', 0), ('c2', 1), ('c3', 1)]
    order_of = {'c0': 'o0', 'c1': 'o0', 'c2': 'o2', 'c3': 'o3'}  # A1: o0 捆两卷
    jobs = [{'id': i, 'order': order_of[i], 'product': p, 'mass': 3, 'width': 1, 'length': 1,
             'mixing_class': f'p{p}', 'spec': f'sp{p}', 'surface': f'sf{p}',
             'eligible_machines': ['GA', 'GB'],
             'processing_by_machine': {'GA': 2, 'GB': 2},
             'eligible_packagers': ['PA', 'PB'], 'packaging_by_packager': {'PA': 2, 'PB': 2}}
            for i, p in spec]
    # Step 4: 多维库存兼容。库存项只有当每个声明维度（产品、规格、表面）都匹配时
    # 才能服务某订单。
    compat = {'product': True, 'spec': True, 'surface': True}
    # V1 更小更慢：货台更低、载重更低。行程时长仍是路线级。
    return {'H': 34, 'U': 200, 'kappa': 8,
            'compat_dims': list(compat),
            'orders': [{'id': 'o0', 'release': 0, 'due': 24, 'weight': 1, 'jobs': ['c0', 'c1']},
                       {'id': 'o2', 'release': 0, 'due': 24, 'weight': 1, 'jobs': ['c2']},
                       {'id': 'o3', 'release': 0, 'due': 24, 'weight': 1, 'jobs': ['c3']}],
            'jobs': jobs,
            'inventory_pool': [{'id': 's0', 'product': 0, 'spec': 'sp0', 'surface': 'sf0', 'site': 'B'}],
            'routes': {'G': route_template('G'), 'B': route_template('B'), 'GB': route_template2('G', 'B')},
            'vehicles': [{'id': 'V0', 'initial': 'G', 'max_load': 7, 'deck_width': 2, 'deck_length': 2,
                          'turn_capability': 4, 'speed_factor': 1},
                         {'id': 'V1', 'initial': 'B', 'max_load': 4, 'deck_width': 2, 'deck_length': 2,
                          'turn_capability': 4, 'speed_factor': 1}],
            'parking_capacity': {'G': 2, 'B': 2, 'P': 2, 'X': 2},
            'dock_capacity': {'G': 2, 'B': 2, 'P': 1},  # P 只有一个卸货位 -> 卸货串行
            'reception_capacity': 1, 'reception_time': 1,  # Step 3: P 接货队列
            'buffer': {'site': 'B', 'capacity': 3},
            'outlet_capacity': {'G': 2, 'B': 2}, 'inlet_capacity': {'P': 2},
            'changeover': co, 'machine_initial_product': {'GA': 0, 'GB': 0, 'PA': 0, 'PB': 0},
            'maintenance': {'machine:GA': [[5, 9]]},
            'vehicle_maintenance': {'V0': [[40, 44]]},   # C12: 车辆日历（资源 x 类型）
            'road_maintenance': {'all': [[20, 24]]},     # C11/C12: 道路车体清空日历
            'turn_radius': 4, 'corridor_width': 6, 'body_length': 2, 'safe_gap': 1,
            'provenance': 'synthetic-reference', 'tier': 'closure'}
