"""运动模板 Π 与路线/换位几何原语（纯函数，供 model 与 verification 共用）。

运动模板把一条路线展开为「车头 / 车尾相对轨迹 + 冲突区」，供跟驰与冲突区
证书使用。``reposition_cost`` 与 ``route_template2`` 是域级几何原语：模型层的
车辆回路约束与验证层的独立回放都需要它们，因此下沉到几何层以避免
model <-> verification 的 import 环。

运行时错误 / 资源名（如 ``edge:G>X``、``hub:X``）保持英文——它们是契约。
"""
# 车辆从一个节点换位到另一节点（若相同则为 0）的固定代价。
REPOSITION = 3


def reposition_cost(a, b):
    """节点 a -> b 的换位代价：相同为 0，否则为固定 REPOSITION。"""
    return 0 if a == b else REPOSITION


def route_template2(src, dst):
    """构造一条经过共享枢纽 X 的 src -> dst 路线模板（三段：入边/枢纽/出边）。"""
    return {'id': f'{src}-X-{dst}', 'source': src, 'destination': dst, 'duration': 3,
            'path': [{'resource': f'edge:{src}>X', 'offset': 0, 'duration': 1},
                     {'resource': 'hub:X', 'offset': 1, 'duration': 1},
                     {'resource': f'edge:X>{dst}', 'offset': 2, 'duration': 1}]}


def route_template(src):
    """src -> P 的路线模板（交付到包装站点 P）。"""
    return route_template2(src, 'P')


def path_catalog(instance):
    """构造带相对车头/车尾轨迹与冲突区的运动模板 Π。"""
    road = instance.get('road')
    if not road:
        return {'status': 'NOT_ASSESSED', 'reason': 'missing road geometry', 'templates': {}}
    body = max((v.get('body_length', 0) for v in instance['vehicles']), default=0)
    templates = {}
    for route in instance['routes'].values():
        head, zones, t, x = [(0, 0)], [], 0, 0
        for seg in route['path']:
            dur = seg['duration']
            t, x = t + dur, x + dur
            head.append((t, x))
            if seg['resource'].startswith('hub:'):
                zones.append({'zone': seg['resource'], 'in': seg['offset'],
                              'out': seg['offset'] + dur})
        tail = [(bt + body, bx) for bt, bx in head]  # 车尾比车头滞后一个车身长度
        templates[route['id']] = {'head': head, 'tail': tail, 'zones': zones,
                                  'duration': route['duration']}
    return {'status': 'VALID', 'templates': templates, 'body_length': body,
            'scope': 'fixed-orientation translation; turns need certified sweep'}
