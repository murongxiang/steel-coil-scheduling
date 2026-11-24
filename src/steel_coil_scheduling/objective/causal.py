"""诚实边界第 2 项：因果第三层归因 U3 与 U3^loc 变体的对照。

参考优化器使用 U3^loc，即「按等待发生的位置」归因。MODEL.md 原版的第三层是因果
归因：把某个活动的延迟按资源层逐层放开（先只放开物料/机器，再放开道路，最后放开
泊位/接卸），并把每一层新增的增量记到该层。本模块用「分层最早可行发车」精确算出
因果的 W_traffic 与 W_dock，并说明它在一般情况下与 U3^loc 不同，而当位置规则恰好
与因果分层一致时二者重合（DERIVATION.md 第 6 节）。
"""
import json
from ..paths import VERIFICATION_DIR
from fractions import Fraction as Frac
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _earliest(start, dur, windows):
    """返回满足 [t, t+dur) 与所有忙窗都不重叠的最小 t >= start。"""
    t = start
    while True:
        hit = next(((a, b) for a, b in windows if t < b and a < t + dur), None)
        if hit is None:
            return t
        t = hit[1]


def causal_attribution(ready, dur, road_windows, dock_windows):
    """分层反事实：t0 忽略道路+泊位，t1 加入道路，t2 再加入泊位。"""
    t0 = ready
    t1 = _earliest(t0, dur, road_windows)
    t2 = _earliest(t1, dur, road_windows + dock_windows)
    return {'t0': t0, 't1': t1, 't2': t2,
            'W_traffic': t1 - t0, 'W_dock': t2 - t1, 'total': t2 - t0}


def loc_attribution(ready, dur, road_windows, dock_windows, wait_position):
    """位置规则：整段等待全部记到活动实际停留的位置。"""
    t2 = _earliest(_earliest(ready, dur, road_windows), dur, road_windows + dock_windows)
    total = t2 - ready
    return {'W_traffic': total if wait_position == 'traffic' else 0,
            'W_dock': total if wait_position == 'dock' else 0, 'total': total}


def main():
    # 道路在 [0,3) 阻塞，随后泊位在 [3,5) 阻塞：因果归因把等待拆开，U3^loc 则把
    # 整段等待都记到泊位位置。总量一致，归因不同。
    c1 = causal_attribution(0, 2, [[0, 3]], [[3, 5]])
    l1 = loc_attribution(0, 2, [[0, 3]], [[3, 5]], 'dock')
    # 没有道路延迟，泊位在 [0,2) 阻塞：位置规则与因果分层一致，二者相同。
    c2 = causal_attribution(0, 2, [], [[0, 2]])
    l2 = loc_attribution(0, 2, [], [[0, 2]], 'dock')
    checks = {
        'total_matches': c1['total'] == l1['total'] == 5,
        'causal_splits': c1['W_traffic'] == 3 and c1['W_dock'] == 2,
        'loc_single_bucket': l1['W_traffic'] == 0 and l1['W_dock'] == 5,
        'attribution_differs': (c1['W_traffic'], c1['W_dock']) != (l1['W_traffic'], l1['W_dock']),
        'coincide_when_aligned': ((c2['W_traffic'], c2['W_dock'])
                                  == (l2['W_traffic'], l2['W_dock']) == (0, 2)),
    }
    out = {'checks': checks, 'all_pass': all(checks.values()),
           'differ': {'causal': c1, 'loc': l1}, 'coincide': {'causal': c2, 'loc': l2}}
    (VERIFICATION_DIR / 'causal_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': out['all_pass'],
                      'failed': [k for k, v in checks.items() if not v],
                      'causal_split': [c1['W_traffic'], c1['W_dock']],
                      'loc_split': [l1['W_traffic'], l1['W_dock']]}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
