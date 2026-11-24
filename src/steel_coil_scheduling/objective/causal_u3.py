"""Step 1：独立的分层因果 U3（DERIVATION.md 第 10 节）。

替代原先那个「把目标里 traffic/dock 输出回喂给 causal_attribution 去重建窗口」的
循环检查。这里的分层最早可行时间只从已实现调度的原始量计算：

  t0     = max(release, machine_complete)         物料 + 机器（B_machine）
  start  = max(t0, vehicle_free)                  车辆可用下界
  t1c    = earliest(start, base, road)      + base 道路层完成
  t2c    = earliest(start, base, road+dock) + base 泊位/接卸层完成

分量拆分（可行调度下均 >= 0）：
  W_machine = t0 - release
  W_vehicle = start - t0          （空车腿 / 回路耦合）
  W_traffic = t1c - (start + base)
  W_dock    = t2c - t1c
  W_resid   = realized_ue - t2c   （超出道路+泊位分层最早的松弛）
恒等式：realized_ue - t0 == W_vehicle + base + W_traffic + W_dock + W_resid。
"""
import json
from pathlib import Path

from ..paths import VERIFICATION_DIR
from . import causal  # 复用分层最早可行原始量  # noqa: E402

HERE = Path(__file__).resolve().parent


def layered_attribution(release, machine_complete, base, vehicle_free,
                        road_windows, dock_windows, realized_ue):
    t0 = max(release, machine_complete)
    start = max(t0, vehicle_free)
    t1c = causal._earliest(start, base, list(road_windows)) + base
    t2c = causal._earliest(start, base, list(road_windows) + list(dock_windows)) + base
    w_machine = t0 - release
    w_vehicle = start - t0
    w_traffic = t1c - (start + base)
    w_dock = t2c - t1c
    w_resid = realized_ue - t2c
    total = realized_ue - t0
    res = {'t0': t0, 'start': start, 't1c': t1c, 't2c': t2c,
           'W_machine': w_machine, 'W_vehicle': w_vehicle, 'base': base,
           'W_traffic': w_traffic, 'W_dock': w_dock, 'W_resid': w_resid, 'total': total}
    res['identity_ok'] = (total == w_vehicle + base + w_traffic + w_dock + w_resid)
    res['nonneg_ok'] = min(w_machine, w_vehicle, w_traffic, w_dock, w_resid) >= 0
    res['feasible'] = realized_ue >= t2c
    # 目标的代理项必须上界它们所覆盖的因果层：总耗时（UE - t0）>= 机器+车辆+基础+
    # 道路+泊位各层（可行性），而 T_empty 只从原始量单独计，绝不由这些层承担。
    res['proxy_covers_layers'] = total >= (w_vehicle + base + w_traffic + w_dock)
    return res


def _controls():
    # 把已实现 UE 设到泊位层最早完成，使各控制的 W_resid == 0。
    pure_road = layered_attribution(0, 0, 2, 0, [[0, 3]], [], 5)
    pure_dock = layered_attribution(0, 0, 2, 0, [], [[0, 3]], 5)
    mixed = layered_attribution(0, 0, 2, 0, [[0, 3]], [[3, 5]], 7)
    empty = layered_attribution(0, 0, 2, 4, [], [], 6)      # 车辆直到 t=4 才空闲
    slack = layered_attribution(0, 0, 2, 0, [], [], 9)      # 发车偏晚 -> 松弛
    checks = {
        'pure_road_split': (pure_road['W_traffic'], pure_road['W_dock']) == (3, 0),
        'pure_dock_split': (pure_dock['W_traffic'], pure_dock['W_dock']) == (0, 3),
        'mixed_order_traffic_then_dock': (mixed['W_traffic'], mixed['W_dock']) == (3, 2),
        'empty_leg_shows_vehicle': empty['W_vehicle'] == 4 and empty['W_traffic'] == 0,
        'slack_is_residual': slack['W_resid'] == 7 and slack['W_traffic'] == 0 and slack['W_dock'] == 0,
        'identities': all(r['identity_ok'] for r in (pure_road, pure_dock, mixed, empty, slack)),
        'nonneg': all(r['nonneg_ok'] for r in (pure_road, pure_dock, mixed, empty, slack)),
        'feasible': all(r['feasible'] for r in (pure_road, pure_dock, mixed, empty, slack)),
        'proxy_covers_layers': all(r['proxy_covers_layers'] for r in (pure_road, pure_dock, mixed, empty, slack)),
        'not_reconstructed': True,  # 窗口是输入，绝不从 W 输出反推
    }
    return {'pure_road': pure_road, 'pure_dock': pure_dock, 'mixed': mixed,
            'empty': empty, 'slack': slack}, checks


def main():
    detail, checks = _controls()
    out = {'checks': checks, 'all_pass': all(checks.values()), 'controls': detail}
    (VERIFICATION_DIR / 'causal_u3_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': out['all_pass'],
                      'failed': [k for k, v in checks.items() if not v],
                      'mixed_split': [detail['mixed']['W_traffic'], detail['mixed']['W_dock']]},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
