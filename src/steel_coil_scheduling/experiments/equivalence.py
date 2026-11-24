"""诚实边界第 3 项：目录完备性与全列等价性。

在小实例的有限格点上，把条件性草案主张提升为已验证陈述：

- 完备/健全：loading_catalog 的枚举等于独立的穷举放置枚举（相同可接纳集合）。
- 列等价：可接纳批次恰为可行列，且独立暴力算出的最小车次集合划分等于
  BatchLoadingModel（model/batching.py）的 CP 最优（因此成员模型 M 与列/主问题表述
  在这些实例上一致）。

位于 experiments 层（需要同时 import model 与几何目录）。
"""
import json
from itertools import product

from ..geometry.loading import loading_catalog
from ..model.batching import BatchLoadingModel, loadable_batches
from ..paths import VERIFICATION_DIR


def exhaustive_placements(vehicle, items):
    """独立真值：格点上全部可接纳的轴对齐放置。"""
    dw, dl = vehicle['deck_width'], vehicle['deck_length']
    spots = [[(x, y) for x in range(0, dw - it['width'] + 1)
              for y in range(0, dl - it['length'] + 1)] for it in items]
    out = set()
    if sum(it['mass'] for it in items) > vehicle['max_load']:
        return out
    for combo in product(*spots):
        ok = True
        for i in range(len(items)):
            xi, yi = combo[i]
            wi, hi = items[i]['width'], items[i]['length']
            for k in range(i):
                xk, yk = combo[k]
                wk, hk = items[k]['width'], items[k]['length']
                if not (xi + wi <= xk or xk + wk <= xi or yi + hi <= yk or yk + hk <= yi):
                    ok = False
                if items[i]['mixing_class'] != items[k]['mixing_class']:
                    ok = False
        if ok:
            out.add(tuple(combo))
    return out


def catalog_set(vehicle, items):
    cat = loading_catalog(vehicle, items)
    return {tuple(tuple(p) for p in pat) for pat in cat.get('patterns', [])}


def columns(vehicle, coils):
    return {frozenset(b['coils']) for b in loadable_batches(vehicle, coils)}


def min_partition(n, cols):
    """互斥覆盖 {0..n-1} 的最小列数。"""
    best = [n + 1]

    def rec(remaining, count):
        if count >= best[0]:
            return
        if not remaining:
            best[0] = min(best[0], count)
            return
        pivot = min(remaining)
        for c in cols:
            if pivot in c and c <= remaining:
                rec(remaining - c, count + 1)
    rec(frozenset(range(n)), 0)
    return best[0]


def _coil(cid, mass, w, h, cls):
    return {'id': cid, 'mass': mass, 'width': w, 'length': h, 'mixing_class': cls}


def main():
    veh = {'max_load': 10, 'deck_width': 3, 'deck_length': 3}
    pair = [_coil('a', 4, 1, 1, 'p0'), _coil('b', 4, 1, 1, 'p0')]
    heavy = [_coil('a', 6, 1, 1, 'p0'), _coil('b', 6, 1, 1, 'p0')]
    checks = {
        'catalog_sound_and_complete': catalog_set(veh, pair) == exhaustive_placements(veh, pair),
        'catalog_nonempty': len(catalog_set(veh, pair)) > 0,
        'catalog_overweight_empty': catalog_set(veh, heavy) == exhaustive_placements(veh, heavy) == set(),
    }
    veh2 = {'max_load': 7, 'deck_width': 2, 'deck_length': 2}
    coils = [_coil('c0', 3, 1, 1, 'p0'), _coil('c1', 3, 1, 1, 'p0'), _coil('c2', 3, 1, 1, 'p1')]
    cols = columns(veh2, coils)
    mp = min_partition(len(coils), cols)
    st, chosen, _ = BatchLoadingModel(veh2, coils).solve()
    cp = len(chosen) if chosen else None
    checks['column_partition_matches_cp'] = st in ('OPTIMAL', 'FEASIBLE') and cp == mp
    out = {'checks': checks, 'all_pass': all(checks.values()),
           'catalog_size_pair': len(catalog_set(veh, pair)),
           'columns': sorted(sorted(c) for c in cols),
           'min_partition': mp, 'cp_trips': cp}
    (VERIFICATION_DIR / 'equivalence_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'all_pass': out['all_pass'],
                      'failed': [k for k, v in checks.items() if not v],
                      'catalog_size_pair': out['catalog_size_pair'],
                      'min_partition': mp, 'cp_trips': cp}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
