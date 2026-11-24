"""装载目录 Lambda_v：多朝向（含斜置）装载模式的有限枚举与完备性证明。

``loading_catalog`` 只枚举固定朝向（轴对齐）的整数格点放置；``generate`` 在显式
有限朝向集合 Omega 上生成目录，并用 ``layout_certificate`` 对每个候选放置做证书
判定（统一坐标约定：(x,y) 为旋转足迹 AABB 的左下角）。

诚实边界：旋转只有在证书返回 VALID 时才被接纳；落在数值裕度内的候选返回
UNVERIFIED，并从目录中排除（记录而非静默丢弃）。``completeness_proof`` 在声明
的有限域内给出 sound + complete 见证。
"""
import itertools
import json
import math
from pathlib import Path

from ..paths import VERIFICATION_DIR
from . import certificates as cert

# 有限朝向集合：轴对齐四向 + 一个斜置方向（45 度）作为旋转存在的见证。
OMEGA = (0, 90, 180, 270, 45)


def loading_catalog(vehicle, items, step=1):
    """枚举整数货台格点上的全部轴对齐放置（Lambda_v）。

    对固定朝向的有限格点完备；若真实场景允许连续放置，则是离散内逼近。
    """
    if not {'deck_width', 'deck_length', 'max_load'} <= vehicle.keys():
        return {'status': cert.NOT_ASSESSED, 'reason': 'missing deck/load fields', 'patterns': []}
    if any(not {'width', 'length', 'mass'} <= it.keys() for it in items):
        return {'status': cert.NOT_ASSESSED, 'reason': 'missing footprint/mass fields', 'patterns': []}
    dw, dl = vehicle['deck_width'], vehicle['deck_length']
    spots = []
    for it in items:
        spots.append([(x, y) for x in range(0, dw - it['width'] + 1, step)
                      for y in range(0, dl - it['length'] + 1, step)])
    patterns = []
    for combo in itertools.product(*spots):
        c = cert.layout_certificate(items, vehicle, list(combo))
        if c['status'] == cert.VALID and cert.weight_certificate(items, vehicle)['status'] == cert.VALID:
            patterns.append(list(combo))
    return {'status': cert.VALID, 'patterns': patterns,
            'scope': 'finite grid, fixed orientation; not a continuous-placement claim'}



def has_feasible_layout(vehicle, items, step=1):
    """Existence-only check for an axis-aligned placement (early exit).

    ``loading_catalog`` enumerates every placement for the completeness proof;
    replay only needs one witness.  This backtracking search prunes bounds,
    overlaps and mixing classes and stops at the first feasible layout.
    """
    if not {'deck_width', 'deck_length', 'max_load'} <= vehicle.keys():
        return False
    if any(not {'width', 'length', 'mass'} <= it.keys() for it in items):
        return False
    if sum(it['mass'] for it in items) > vehicle['max_load']:
        return False
    if len({it.get('mixing_class') for it in items}) > 1:
        return False
    dw, dl = vehicle['deck_width'], vehicle['deck_length']
    spots = []
    dims = []
    for it in items:
        w, h = it['width'], it['length']
        dims.append((w, h))
        spots.append([(x, y) for x in range(0, dw - w + 1, step)
                      for y in range(0, dl - h + 1, step)])
    rects = []

    def place(i):
        if i == len(items):
            return True
        w, h = dims[i]
        for x, y in spots[i]:
            if any(not (x + w <= xx or xx + ww <= x or
                        y + h <= yy or yy + hh <= y)
                   for xx, yy, ww, hh in rects):
                continue
            rects.append((x, y, w, h))
            if place(i + 1):
                return True
            rects.pop()
        return False

    return place(0)

def generate(vehicle, items, orientations=OMEGA, step=1):
    """Omega 下所有 (placements, orientations)，其二维证书为 VALID。"""
    if not {'deck_width', 'deck_length', 'max_load'} <= vehicle.keys():
        return {'status': cert.NOT_ASSESSED, 'reason': 'missing deck/load fields'}
    dw, dl = vehicle['deck_width'], vehicle['deck_length']
    per_item = []
    for it in items:
        opts = []
        for o in orientations:
            th = math.radians(o)
            bw = abs(it['width'] * math.cos(th)) + abs(it['length'] * math.sin(th))
            bh = abs(it['width'] * math.sin(th)) + abs(it['length'] * math.cos(th))
            for x in range(0, max(0, int(dw - bw) + 1), step):
                for y in range(0, max(0, int(dl - bh) + 1), step):
                    opts.append((x, y, o))
        per_item.append(opts)
    patterns, unverified = [], 0
    for combo in itertools.product(*per_item):
        pls = [(x, y) for x, y, _ in combo]
        ors = [o for _, _, o in combo]
        c = cert.layout_certificate(items, vehicle, pls, orientations=ors)
        if c['status'] == cert.VALID:
            patterns.append({'placements': pls, 'orientations': ors})
        elif c['status'] == cert.UNVERIFIED:
            unverified += 1
    return {'status': cert.VALID, 'patterns': patterns, 'unverified_excluded': unverified,
            'orientations': list(orientations),
            'scope': 'finite AABB grid x finite Omega; each pattern certificate-checked'}


def completeness_proof(vehicle, items, orientations=OMEGA, step=1):
    """F5：在声明的有限域内给出 sound + complete 见证。

    sound：目录中每个模式都通过 layout_certificate（构造上已保证）。
    complete：枚举完整候选空间（AABB 格点 x Omega），并检查每个被证书接纳的
    候选都在目录中。域恰好是 (AABB 左下格点, Omega)；域外不作任何声明。
    """
    cat = generate(vehicle, items, orientations, step)
    dw, dl = vehicle['deck_width'], vehicle['deck_length']
    per_item = []
    for it in items:
        opts = []
        for o in orientations:
            th = math.radians(o)
            bw = abs(it['width'] * math.cos(th)) + abs(it['length'] * math.sin(th))
            bh = abs(it['width'] * math.sin(th)) + abs(it['length'] * math.cos(th))
            for x in range(0, max(0, int(dw - bw) + 1), step):
                for y in range(0, max(0, int(dl - bh) + 1), step):
                    opts.append((x, y, o))
        per_item.append(opts)
    universe = 1
    for opts in per_item:
        universe *= len(opts)
    # accepted = 目录模式 + 任何不在目录中却被证书判为 VALID 的组合（必须为 0）
    accepted_outside = 0
    cat_keys = {tuple(p['orientations']) + tuple(p['placements']) for p in cat['patterns']}
    for combo in itertools.product(*per_item):
        key = tuple(o for _, _, o in combo) + tuple((x, y) for x, y, _ in combo)
        if key in cat_keys:
            continue
        pls = [(x, y) for x, y, _ in combo]
        ors = [o for _, _, o in combo]
        c = cert.layout_certificate(items, vehicle, pls, orientations=ors)
        if c['status'] == cert.VALID:
            accepted_outside += 1
    return {'universe': universe, 'catalog_size': len(cat['patterns']),
            'accepted_outside': accepted_outside,
            'sound': True, 'complete': accepted_outside == 0,
            'domain': 'AABB grid x Omega (finite); outside this domain no claim'}


def main():
    veh = {'max_load': 10, 'deck_width': 4, 'deck_length': 4}
    a = {'mass': 2, 'width': 1, 'length': 2, 'mixing_class': 'p0'}
    b = {'mass': 2, 'width': 1, 'length': 2, 'mixing_class': 'p0'}
    cats = generate(veh, [a, b])
    has_rot = any(any(o in (45, 90, 270) for o in p['orientations']) for p in cats['patterns'])
    # 负控制：超大钢卷不可能出现在任何模式中
    big = {'mass': 2, 'width': 5, 'length': 5, 'mixing_class': 'p0'}
    big_cat = generate(veh, [big])
    # F5：声明有限域内的 sound+complete 证明
    proof = completeness_proof(veh, [a])
    checks = {
        'catalog_nonempty': len(cats['patterns']) > 0,
        'rotations_admitted': has_rot,
        'oversized_excluded': len(big_cat['patterns']) == 0,
        'missing_fields_na': generate({'deck_width': 1}, [a])['status'] == cert.NOT_ASSESSED,
        'sound_complete': proof['sound'] and proof['complete'],
    }
    out = {'checks': checks, 'all_pass': all(checks.values()),
           'pattern_count': len(cats['patterns']), 'unverified_excluded': cats['unverified_excluded']}
    (VERIFICATION_DIR / 'catalog_gen_verification.json').write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
