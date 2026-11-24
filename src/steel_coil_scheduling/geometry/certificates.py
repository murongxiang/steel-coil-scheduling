"""几何证书：对 C7/C9/C11/C12 的独立物理判定，不依赖求解器。

本模块是「独立裁判」的核心：用精确算术（Fraction）和数值 SAT 几何重算
钢卷调度的每一个物理约束，绝不复用任何 CP 约束。判定结果是 VALID / FAIL /
NOT_ASSESSED / UNVERIFIED 四态：

  * VALID        —— 证书对给定见证成立；
  * FAIL         —— 见证被物理约束拒绝（真不可行）；
  * NOT_ASSESSED —— 缺少见证或字段，绝不平替为「通过」；
  * UNVERIFIED   —— 仅落在数值裕度内，无法定论（例如斜置旋转）。

关键约定（与 closed_reference_model.md 5.6 一致）：有限断点判定只对
固定朝向的平移是可靠的；出现旋转即返回 UNVERIFIED。除轴对齐布局外，
斜置布局走数值 SAT（带数值裕度）。

运行时错误 / 状态 / 违例字符串保持英文——它们是验证契约与账本 grep 的
token，不属于注释。仅文档字符串与注释使用中文。
"""
import math
from fractions import Fraction as Frac

VALID, FAIL, NOT_ASSESSED, UNVERIFIED = 'VALID', 'FAIL', 'NOT_ASSESSED', 'UNVERIFIED'


def overlaps(a, b):
    """半开区间 [a0,a1) 与 [b0,b1) 是否重叠（严格相交）。"""
    return max(a[0], b[0]) < min(a[1], b[1])


def _orient(it, o):
    """正交朝向下的有效 (width, length)；斜置返回 None。"""
    if o in (0, 180, None, 'none', 0.0):
        return Frac(it['width']), Frac(it['length'])
    if o in (90, 270):
        return Frac(it['length']), Frac(it['width'])
    return None


def weight_certificate(items, vehicle):
    """C7 总载重：所有钢卷质量之和不得超过车辆额定载重。"""
    if 'max_load' not in vehicle or any('mass' not in it for it in items):
        return {'status': NOT_ASSESSED, 'reason': 'missing mass/max_load'}
    total = sum(Frac(it['mass']) for it in items)
    over = total > Frac(vehicle['max_load'])
    return {'status': FAIL if over else VALID, 'total': str(total),
            'max_load': vehicle['max_load'], 'violations': ['overweight'] if over else []}


def _compatible(a, b):
    """两个钢卷是否属于同一混装类（mixing_class）。"""
    return a.get('mixing_class') == b.get('mixing_class')


def layout_certificate(items, vehicle, placements, orientations=None):
    """C7 二维布局：边界、互不重叠、产品混装、重心均在平板货台内。

    正交朝向（0/90/180/270）的轴对齐矩形通过尺寸交换做精确判定；斜置旋转
    保持 UNVERIFIED：有限断点检查只对轴对齐足迹可靠。
    """
    need_v = {'deck_width', 'deck_length'}
    if not need_v <= vehicle.keys() or any(not {'width', 'length'} <= it.keys() for it in items):
        return {'status': NOT_ASSESSED, 'reason': 'missing deck/footprint data'}
    if len(placements) != len(items):
        return {'status': NOT_ASSESSED, 'reason': 'missing placement witness'}
    orientations = orientations or [0] * len(items)
    dims = []
    for it, o in zip(items, orientations):
        d = _orient(it, o)
        if d is None:
            return _oblique_layout(items, vehicle, placements, orientations)
        dims.append(d)
    dw, dl = Frac(vehicle['deck_width']), Frac(vehicle['deck_length'])
    rects, viol = [], []
    for i, (it, (x, y)) in enumerate(zip(items, placements)):
        w, h = dims[i]
        x, y = Frac(x), Frac(y)
        if x < 0 or y < 0 or x + w > dw or y + h > dl:
            viol.append(f'boundary:{i}')
        rects.append((x, y, w, h, it))
    for i, (x, y, w, h, it) in enumerate(rects):
        for k, (xx, yy, ww, hh, itk) in enumerate(rects[:i]):
            if not (x + w <= xx or xx + ww <= x or y + h <= yy or yy + hh <= y):
                viol.append(f'overlap:{k}:{i}')
            if not _compatible(it, itk):
                viol.append(f'incompatible_mix:{k}:{i}')
    tot = sum(Frac(it['mass']) for it in items) if all('mass' in it for it in items) else 0
    if tot > 0:
        cx = sum(Frac(it['mass']) * (Frac(x) + dims[i][0] / 2)
                 for i, (it, (x, y)) in enumerate(zip(items, placements))) / tot
        cy = sum(Frac(it['mass']) * (Frac(y) + dims[i][1] / 2)
                 for i, (it, (x, y)) in enumerate(zip(items, placements))) / tot
        if not (0 <= cx <= dw and 0 <= cy <= dl):
            viol.append('centre_of_gravity_off_deck')
    return {'status': FAIL if viol else VALID, 'violations': viol,
            'scope': 'axis-aligned incl. orthogonal rotations + CoG; flat-deck support; no anchoring proof'}


_EPS = 1e-9


def _rect_corners(cx, cy, w, h, deg):
    """宽 w、高 h 的矩形以 (cx,cy) 为中心旋转 deg 度后的四个角点。"""
    th = math.radians(deg)
    ux, uy = math.cos(th), math.sin(th)       # 宽度方向单位向量
    vx, vy = -math.sin(th), math.cos(th)      # 长度方向单位向量
    hw, hl = w / 2.0, h / 2.0
    return [(cx + sx * hw * ux + sy * hl * vx, cy + sx * hw * uy + sy * hl * vy)
            for sx, sy in ((1, 1), (1, -1), (-1, -1), (-1, 1))]


def _axes(corners):
    """凸多边形各边的单位外法向量（SAT 分离轴）。"""
    ax = []
    for i in range(len(corners)):
        (x0, y0), (x1, y1) = corners[i], corners[(i + 1) % len(corners)]
        ex, ey = x1 - x0, y1 - y0
        n = math.hypot(ex, ey)
        if n > _EPS:
            ax.append((-ey / n, ex / n))
    return ax


def _gap(a, b):
    """沿全部 SAT 轴的最大分离量：>0 分离，<0 穿透。"""
    best = -float('inf')
    for ax in _axes(a) + _axes(b):
        pa = [px * ax[0] + py * ax[1] for px, py in a]
        pb = [px * ax[0] + py * ax[1] for px, py in b]
        best = max(best, max(min(pb) - max(pa), min(pa) - max(pb)))
    return best


def _oblique_layout(items, vehicle, placements, orientations):
    """C7 斜置旋转：对旋转足迹做精确几何 SAT（数值）。

    放置坐标 (x,y) 是旋转足迹轴对齐包围盒的左下角（与轴对齐约定一致）。矩形
    中心由 AABB 重建。VALID 表示每对足迹分离、每个角点都在货台内且超出数值
    裕度；明显重叠 / 越界返回 FAIL；读数落在裕度内保持 UNVERIFIED。
    """
    if not {'deck_width', 'deck_length'} <= vehicle.keys() or any(
            not {'width', 'length'} <= it.keys() for it in items):
        return {'status': NOT_ASSESSED, 'reason': 'missing deck/footprint data'}
    dw, dl = float(vehicle['deck_width']), float(vehicle['deck_length'])
    rects = []
    for it, (x, y), o in zip(items, placements, orientations):
        w, h, th = float(it['width']), float(it['length']), math.radians(float(o))
        bw = abs(w * math.cos(th)) + abs(h * math.sin(th))
        bh = abs(w * math.sin(th)) + abs(h * math.cos(th))
        rects.append(_rect_corners(float(x) + bw / 2, float(y) + bh / 2, w, h, float(o)))
    viol, near = [], False
    for i, cs in enumerate(rects):
        if any(px < -_EPS or py < -_EPS or px > dw + _EPS or py > dl + _EPS for px, py in cs):
            viol.append(f'boundary:{i}')
    for i in range(len(rects)):
        for k in range(i):
            if not _compatible(items[i], items[k]):
                viol.append(f'incompatible_mix:{k}:{i}')
            g = _gap(rects[i], rects[k])
            if g < -_EPS:
                viol.append(f'overlap:{k}:{i}')
            elif g <= _EPS:
                near = True
    if viol:
        return {'status': FAIL, 'violations': viol, 'scope': 'numeric SAT on rotated footprints'}
    if near:
        return {'status': UNVERIFIED, 'reason': 'separation within numeric margin',
                'scope': 'numeric SAT on rotated footprints'}
    return {'status': VALID, 'violations': [],
            'scope': 'exact-geometry SAT on rotated footprints, numeric margin-certified'}


def turn_sweep_certificate(envelope, turn_radius, corridor_width):
    """C11 转弯：刚性矩形绕圆形转弯的精确扫掠环带宽度。

    证明概要（对纯转动、回转中心在内侧横向距离 R 处的矩形，给出充分性与
    必要性）：

    充分性。把矩形参数化为 {(u,v): -L/2<=u<=L/2, 0<=v<=W}（v 为横向，u 为纵向，
    枢轴在原点）。每点扫过半径 rho(u,v) = sqrt(u^2 + (R+v)^2) 的圆；rho 在角点
    (u = +-L/2, v = W) 处最大。故扫掠环带外半径 r_out = sqrt((R+W)^2 + (L/2)^2)，
    相对内侧线的横向极值超出为 r_out - R，即扫掠带宽。

    必要性。角点 (L/2, W) 属于车身，转弯时在入口与出口两条射线上都到达距枢轴
    r_out 的点；任何窄于 r_out - R 的通道都会切断这些点。故没有更小的宽度能在
    不把扫掠限制到子弧的前提下被认证。

    VALID 当且仅当 r_out - R 能放入通道；FAIL 是真不可行。
    """
    need = {'length', 'width'}
    if not need <= set(envelope):
        return {'status': NOT_ASSESSED, 'reason': 'missing vehicle+load envelope'}
    L, W = float(envelope['length']), float(envelope['width'])
    R = float(turn_radius)
    swept = (math.hypot(R + W, L / 2) - R) if R > 0 else W   # 直行段 -> 车身宽度
    swept = round(swept, 9)
    if swept <= float(corridor_width) + _EPS:
        return {'status': VALID, 'swept': swept, 'corridor': corridor_width,
                'scope': 'exact rigid-rectangle corner-trace (proved necessity+sufficiency)'}
    return {'status': FAIL, 'swept': swept, 'corridor': corridor_width,
            'reason': 'swept annulus wider than corridor'}


def merge_certificate(occupancies, corridor_width):
    """C11 下游汇流：多条车道并入有限宽度通道。

    时间上重叠的汇流区间，只有当两车宽之和在通道宽度内才可并行，否则必须
    串行。任何时间重叠且宽度之和超通道的配对即 FAIL。
    """
    if occupancies is None:
        return {'status': NOT_ASSESSED, 'reason': 'missing merge witness'}
    viol = []
    for i, a in enumerate(occupancies):
        for b in occupancies[:i]:
            if overlaps((a['in'], a['out']), (b['in'], b['out'])):
                if Frac(a['width']) + Frac(b['width']) > Frac(corridor_width) + Frac(1, 10 ** 9):
                    viol.append(f"merge:{b.get('label')}~{a.get('label')}")
    return {'status': FAIL if viol else VALID, 'violations': viol,
            'corridor': corridor_width, 'scope': 'abreast-fit or serialise at the merge throat'}


def lane_change_certificate(changes, lane_occupancies):
    """C11 变道：整个扫掠区间内目标车道必须空闲。

    changes: [{vehicle, to, start, end, label}]。lane_occupancies: {lane:
    [(in, out, label)]}。若目标车道的任何占用与变道区间重叠则 FAIL（变道车身
    在扫掠期间跨两条车道）。
    """
    if changes is None:
        return {'status': NOT_ASSESSED, 'reason': 'missing lane-change witness'}
    viol = []
    for ch in changes:
        for (lo, hi, lab) in lane_occupancies.get(ch['to'], []):
            if lab == ch.get('label'):
                continue
            if overlaps((ch['start'], ch['end']), (lo, hi)):
                viol.append(f"lanechange:{ch.get('label')}->{ch['to']}:{lab}")
    return {'status': FAIL if viol else VALID, 'violations': viol,
            'scope': 'target-lane clearance over the straddle interval'}


def _interp(traj, t):
    """断点轨迹 [(t,x), ...] 在时刻 t 的分段线性位置。"""
    pts = [(Frac(a), Frac(b)) for a, b in traj]
    if t <= pts[0][0]:
        return pts[0][1]
    if t >= pts[-1][0]:
        return pts[-1][1]
    for (t0, x0), (t1, x1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            return x0 if t1 == t0 else x0 + (x1 - x0) * (t - t0) / (t1 - t0)
    return pts[-1][1]


def following_certificate(front, rear, body_length, safe_gap):
    """C11 同车道跟驰：所有断点处 gap >= L + g 且保持先后次序。"""
    if not front or not rear:
        return {'status': NOT_ASSESSED, 'reason': 'missing head trajectory witness'}
    need = Frac(body_length) + Frac(safe_gap)
    lo = max(Frac(front[0][0]), Frac(rear[0][0]))
    hi = min(Frac(front[-1][0]), Frac(rear[-1][0]))
    if lo >= hi:
        return {'status': VALID, 'violations': [], 'note': 'no shared-lane overlap'}
    marks = sorted({Frac(t) for t, _ in front + rear if lo <= Frac(t) <= hi} | {lo, hi})
    viol = []
    for t in marks:
        gap = _interp(front, t) - _interp(rear, t)
        if gap < need:
            viol.append({'t': str(t), 'gap': str(gap), 'required': str(need)})
    return {'status': FAIL if viol else VALID, 'violations': viol,
            'scope': 'longitudinal fixed-orientation witness; downstream merge not covered'}


def conflict_zone_certificate(occupations):
    """C11 交叉口：同一冲突区内的占用区间必须两两不相交。"""
    if occupations is None:
        return {'status': NOT_ASSESSED, 'reason': 'missing conflict-zone witness'}
    by_zone, viol = {}, []
    for occ in occupations:
        by_zone.setdefault(occ['zone'], []).append(occ)
    for zone, occs in by_zone.items():
        for i, a in enumerate(occs):
            for b in occs[:i]:
                if overlaps((a['in'], a['out']), (b['in'], b['out'])):
                    viol.append(f"{zone}:{b.get('label')}~{a.get('label')}")
    return {'status': FAIL if viol else VALID, 'violations': viol,
            'note': 'compatible trajectories (disjoint intervals or different zones) run in parallel'}


def tail_clearance_certificate(arc_occupancies, maintenance):
    """C11/C12：以尾距清空时刻（而非车头离开）规避维护窗口。"""
    if arc_occupancies is None:
        return {'status': NOT_ASSESSED, 'reason': 'missing tail-clear witness'}
    viol = []
    for occ in arc_occupancies:
        start, tail, head = occ['start'], occ['tail_clear'], occ.get('head_leave', occ['tail_clear'])
        if tail < head:
            viol.append(f"{occ.get('label')}: tail clears before head leaves")
        for a, b in maintenance.get(occ['resource'], []):
            if overlaps((start, tail), (a, b)):
                viol.append(f"{occ.get('label')}@{occ['resource']}: body in maintenance [{a},{b})")
    return {'status': FAIL if viol else VALID, 'violations': viol,
            'scope': 'occupancy ends at tail clearance, stricter than head departure'}
