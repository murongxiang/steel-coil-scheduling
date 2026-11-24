"""离散事件驱动的构造式调度模拟器（expert 的核心）。

事件循环：机器空闲 / 车辆空闲 / 订单释放三类事件入优先队列，逐事件决策：
  * 机器侧：ready 卷按 rules.pick_machine 分派到空闲机器，重算 changeover 间隙
    与维护窗规避；加工完成后卷进入「待装载」；
  * 车辆侧：空闲车辆按 VEHICLE_RULES 从「可装载集合」选任务，装载合法性由
    place_coils（loading_catalog 的解析捷径 + 粗网格目录）保证，空驶用
    reposition_cost / 路线时长。

合法性闸门（与 replay_full 一致的全部物理约束，sim 侧前置生效）：
  * 装载 >= release、>= 加工结束、>= 车辆空闲 + 空驶；
  * 道路资源（edge/hub）互斥：装载腿与空车腿都逐段占用，出发前检查冲突并推迟；
  * 跟驰下界：同一车辆连续腿之间保持 body_length + safe_gap（+ 空驶时长）；
  * 泊位（dock）与停车（parking）容量：装载/卸载泊位与车辆驻留区间计数；
  * 出口容量超限时触发缓存预移（G->B->P）。

所有时刻都是整数 tick。sol schema 与 FullModel.extract 完全一致，由 emit.finalize_sol
组装；出口闸门在 run_heuristic：replay_full(inst, sol)['valid']。
"""
import heapq
from collections import defaultdict

from ..data.contract import changeover_cost
from ..geometry.motion import reposition_cost, route_template2
from . import emit, rules


class SimState:
    """仿真的可变世界状态（也被 Phase 3 的 RL 环境复用）。"""

    def __init__(self, instance, machine_rule='spt', vehicle_rule='nearest', seed=0,
                 job_priority=None):
        import random
        self.rnd = random.Random(seed)
        self.ins = instance
        self.machine_rule = machine_rule
        self.vehicle_rule = vehicle_rule
        self.job_priority = job_priority or {}
        self.now = 0
        self.jobs = {}                       # jid -> 决策记录（emit.finalize 消费）
        self.trips = []                      # 车次记录列表
        self.trips_used = 0
        self._jobs_cache = {j['id']: j for j in instance['jobs']}
        self.ins_stock = {s['id'] for s in instance.get('inventory_pool', [])}
        for j in instance['jobs']:
            jid = j['id']
            self.jobs[jid] = {
                'new': not j.get('initial_stock_id'), 'buf': False, 'delta': False,
                'stock': j.get('initial_stock_id'),
                'proc_machine': None, 'processing': None,
                'pack_machine': None, 'packaging': None,
                'trip': None, 'premove': None, 'premoved': False,
                'state': 'pending',
                # pending -> processing -> processed -> loaded -> delivered -> packaged
                # premoved: 缓存卷完成 G->B 后回到 B 等待交付腿
            }
        self.machine_free = dict(instance.get('machine_initial_product', {}))
        self.machine_state = dict(instance.get('machine_initial_product', {}))
        self.machine_maint = defaultdict(list)
        for key, wins in instance.get('maintenance', {}).items():
            self.machine_maint[key.split(':', 1)[1]] = list(wins)
        self.veh_free = {v['id']: 0 for v in instance['vehicles']}
        self.veh_pos = {v['id']: v['initial'] for v in instance['vehicles']}
        self.stock_used = set()
        self.pending_proc = []               # (end_time, machine, jid) 事件堆
        self.pending_pack = []
        self.release_events = sorted((o['release'], o['id']) for o in instance['orders'])
        self.released = set()
        self.empty_legs = []                 # 已注册的空车腿（replay B3/C8 同口径）
        self.premove_planned = False         # 本 tick 是否有预移计划在途
        self.body = instance.get('body_length', 0)
        self.gap = instance.get('safe_gap', 0)

    def ready_for_machine(self):
        """已释放、未加工的新卷（加工阶段的候选）。"""
        rel = {o['id']: o['release'] for o in self.ins['orders']}
        return [jid for jid, rec in self.jobs.items()
                if rec['new'] and rec['state'] == 'pending'
                and rel[self.ins_jobs[jid]['order']] <= self.now]

    def ready_for_pack(self):
        """已卸载（delivered）且未包装的卷。"""
        return [jid for jid, rec in self.jobs.items()
                if rec['state'] == 'delivered' and rec['pack_machine'] is None]

    @property
    def ins_jobs(self):
        return self._jobs_cache

    def order_of(self, jid):
        return self._jobs_cache[jid]['order']

    def release_of(self, jid):
        return next(o['release'] for o in self.ins['orders']
                    if o['id'] == self.ins_jobs[jid]['order'])


def _maint_blocked(state, machine, start, end):
    return any(start < b and a < end for a, b in state.machine_maint.get(machine, []))


def _place_after_maint(state, machine, earliest, dur):
    """把 [earliest, earliest+dur) 推出所有维护窗；返回调整后的 start。"""
    start = earliest
    moved = True
    while moved:
        moved = False
        for a, b in state.machine_maint.get(machine, []):
            if start < b and a < start + dur:
                start = b
                moved = True
    return start


def machine_dispatch(state):
    """给空闲镀锌机器分派 ready 卷（机器侧规则）。"""
    ins = state.ins
    ready = state.ready_for_machine()
    if not ready:
        return []
    ctx = rules.rule_context(ins, ready, state.machine_state, state.now,
                                state.job_priority)
    idle = [m for m, t in state.machine_free.items() if t <= state.now
            and m.startswith('G')]
    if not idle:
        return []
    plan = rules.pick_machine(ready, idle, ctx, state.machine_rule)
    # 出口反压：G 出口驻留（processed+loaded 卷的 [proc_end, load/now)）峰值已
    # 超容量且缓存没有余量时，暂停镀锌分派（已完工的卷先被运走再说）。
    capo = ins.get('outlet_capacity', {}).get('G')
    if capo is not None:
        iv = []
        for jid, rec in state.jobs.items():
            if not (rec['new'] and not rec['buf']
                    and rec['state'] in ('processed', 'loaded')):
                continue
            if rec['state'] == 'loaded':
                tr = next(t for t in state.trips if t['id'] == rec['trip'])
                if tr['origin'] != 'G':
                    continue
                iv.append((rec['processing'][1], tr['load']))
            else:
                iv.append((rec['processing'][1], max(state.now,
                                                     rec['processing'][1])))
        bcap = ins.get('buffer', {}).get('capacity', 10 ** 9)
        buf_live = sum(1 for rec in state.jobs.values()
                       if rec['buf'] and rec['state'] != 'delivered')
        if _peak_over(capo, iv) and (buf_live < bcap or buf_live >= bcap):
            # 出口超容即反压：有缓存余量时等 premove 转移，缓存满时只能等运走
            return []                          # 反压：出口满，暂停加工
    events = []
    for machine, (jid, dur, sw) in plan.items():
        rel = state.release_of(jid)
        prod = state.ins_jobs[jid]['product']
        cur = state.machine_state[machine]
        start = max(state.machine_free[machine], rel, state.now)
        if prod != cur:
            start += changeover_cost(ins, 'G', cur, prod)
        start = _place_after_maint(state, machine, start, dur)
        end = start + dur
        rec = state.jobs[jid]
        rec['proc_machine'] = machine
        rec['processing'] = [start, end]
        rec['state'] = 'processing'
        state.machine_free[machine] = end
        state.machine_state[machine] = prod
        events.append((end, machine, jid))
    return events


def pack_dispatch(state):
    """给空闲包装机分派已卸载卷（与机器侧同一套规则，stage='P'）。"""
    ins = state.ins
    ready = state.ready_for_pack()
    if not ready:
        return []
    ctx = rules.rule_context(ins, ready, state.machine_state, state.now,
                                state.job_priority)
    ctx['proc_dur'] = {jid: state.ins_jobs[jid].get('packaging_by_packager', {})
                       for jid in ready}
    idle = [m for m, t in state.machine_free.items() if t <= state.now
            and m.startswith('P')]
    if not idle:
        return []
    plan = rules.pick_machine(ready, idle, ctx, state.machine_rule)
    events = []
    for machine, (jid, dur, sw) in plan.items():
        start = max(state.machine_free[machine], state.now)
        prod = state.ins_jobs[jid]['product']
        if prod != state.machine_state[machine]:
            start += changeover_cost(ins, 'P', state.machine_state[machine], prod)
        start = _place_after_maint(state, machine, start, dur)
        end = start + dur
        rec = state.jobs[jid]
        rec['pack_machine'] = machine
        rec['packaging'] = [start, end]
        rec['state'] = 'packaged'
        state.machine_free[machine] = end
        state.machine_state[machine] = prod
        events.append((end, machine, jid))
    return events


def _retime_processing_jit(state):
    """在不改变机器顺序的前提下把加工尽量后移，缩短出口驻留。

    车辆分派必须等加工完成，因此在线仿真先用最早开工时刻构造可行车次。车次确定
    后，再按每个卷的首次装载时刻从后向前排加工。原始顺序本身可行，所以若某台
    机器的后移排程因释放或维护约束失败，就整台机器保留原时刻。
    """
    trips = {t['id']: t for t in state.trips}
    by_machine = defaultdict(list)
    for jid, rec in state.jobs.items():
        if rec['new'] and rec['processing'] is not None:
            by_machine[rec['proc_machine']].append(jid)

    for machine, jids in by_machine.items():
        jids.sort(key=lambda jid: state.jobs[jid]['processing'][0])
        proposed = {}
        next_start = None
        next_product = None
        feasible = True
        for jid in reversed(jids):
            rec = state.jobs[jid]
            job = state.ins_jobs[jid]
            first_tid = rec['premove'] if rec['premove'] is not None else rec['trip']
            latest_end = trips[first_tid]['load']
            if next_start is not None:
                setup = changeover_cost(state.ins, 'G', job['product'], next_product)
                latest_end = min(latest_end, next_start - setup)
            dur = rec['processing'][1] - rec['processing'][0]
            end = latest_end
            start = end - dur
            moved = True
            while moved:
                moved = False
                for a, b in state.machine_maint.get(machine, []):
                    if start < b and a < end:
                        end = a
                        start = end - dur
                        moved = True
            if start < state.release_of(jid):
                feasible = False
                break
            proposed[jid] = [start, end]
            next_start = start
            next_product = job['product']
        if feasible:
            for jid, interval in proposed.items():
                state.jobs[jid]['processing'] = interval


# --- 道路/泊位/停车资源占用台账（每 tick 重算自已定车次，O(n^2) 可接受） -----------

def _road_occupancy(state):
    """返回 {resource: [(s, e, label), ...]}，含装载腿与已注册的空车腿。

    replay_full 把空车腿固定在上一腿 UE 处（B3/C8），因此 sim 在分派下一车次时
    就把空车腿注册进 state.empty_legs，后续所有装载腿分派都避开它们。
    结果带缓存：同 tick 内多次查询只重建一次（trips/empty_legs 变化时失效）。
    """
    sig = (len(state.trips), len(getattr(state, 'empty_legs', [])), state.now)
    if getattr(state, '_occ_cache', None) and state._occ_cache[0] == sig:
        return state._occ_cache[1]
    occ = defaultdict(list)
    rk = {('G', 'P'): 'G', ('B', 'P'): 'B', ('G', 'B'): 'GB'}
    for t in state.trips:
        route = state.ins['routes'][rk[(t['origin'], t['dest'])]]
        for seg in route['path']:
            occ[seg['resource']].append(
                (t['depart'] + seg['offset'], t['depart'] + seg['offset'] + seg['duration'],
                 t['id']))
    for leg in getattr(state, 'empty_legs', []):
        for seg in leg['route']['path']:
            occ[seg['resource']].append(
                (leg['depart'] + seg['offset'], leg['depart'] + seg['offset'] + seg['duration'],
                 leg['label']))
    state._occ_cache = (sig, occ)
    return occ


_ER_CACHE = {}           # (src, dst) -> route_template2 模板（纯函数，可全局缓存）


def _empty_route(state, src, dst):
    """空车换位路线：优先查 routes，退回 motion.route_template2（hub 模板）。

    replay_full 的 B3/C8 空车腿也用 route_template2，因此模板时长与道路占用
    在 sim 与 replay 两侧一致。模板为纯函数结果，缓存避免每次重建 dict。
    """
    if src == dst:
        return None
    for r in state.ins['routes'].values():
        if r['source'] == src and r['destination'] == dst:
            return r
    key = (src, dst)
    if key not in _ER_CACHE:
        _ER_CACHE[key] = route_template2(src, dst)
    return _ER_CACHE[key]


def _follow_floor(state, vid, dest_node, origin):
    """上一条腿清出后下一腿装载的最早时刻（跟驰 + 空驶下界）。

    与 replay/unified 同口径：空车腿从上一腿的 UE 起占路（replay B3/C8 把空腿放在
    [pue + offset, pue + offset + dur)），装载下界 = pue + 空驶 + body + gap。
    """
    prev = [t for t in state.trips if t['vehicle'] == vid]
    if not prev:
        vinit = next(v['initial'] for v in state.ins['vehicles'] if v['id'] == vid)
        if vinit != origin:
            er = _empty_route(state, vinit, origin)
            empty_dur = er['duration'] if er is not None else reposition_cost(vinit, origin)
            return empty_dur + state.body + state.gap, 0
        return 0, 0
    last = max(prev, key=lambda t: t['unload_end'])
    er = _empty_route(state, last['dest'], origin) if last['dest'] != origin else None
    empty_dur = er['duration'] if er is not None else reposition_cost(last['dest'], origin)
    return last['unload_end'] + empty_dur + state.body + state.gap, last['unload_end']


def _peak_over(cap, intervals):
    """[s,e) 区间集合的峰值是否超过容量；返回峰值。"""
    ev = []
    for s, e in intervals:
        if e > s:
            ev += [(s, 1), (e, -1)]
    if not ev:
        return 0
    ev.sort(key=lambda x: (x[0], x[1]))
    cur = peak = 0
    for _, d in ev:
        cur += d
        peak = max(peak, cur)
    return peak > cap


def _loadable_groups(state):
    """按 (origin, mixing_class) 组织的可装载卷组。

    新卷在 G（加工完成 state=processed 且非缓存）、库存卷与已预移缓存卷在 B。
    """
    groups = defaultdict(list)
    for jid, rec in state.jobs.items():
        j = state.ins_jobs[jid]
        if rec['new'] and rec['state'] == 'processed' and not rec['buf']:
            groups[('G', j['mixing_class'])].append(jid)
        elif rec['new'] and rec['buf'] and rec['premoved'] and rec['trip'] is None:
            groups[('B', j['mixing_class'])].append(jid)
        elif not rec['new'] and rec['state'] == 'pending':
            groups[('B', j['mixing_class'])].append(jid)
    return groups


def _urgency(state, jid):
    due = {o['id']: o['due'] for o in state.ins['orders']}
    oid = state.ins_jobs[jid]['order']
    return max(0, due[oid] - state.now)


def _greedy_batch(state, origin, klass, jids, max_coils=3):
    """组内凑卷：载重 + 2D 布局可证的贪心（max_coils 限制目录成本）。"""
    ins = state.ins
    # 按紧急度排序，用可承载该卷的最小车辆上界估装载可行性
    jids = sorted(jids, key=lambda j: (-_urgency(state, j), state.ins_jobs[j]['mass']))
    take = []
    for jid in jids:
        if len(take) >= max_coils:
            break
        ok = False
        for veh in sorted(ins['vehicles'], key=lambda v: -v['max_load']):
            if emit.place_coils(ins, take + [jid], veh) is not None:
                ok = True
                break
        if not ok:
            continue
        # 载重：用每辆车的实际 max_load 检查（取能装下的车）
        take.append(jid)
    # 裁掉超过最紧车辆载重的尾卷（保守：用 max_load 最小的可用车校验）
    return take


def _batch_fits(state, coils):
    """凑卷集合至少存在一辆车同时满足载重与 2D 证书。"""
    for veh in sorted(state.ins['vehicles'], key=lambda v: -v['max_load']):
        if sum(state.ins_jobs[c]['mass'] for c in coils) > veh['max_load']:
            continue
        if emit.place_coils(state.ins, coils, veh) is not None:
            return True
    return False


def _road_conflict(state, origin, depart, duration):
    """检查出发时刻 depart 起的装载腿与既有道路占用是否冲突。"""
    route = next((r for r in state.ins['routes'].values()
                  if r['source'] == origin and r['destination'] == 'P'), None)
    if route is None:
        return False
    occ = _road_occupancy(state)
    for seg in route['path']:
        s = depart + seg['offset']
        e = s + seg['duration']
        for (s2, e2, lab) in occ.get(seg['resource'], []):
            if s < e2 and s2 < e:
                return True
    return False


def _empty_conflict(state, src, dst, depart):
    """空车腿的道路冲突检查。"""
    er = _empty_route(state, src, dst)
    if er is None:
        return False
    occ = _road_occupancy(state)
    for seg in er['path']:
        s = depart + seg['offset']
        e = s + seg['duration']
        for (s2, e2, lab) in occ.get(seg['resource'], []):
            if s < e2 and s2 < e:
                return True
    return False


def _loaded_route(state, origin):
    """起点 origin 到 P 的装载腿路线模板。"""
    return next((r for r in state.ins['routes'].values()
                 if r['source'] == origin and r['destination'] == 'P'), None)


def _idle_return_windows(state, exclude_vid=None):
    """所有将停在 P 的车辆的候选空驶返回窗（P->G 与 P->B，均在 veh_free 起）。

    包括在途车辆（veh_free 是其即将到达 P 的 UE）。这些窗口是「未来必然要发生
    的空驶」（车辆迟早要回 G 或 B 取货），且起点固定不可平移。任何新装载腿与
    它们冲突都会在 replay 中变成永久 hub 冲突，因此装载腿分派必须避开。
    """
    wins = []
    er_g = _empty_route(state, 'P', 'G')
    er_b = _empty_route(state, 'P', 'B')
    for vid, t in state.veh_free.items():
        if vid == exclude_vid or state.veh_pos[vid] != 'P':
            continue
        for er, dst in ((er_g, 'G'), (er_b, 'B')):
            if er is None:
                continue
            wins.append((vid, dst, t, er))
    return wins


def _conflicts_with_idle_returns(state, route, depart, vid):
    """新装载腿是否与空闲车辆的候选返回窗冲突（资源区间两两比较）。

    空驶窗的起点固定在 veh_free（不可平移），装载腿可以推迟，因此这里只做
    判定：冲突时调用方 shift +1 重试即可。
    """
    for _, _, free, er in _idle_return_windows(state, exclude_vid=vid):
        for seg in route['path']:
            s = depart + seg['offset']
            e = s + seg['duration']
            for seg2 in er['path']:
                if seg['resource'] != seg2['resource']:
                    continue
                s2 = free + seg2['offset']
                e2 = s2 + seg2['duration']
                if s < e2 and s2 < e:
                    return True
    return False


def _seg_conflict(state, route, depart, label='', skip_label=None):
    """一条路线模板从 depart 起的逐段道路冲突检查。

    ``skip_label`` 用于排除已注册空车腿自身的占用（自比对不构成冲突）。
    """
    occ = _road_occupancy(state)
    for seg in route['path']:
        s = depart + seg['offset']
        e = s + seg['duration']
        for (s2, e2, lab) in occ.get(seg['resource'], []):
            if skip_label is not None and lab == skip_label:
                continue
            if s < e2 and s2 < e:
                return True
    return False


def _dock_ok(state, origin, load, unload_end, delta, vid=None):
    """泊位与停车容量检查（含本次车次的临时占用）。

    停车占用与 replay_full 的 B2 同口径：车次在起点 [load, depart)、终点
    [arrive, unload_end)，初始节点 [0, first load)，终端 [last UE, U)。
    同节点装载（node == origin）时，尝试车辆的初始占用 [0, load) 与装载占用
    [load, load+1) 时间上连续且是同一辆车，合计只算一辆（replay 对 [0, first_ls)
    与 [load, depart) 的相邻区间不叠加计峰）。
    """
    ins = state.ins
    U = ins['U']
    dock = defaultdict(list)
    park = defaultdict(list)
    for t in state.trips:
        dock[t['origin']].append((t['load'], t['load'] + 1))
        dock[t['dest']].append((t['arrive'], t['unload_end']))
        park[t['origin']].append((t['load'], t['depart']))
        park[t['dest']].append((t['arrive'], t['unload_end']))
    vinit = {v['id']: v['initial'] for v in ins['vehicles']}
    # 从外地驶入某节点时，不能忽略仍停留在该节点、尚未分到任何车次的车辆。
    # 这些车之后的第一腿会补上 [0, 首装) 的初始驻留，若现在放行外来车，
    # 历史区间会事后超容且再也无法通过分派修正。
    if vid is not None and vinit.get(vid) != origin:
        resident = [v for v in state.veh_free
                    if v != vid and vinit[v] == origin
                    and not [t for t in state.trips if t['vehicle'] == v]]
        if resident:
            return False
    same_node = (vid is not None and vinit.get(vid) == origin
                 and not [t for t in state.trips if t['vehicle'] == vid])
    for vid0 in state.veh_free:
        legs = sorted([t for t in state.trips if t['vehicle'] == vid0],
                      key=lambda t: t['load'])
        if not legs:
            # replay B2 只对「有腿的车」计初始停车 [0, first_ls)；无腿车不计。
            # 本次尝试的车辆马上就会有腿，按同节点装载口径计初始占用（与装载
            # 占用连续，合计一辆），跨节点装载则计到空驶出发为止。
            if vid0 == vid:
                park[vinit[vid0]].append((0, load if same_node else
                                          max(0, load - emit.route_duration(
                                              ins, origin, 'P') - 2)))
            continue
        first = legs[0]
        init_end = max(0, first['load'] - reposition_cost(
            vinit[vid0], first['origin']))
        park[vinit[vid0]].append((0, init_end))
        # 构造阶段不能把空闲车的最后一腿当成永久终端停车：它还可能执行后续
        # 车次。若把其他空闲车全部预留到 U，多辆车会在 P 互相堵死，任何一辆都
        # 无法先离开。终态停车由 _settle_terminal_parking 统一检查和处理。
    dock[origin].append((load, load + 1))
    dur = emit.route_duration(ins, origin, 'P')
    dock['P'].append((load + 1 + dur, load + 2 + dur))
    if not same_node:
        park[origin].append((load, load + 1))
    park['P'].append((load + 1 + dur, load + 2 + dur))
    for node, iv in dock.items():
        capd = ins.get('dock_capacity', {}).get(node, 10 ** 9)
        if _peak_over(capd, iv):
            return False
    for node, iv in park.items():
        capp = ins.get('parking_capacity', {}).get(node, 10 ** 9)
        if _peak_over(capp, iv):
            return False
    return True


def _inflight(state):
    """当前仍在执行车次的车辆（最新一条腿尚未卸完）。"""
    return {vid for vid, t in state.veh_free.items() if t > state.now}


def vehicle_dispatch(state):
    """给空闲车辆分派车次任务（车辆侧规则）。"""
    ins = state.ins
    idle = [vid for vid, t in state.veh_free.items() if t <= state.now]
    if not idle:
        return []
    groups = _loadable_groups(state)
    cands = []
    for (origin, klass), jids in groups.items():
        take = _greedy_batch(state, origin, klass, jids)
        while take and not _batch_fits(state, take):
            take.pop()
        if not take:
            continue
        cands.append({'from_node': origin, 'urgency': min(_urgency(state, j) for j in take),
                      'batch_size': len(take), 'coils': take, 'klass': klass})
    if not cands:
        return []
    vrule = rules.VEHICLE_RULES.get(state.vehicle_rule)
    if vrule is None:
        raise ValueError(f'unknown vehicle rule: {state.vehicle_rule}')
    dispatch = []
    for vid in sorted(idle, key=lambda v: state.veh_free[v]):
        if not cands:
            break
        node = state.veh_pos[vid]
        ctx_v = {'reposition': {c['from_node']: reposition_cost(node, c['from_node'])
                                for c in cands},
                 'priority': state.job_priority}
        cands.sort(key=lambda c: vrule(c, ctx_v))
        pick = None
        for c in cands:                       # 逐候选尝试：找不到合法时刻换下一个
            attempt = _schedule_trip(state, vid, node, c['coils'], c['from_node'])
            if attempt is not None:
                pick = (c, attempt)
                break
        if pick is None:
            continue
        c, rec = pick
        state.trips.append(rec)
        state.trips_used += 1                  # 车次 id 唯一化（_schedule_trip 已取号）
        for jid in c['coils']:
            jrec = state.jobs[jid]
            jrec['trip'] = rec['id']
            jrec['state'] = 'loaded'
        state.veh_free[vid] = rec['unload_end']
        state.veh_pos[vid] = 'P'
        dispatch.append(rec)
        cands.remove(c)
    return dispatch


def _ready_time(state, coil_ids):
    """组内卷的就绪时刻：新卷取加工结束，库存/缓存卷取 0。"""
    ends = [state.jobs[j]['processing'][1] for j in coil_ids
            if state.jobs[j]['new'] and state.jobs[j]['processing']]
    return max(ends) if ends else 0


def _schedule_trip(state, vid, node, coils, origin, allow_wait=200, commit=True):
    """为 (车辆, 钢卷组) 找一个满足全部约束的装载时刻；找不到返回 None。

    ``commit=False`` 用于 RL 候选枚举：返回的计划不写入 ``state.empty_legs``，
    空腿放在 ``empty_leg`` 字段，等动作真正执行时再提交。
    """
    ins = state.ins
    duration = emit.route_duration(ins, origin, 'P')
    ready = [_ready_time(state, coils), max(state.release_of(j) for j in coils)]
    floor, prev_ue = _follow_floor(state, vid, node, origin)
    empty = 0
    if node != origin:
        er = _empty_route(state, node, origin)
        empty = er['duration'] if er is not None else reposition_cost(node, origin)
    base = max(state.veh_free[vid], state.now, *ready, floor)
    pending_empty = None
    if node != origin:
        er = _empty_route(state, node, origin)
        mine = [l for l in state.empty_legs
                if l['vid'] == vid and l['from'] == node
                and l['to'] == origin and l['depart'] == state.veh_free[vid]]
        if not mine:
            # 先验证候选空驶腿，但仅在装载腿也成功后提交，避免失败尝试留下
            # 幽灵道路占用，令后续所有候选永久冲突。
            if _seg_conflict(state, er, state.veh_free[vid]):
                return None
            pending_empty = {'vid': vid, 'from': node, 'to': origin,
                             'depart': state.veh_free[vid], 'route': er,
                             'label': f'empty{vid}'}
    # 车辆维护窗：装载腿 [load, unload_end) 不得落入 vehicle_maintenance[vid]
    vmaint = ins.get('vehicle_maintenance', {}).get(vid, [])
    for shift in range(0, allow_wait + 1):
        load = base + shift
        depart = load + 1
        arrive = depart + duration
        unload_end = arrive + 1
        if any(load < b and a < unload_end for a, b in vmaint):
            # 推到该维护窗之后
            jump = max((b - load for a, b in vmaint
                        if load < b and a < unload_end), default=1)
            shift += max(1, jump) - 1
            continue
        if _road_conflict(state, origin, depart, duration):
            continue
        if _conflicts_with_idle_returns(state, _loaded_route(state, origin),
                                        depart, vid):
            continue
        if not _dock_ok(state, origin, load, unload_end, False, vid=vid):
            continue
        # G 出口容量投影：装载即占出口 [proc_end, load)，本卷加入后峰值不得超 cap。
        # 超容时不装载本卷（等 premove 转移或峰值回落），但 B 卷装载不受影响。
        capo = ins.get('outlet_capacity', {}).get('G')
        if origin == 'G' and capo is not None:
            iv = []
            for jid2, rec2 in state.jobs.items():
                if not (rec2['new'] and not rec2['buf']
                        and rec2['state'] in ('processed', 'loaded')):
                    continue
                if rec2['state'] == 'loaded':
                    tr2 = next(t for t in state.trips if t['id'] == rec2['trip'])
                    if tr2['origin'] != 'G':
                        continue
                    iv.append((rec2['processing'][1], tr2['load']))
                else:
                    iv.append((rec2['processing'][1], load))
            if _peak_over(capo, iv) and not state.premove_planned:
                # 只在有 premove 计划在途时容忍暂时超容；否则推迟装载
                continue
        # 接货队列：[UE, UE+reception_time) 在 P
        rc = ins.get('reception_capacity')
        if rc is not None:
            rtime = ins.get('reception_time', 1)
            iv = [(t['unload_end'], t['unload_end'] + rtime) for t in state.trips]
            iv.append((unload_end, unload_end + rtime))
            if _peak_over(rc, iv):
                continue
        if pending_empty is not None:
            if commit:
                state.empty_legs.append(pending_empty)
        rec = {'id': f't{state.trips_used}', 'origin': origin, 'dest': 'P',
               'coils': list(coils), 'vehicle': vid, 'load': load,
               'depart': depart, 'arrive': arrive, 'unload_end': unload_end}
        if not commit and pending_empty is not None:
            rec['empty_leg'] = pending_empty
        return rec
    return None


def premove_dispatch(state):
    """缓存预移（G->B）：当 G 出口积压超出口容量时触发。"""
    ins = state.ins
    cap = ins.get('outlet_capacity', {}).get('G', 10 ** 9)
    if cap >= 10 ** 9:
        return []
    # 出口驻留的卷：已加工未装载（[proc_end, now)）+ 已装载未出发（[proc_end, load)）。
    # replay 按 [proc_end, 首次 G 装载) 计峰；装载即占用出口直到车次离开。
    waiting = []
    for jid, rec in state.jobs.items():
        if rec['new'] and not rec['buf'] and rec['state'] in ('processed', 'loaded'):
            if rec['state'] == 'loaded':
                tr = next(t for t in state.trips if t['id'] == rec['trip'])
                if tr['origin'] != 'G':
                    continue
                waiting.append((rec['processing'][1], tr['load'], jid))
            else:
                waiting.append((rec['processing'][1], None, jid))
    # 当前峰值（processed 卷驻留到 now，loaded 卷驻留到其 load）：超容量立即触发
    # 预移，把驻留最久的 processed 卷转入缓存路径。
    iv = [(pe, ld if ld is not None else state.now) for pe, ld, _ in waiting]
    over_capacity = _peak_over(cap, iv)
    bcap = ins.get('buffer', {}).get('capacity', 10 ** 9)
    buf_live = sum(1 for rec in state.jobs.values()
                   if rec['buf'] and rec['state'] != 'delivered')
    if buf_live >= bcap:
        return []
    events = []
    # 待预移卷：超容量的最旧 processed 卷 + 历史标记 buf 但尚未成腿的卷（每 tick 重试）
    overflow = [jid for pe, ld, jid in sorted(waiting, key=lambda x: x[0])
                if ld is None]
    retry = [jid for jid, rec in state.jobs.items()
             if rec['new'] and rec['buf'] and rec['premove'] is None
             and rec['state'] == 'processed' and jid not in overflow]
    candidates = overflow if over_capacity else []
    for jid in retry:
        if jid not in candidates:
            candidates.append(jid)
    # 有预移计划在途时允许 G 装载继续（装载的卷等 premove 完成后仍占出口到其 load，
    # 峰值由 premove 转移回落）；无计划且超容则本 tick 先解决预移。
    state.premove_planned = bool(candidates)
    for jid in candidates:
        if buf_live >= bcap:
            break
        rec = state.jobs[jid]
        rec['buf'] = True
        vids = [vid for vid, t in state.veh_free.items() if t <= state.now]
        if not vids:
            break
        vid = min(vids, key=lambda v: state.veh_free[v])
        node = state.veh_pos[vid]
        # 空车腿：与 _schedule_trip 同口径，注册进 state.empty_legs 并避开占用
        prev = [t for t in state.trips if t['vehicle'] == vid]
        prev_ue = max((t['unload_end'] for t in prev), default=0)
        if node != 'G':
            er = _empty_route(state, node, 'G')
            mine = [l for l in state.empty_legs
                    if l['vid'] == vid and l['from'] == node
                    and l['to'] == 'G' and l['depart'] == state.veh_free[vid]]
            if not mine:
                if _seg_conflict(state, er, state.veh_free[vid],
                                 skip_label=f'empty{vid}'):
                    rec['buf'] = False
                    continue
                state.empty_legs.append({'vid': vid, 'from': node, 'to': 'G',
                                         'depart': state.veh_free[vid],
                                         'route': er, 'label': f'empty{vid}'})
            load_floor = state.veh_free[vid] + er['duration'] + state.body + state.gap
        else:
            load_floor = max(prev_ue, 0) if prev else 0
        start = max(state.veh_free[vid], rec['processing'][1], state.now, load_floor)
        dur = emit.route_duration(ins, 'G', 'B')
        route = next(r for r in ins['routes'].values()
                     if r['source'] == 'G' and r['destination'] == 'B')
        vmaint = ins.get('vehicle_maintenance', {}).get(vid, [])
        placed = False
        for shift in range(0, 200):
            cand_load = start + shift
            cand_depart = cand_load + 1
            cand_ue = cand_depart + dur + 1
            if _seg_conflict(state, route, cand_depart):
                continue
            if any(cand_load < b and a < cand_ue for a, b in vmaint):
                jump = max((b - cand_load for a, b in vmaint
                            if cand_load < b and a < cand_ue), default=1)
                shift += max(1, jump) - 1
                continue
            tid = state.trips_used
            state.trips_used += 1
            rec_premove = {'id': f't{tid}', 'origin': 'G', 'dest': 'B',
                           'coils': [jid], 'vehicle': vid, 'load': cand_load,
                           'depart': cand_depart, 'arrive': cand_depart + dur,
                           'unload_end': cand_depart + dur + 1}
            state.trips.append(rec_premove)
            rec['premove'] = rec_premove['id']
            rec['premoved'] = False
            rec['state'] = 'premoving'
            state.veh_free[vid] = rec_premove['unload_end']
            state.veh_pos[vid] = 'B'
            buf_live += 1
            events.append(rec_premove)
            placed = True
            break
        if not placed:
            rec['buf'] = False                # 回滚：留待下一 tick
    return events


def _progress_signature(state):
    """用于看门狗的单调进度指纹；只在有新事件落地时变化。"""
    return (
        len(state.released),
        len(state.trips),
        sum(1 for rec in state.jobs.values() if rec['proc_machine'] is not None),
        sum(1 for rec in state.jobs.values() if rec['trip'] is not None),
        sum(1 for rec in state.jobs.values() if rec['packaging'] is not None),
    )


def run(instance, machine_rule='spt', vehicle_rule='nearest', seed=0, horizon=None,
        max_ticks=5000, stall_limit=50, job_priority=None):
    """主事件循环。返回 (sol dict, 统计)。出口闸门由调用方 replay_full 检查。

    ``max_ticks`` 是仿真时钟上限。 ``stall_limit`` 是连续无状态进展的循环
    次数上限：死锁时时间轴仍会逐 tick 前进，但订单/车次/加工/包装状态都不
    再变化；超过该上限立即抛 RuntimeError，避免长时间空转。
    """
    if stall_limit < 1:
        raise ValueError('stall_limit must be >= 1')
    state = SimState(instance, machine_rule, vehicle_rule, seed, job_priority)
    rel = {o['id']: o['release'] for o in instance['orders']}
    H = horizon or instance['H']
    guard = 0
    signature = _progress_signature(state)
    stalled = 0
    while True:
        guard += 1
        if guard > 100000:
            raise RuntimeError('event loop guard tripped: no progress')
        if state.now > max_ticks:
            raise RuntimeError(f'sim tick {state.now} over max_ticks {max_ticks}: '
                               f'unable to complete schedule')

        # 1) 订单释放
        while state.release_events and state.release_events[0][0] <= state.now:
            state.released.add(state.release_events.pop(0)[1])

        # 2) 加工完成 -> processed
        while state.pending_proc and state.pending_proc[0][0] <= state.now:
            _, machine, jid = heapq.heappop(state.pending_proc)
            rec = state.jobs[jid]
            if rec['state'] == 'processing':
                rec['state'] = 'processed'

        # 3) 机器分派（加工 + 包装）
        for ev in machine_dispatch(state):
            heapq.heappush(state.pending_proc, ev)
        for ev in pack_dispatch(state):
            heapq.heappush(state.pending_pack, ev)

        # 4) 车辆分派：先预移（出口压力管理），再交付装载
        premove_dispatch(state)
        vehicle_dispatch(state)

        # 5) 车次到达：装载腿到 P 的卷转 delivered；预移腿到 B 的卷回 processed
        for t in state.trips:
            if t['unload_end'] <= state.now:
                for jid in t['coils']:
                    jrec = state.jobs[jid]
                    if t['dest'] == 'P' and jrec['state'] == 'loaded':
                        jrec['state'] = 'delivered'
                    elif t['dest'] == 'B' and jrec['state'] == 'premoving':
                        jrec['state'] = 'processed'
                        jrec['premoved'] = True

        # 6) 终止检查
        if all(rec['state'] == 'packaged' for rec in state.jobs.values()):
            break

        # 6b) 无进展看门狗：死锁时 now 会逐 tick 增加，但上述事件始终不落地。
        current = _progress_signature(state)
        if current != signature:
            signature = current
            stalled = 0
        else:
            stalled += 1
            if stalled >= stall_limit:
                remaining = sum(1 for rec in state.jobs.values()
                                if rec['state'] != 'packaged')
                raise RuntimeError(
                    f'simulation stalled at tick {state.now}: no state progress '
                    f'for {stalled} iterations ({remaining} coils unfinished, '
                    f'{len(state.trips)} trips committed)')

        # 7) 时间推进：取下一个最早相关事件
        nxt = [e[0] for e in state.pending_proc if e[0] > state.now]
        nxt += [t for t in state.veh_free.values() if t > state.now]
        for t in state.trips:
            if t['arrive'] > state.now:
                nxt.append(t['arrive'])
            if t['unload_end'] > state.now:
                nxt.append(t['unload_end'])
        nxt += [t for m, t in state.machine_free.items() if t > state.now]
        nxt += [r[0] for r in state.release_events if r[0] > state.now]
        if not nxt:
            state.now += 1
        else:
            state.now = max(state.now + 1, min(nxt))

    # 收尾前按已确定的首次装载时刻做一次 JIT 后移，避免最早开工策略人为制造
    # 出口驻留峰值；不改变机器顺序、车辆时刻或目标完工时间。
    _retime_processing_jit(state)

    # 收尾：终端停车容量检查。若超过任一节点容量，把富余车辆空驶回其初始节点
    #（空车腿占用道路资源，与 replay 的 C8/B3 一致）。
    _settle_terminal_parking(state)
    sol = emit.finalize_sol(instance, {'jobs': state.jobs, 'trips': state.trips})
    stats = {'ticks': state.now, 'trips': len(state.trips),
             'makespan': sol['makespan']}
    return sol, stats


def _settle_terminal_parking(state):
    """终态停车超容时，给富余车辆追加一次空载 G->B 转场（coils 为空）。

    replay 的 B2 只统计最后一腿终点到 U 的终端停车：若 P 终端停车超容量，追加
    一条空载 G->B 车次把最后一辆车的终点改到 B（cap 2）。该腿路线是合法的
    rk[('G','B')] 模板，replay 的路权/跟驰检查同样适用，所以先查冲突。
    """
    ins = state.ins
    U = ins['U']
    park = defaultdict(list)
    for t in state.trips:
        park[t['origin']].append((t['load'], t['depart']))
        park[t['dest']].append((t['arrive'], t['unload_end']))
    for vid in state.veh_free:
        legs = sorted([t for t in state.trips if t['vehicle'] == vid],
                      key=lambda t: t['unload_end'])
        if legs:
            park[legs[-1]['dest']].append((legs[-1]['unload_end'], U))
    cap_p = ins.get('parking_capacity', {}).get('P', 10 ** 9)
    while cap_p < 10 ** 9 and _peak_over(cap_p, park['P']):
        # 找最后一腿在 P、且未被维护窗阻断的车，把它的终点改到 B（空载 G->B 需先
        # 空驶回 G；空驶腿注册进 empty_legs，G->B 腿作为 coils=[] 的车次追加）
        moved = False
        vids = sorted(state.veh_free,
                      key=lambda v: max((t['unload_end'] for t in state.trips
                                         if t['vehicle'] == v), default=0))
        for vid in vids:
            legs = sorted([t for t in state.trips if t['vehicle'] == vid],
                          key=lambda t: t['unload_end'])
            if not legs or legs[-1]['dest'] != 'P':
                continue
            ue = legs[-1]['unload_end']
            vmaint = ins.get('vehicle_maintenance', {}).get(vid, [])
            er = _empty_route(state, 'P', 'G')
            # 空驶腿（P->G）
            if _seg_conflict(state, er, ue, skip_label=f'empty{vid}'):
                continue
            if any(ue < b and a < ue + er['duration'] for a, b in vmaint):
                continue
            state.empty_legs.append({'vid': vid, 'from': 'P', 'to': 'G',
                                     'depart': ue, 'route': er,
                                     'label': f'empty{vid}'})
            g_arrive = ue + er['duration']
            load = max(g_arrive, ue + er['duration'] + state.body + state.gap)
            dur = emit.route_duration(ins, 'G', 'B')
            route = next(r for r in ins['routes'].values()
                         if r['source'] == 'G' and r['destination'] == 'B')
            placed = False
            for shift in range(0, 100):
                cand_load = load + shift
                cand_depart = cand_load + 1
                cand_ue = cand_depart + dur + 1
                if _seg_conflict(state, route, cand_depart):
                    continue
                if any(cand_load < b and a < cand_ue for a, b in vmaint):
                    continue
                tid = state.trips_used
                state.trips_used += 1
                state.trips.append({'id': f't{tid}', 'origin': 'G', 'dest': 'B',
                                    'coils': [], 'vehicle': vid, 'load': cand_load,
                                    'depart': cand_depart,
                                    'arrive': cand_depart + dur,
                                    'unload_end': cand_ue})
                state.veh_pos[vid] = 'B'
                park['P'].remove((ue, U))
                park['B'].append((cand_ue, U))
                moved = True
                placed = True
                break
            if placed:
                break
        if not moved:
            break
            if not moved:
                break
