"""独立回放：机器阶段、源匹配与总耦合模型的解检查器。

三个回放函数都**不复用任何 CP 约束**，只从原语（字段、几何证书、换型代价、
换位/空车腿代价）重新计算，从而保证「求解器输出」与「验证判定」互相独立。它们
只依赖数据层与几何层，绝不 import 模型层。

运行时错误字符串保持英文——它们是账本 grep 的 token 与验证契约。
"""
from collections import defaultdict

from ..data.contract import changeover_cost
from ..geometry import certificates as cert
from ..geometry.loading import has_feasible_layout, loading_catalog
from ..geometry.motion import reposition_cost, route_template2


def replay_machines(instance, sol):
    """机器阶段解的独立回放；不复用任何 CP 约束。"""
    errors = []
    data = {j['id']: j for j in instance['jobs']}
    rel = {o['id']: o['release'] for o in instance['orders']}
    on_machine = defaultdict(list)
    for jid, rec in sol['jobs'].items():
        j = data[jid]
        r = rel[j['order']]
        ps, pe = rec['packaging']
        pm = rec['pack_machine']
        if pm not in j['eligible_packagers']:
            errors.append(f'{jid}: packager {pm} not eligible')
        elif pe - ps != j['packaging_by_packager'][pm]:
            errors.append(f'{jid}: packaging duration mismatch')
        on_machine[pm].append((ps, pe, j['product'], jid, 'P'))
        if j.get('initial_stock_id'):
            if rec['processing'] is not None:
                errors.append(f'{jid}: stock incorrectly processed')
            if ps < r:
                errors.append(f'{jid}: packaging before release')
        else:
            gs, ge = rec['processing']
            gm = rec['proc_machine']
            if gm not in j['eligible_machines']:
                errors.append(f'{jid}: machine {gm} not eligible')
            elif ge - gs != j['processing_by_machine'][gm]:
                errors.append(f'{jid}: processing duration mismatch')
            if gs < r:
                errors.append(f'{jid}: processing before release')
            if ps < ge:
                errors.append(f'{jid}: packaging before processing end')
            on_machine[gm].append((gs, ge, j['product'], jid, 'G'))
    for machine, rows in on_machine.items():
        rows.sort()
        for (s, e, prod, jid, _), (s2, e2, prod2, jid2, stg2) in zip(rows, rows[1:]):
            if s2 < e:
                errors.append(f'{machine}: overlap {jid}/{jid2}')
            elif prod != prod2 and s2 - e < changeover_cost(instance, stg2, prod, prod2):
                errors.append(f'{machine}: changeover {jid}->{jid2} gap {s2 - e} short')
        for s, e, prod, jid, _ in rows:
            for a, b in instance.get('maintenance', {}).get('machine:' + machine, []):
                if s < b and a < e:
                    errors.append(f'{jid}@{machine}: inside maintenance [{a},{b})')
    return {'valid': not errors, 'errors': errors}


def replay_source(instance, sol):
    """源匹配解的独立回放；不复用任何 CP 约束。"""
    errors = []
    data = {j['id']: j for j in instance['jobs']}
    rel = {o['id']: o['release'] for o in instance['orders']}
    pool = {s['id']: s for s in instance.get('inventory_pool', [])}
    used, on_machine = defaultdict(int), defaultdict(list)
    for jid, rec in sol['jobs'].items():
        j, r = data[jid], rel[data[jid]['order']]
        ps, pe = rec['packaging']
        pm = rec['pack_machine']
        if pe - ps != j['packaging_by_packager'][pm]:
            errors.append(f'{jid}: packaging duration')
        if ps < r:
            errors.append(f'{jid}: packaging before release')
        on_machine[pm].append((ps, pe, j['product'], jid, 'P'))
        if rec['new']:
            if rec['stock'] is not None:
                errors.append(f'{jid}: new and stock both set')
            gs, ge = rec['processing']
            gm = rec['proc_machine']
            if gm not in j['eligible_machines']:
                errors.append(f'{jid}: ineligible machine')
            elif ge - gs != j['processing_by_machine'][gm]:
                errors.append(f'{jid}: processing duration')
            if ps < ge:
                errors.append(f'{jid}: packaging before processing')
            on_machine[gm].append((gs, ge, j['product'], jid, 'G'))
        else:
            sid = rec['stock']
            if sid is None:
                errors.append(f'{jid}: no source selected')
            else:
                used[sid] += 1
                if pool[sid]['product'] != j['product']:
                    errors.append(f'{jid}: incompatible stock {sid}')
            if rec['processing'] is not None:
                errors.append(f'{jid}: stock incorrectly processed')
    for sid, c in used.items():
        if c > 1:
            errors.append(f'{sid}: used {c} times')
    for machine, rows in on_machine.items():
        rows.sort()
        for (s, e, prod, jid, _), (s2, e2, prod2, jid2, stg2) in zip(rows, rows[1:]):
            if s2 < e:
                errors.append(f'{machine}: overlap {jid}/{jid2}')
            elif prod != prod2 and s2 - e < changeover_cost(instance, stg2, prod, prod2):
                errors.append(f'{machine}: changeover {jid}->{jid2} short')
        for s, e, prod, jid, _ in rows:
            for a, b in instance.get('maintenance', {}).get('machine:' + machine, []):
                if s < b and a < e:
                    errors.append(f'{jid}@{machine}: in maintenance')
    return {'valid': not errors, 'errors': errors}


def replay_full(instance, sol):
    """总耦合调度解的独立回放；不复用任何 CP 约束。

    从原语逐项重算：钢卷->车次成员、库存唯一使用、2D 布局/重量/混装证书、转弯
    能力、机器 NoOverlap + 换型 + 维护、道路互斥（含空车腿）、跟驰下界、泊位/
    停车/接货点容量、以及因果 U3 分层恒等式。任何失败都给出英文错误串（账本
    token）。
    """
    errors = []
    data = {j['id']: j for j in instance['jobs']}
    pool = {s['id']: s for s in instance['inventory_pool']}
    vmap = {v['id']: v for v in instance['vehicles']}
    vinit = {v['id']: v['initial'] for v in instance['vehicles']}
    routes = instance['routes']
    rel = {o['id']: o['release'] for o in instance['orders']}
    trips = {t['id']: t for t in sol['trips']}
    used_stock = defaultdict(int)
    rk = {('G', 'P'): 'G', ('B', 'P'): 'B', ('G', 'B'): 'GB'}
    for jid, rec in sol['jobs'].items():
        if rec['trip'] not in trips or jid not in trips[rec['trip']]['coils']:
            errors.append(f'{jid}: trip membership mismatch')
            continue
        dtr = trips[rec['trip']]
        if dtr['dest'] != 'P':
            errors.append(f'{jid}: delivery trip does not end at P')
        if rec['new'] and not rec['buf']:
            if (dtr['origin'], dtr['dest']) != ('G', 'P'):
                errors.append(f'{jid}: direct new coil not on a G->P trip')
        elif rec['new'] and rec['buf']:
            if (dtr['origin'], dtr['dest']) != ('B', 'P'):
                errors.append(f'{jid}: buffered coil delivery not on a B->P trip')
            pm = rec['premove']
            if pm is None or pm not in trips or jid not in trips[pm]['coils']:
                errors.append(f'{jid}: buffered coil missing G->B premove')
            elif (trips[pm]['origin'], trips[pm]['dest']) != ('G', 'B'):
                errors.append(f'{jid}: premove not on a G->B trip')
        else:
            if (dtr['origin'], dtr['dest']) != ('B', 'P'):
                errors.append(f'{jid}: stock coil not on a B->P trip')
            sid = rec['stock']
            dims = instance.get('compat_dims', ['product'])
            if sid is None or any(pool[sid].get(d) != data[jid].get(d) for d in dims):
                errors.append(f'{jid}: incompatible stock')
            else:
                used_stock[sid] += 1
    for sid, c in used_stock.items():
        if c > 1:
            errors.append(f'{sid}: used {c} times')
    for t in sol['trips']:
        items = [{'mass': data[c]['mass'], 'width': data[c]['width'],
                  'length': data[c]['length'], 'mixing_class': data[c]['mixing_class']}
                 for c in t['coils']]
        veh = vmap[t['vehicle']]
        # 空车次在物理上无意义：不载货却占用道路资源、停车位与车辆时段。
        # CP 侧有 used <= sum(members)，此处必须同样拒绝，否则两套引擎对同一
        # 解的判定不一致（实测 12x4/seed1 的启发式就产出过 coils=[] 的 G->B）。
        if not t['coils']:
            errors.append(f't{t["id"]}: empty trip (no coils loaded)')
        if sum(it['mass'] for it in items) > veh['max_load']:
            errors.append(f't{t["id"]}: overweight')
        if 'layout' in t:   # Step 2: 对见证的放置/朝向做精确二维证书
            lay = cert.layout_certificate(t['layout']['items'], veh,
                                          t['layout']['placements'],
                                          orientations=t['layout'].get('orientations'))
            if lay['status'] != 'VALID':
                errors.append(f't{t["id"]}: 2D certificate {lay["status"]} '
                              f'{lay.get("violations", lay.get("reason"))}')
            if not has_feasible_layout(veh, t['layout']['items']):
                errors.append(f't{t["id"]}: no valid 2D placement (lambda<=>a)')
        if len({it['mixing_class'] for it in items}) > 1:
            errors.append(f't{t["id"]}: incompatible mix')
        # Step 4: 分配车辆的转弯能力必须容纳装载包络。
        if 'turn_radius' in instance:
            env_w = max((data[c]['width'] for c in t['coils']), default=1)
            env_l = sum(data[c]['length'] for c in t['coils']) + instance.get('body_length', 2)
            R = instance['turn_radius']
            swept = ((R + env_w) ** 2 + (env_l / 2) ** 2) ** 0.5 - R if R > 0 else env_w
            if swept > veh.get('turn_capability', swept) + 1e-9:
                errors.append(f't{t["id"]}: turn capability {veh.get("turn_capability")} '
                              f'< swept {swept:.3f}')
        route = routes[rk[(t['origin'], t['dest'])]]
        if t['arrive'] - t['depart'] != route['duration']:
            errors.append(f't{t["id"]}: travel duration')
    mach = defaultdict(list)
    for jid, rec in sol['jobs'].items():
        j, tr, r = data[jid], trips[rec['trip']], rel[data[jid]['order']]
        buffered = bool(rec.get('buf')) and rec['premove'] is not None
        first_load = trips[rec['premove']]['load'] if buffered else tr['load']
        if rec['new']:
            gs, ge = rec['processing']
            if ge - gs != j['processing_by_machine'][rec['proc_machine']]:
                errors.append(f'{jid}: processing duration')
            if gs < r:
                errors.append(f'{jid}: processing before release')
            if ge > first_load:
                errors.append(f'{jid}: load before processing end')
            if buffered:
                if trips[rec['premove']]['load'] < r:
                    errors.append(f'{jid}: premove before release')
                if trips[rec['premove']]['unload_end'] > tr['load']:
                    errors.append(f'{jid}: buffered second leg loads before arrival at B')
            mach[rec['proc_machine']].append((gs, ge, j['product'], jid, 'G'))
        else:
            if rec['processing'] is not None:
                errors.append(f'{jid}: stock incorrectly processed')
            if tr['load'] < r:
                errors.append(f'{jid}: load before release')
        ps, pc = rec['packaging']
        if pc - ps != j['packaging_by_packager'][rec['pack_machine']]:
            errors.append(f'{jid}: packaging duration')
        if ps < tr['unload_end']:
            errors.append(f'{jid}: packaging before unload')
        mach[rec['pack_machine']].append((ps, pc, j['product'], jid, 'P'))
    for mc, rows in mach.items():
        rows.sort()
        for (s, e, pr, ji, _), (s2, e2, pr2, ji2, stg2) in zip(rows, rows[1:]):
            if s2 < e:
                errors.append(f'{mc}: overlap {ji}/{ji2}')
            elif pr != pr2 and s2 - e < changeover_cost(instance, stg2, pr, pr2):
                errors.append(f'{mc}: changeover {ji}->{ji2} short')
        for s, e, pr, ji, _ in rows:
            for a, b in instance['maintenance'].get('machine:' + mc, []):
                if s < b and a < e:
                    errors.append(f'{ji}@{mc}: in maintenance')
    road, veh = defaultdict(list), defaultdict(list)
    for t in sol['trips']:
        route = routes[rk[(t['origin'], t['dest'])]]
        for seg in route['path']:
            road[seg['resource']].append((t['depart'] + seg['offset'],
                                          t['depart'] + seg['offset'] + seg['duration'], t['id']))
        veh[t['vehicle']].append((t['load'], t['unload_end'], t['id'], t['origin'], t['dest']))
    # B3: 连续车次之间的空车换位腿也占用道路资源。
    for vid, legs in veh.items():
        seq = sorted(legs)
        for (pls, pue, pt, porg, pdst), (ls, ue, tid, org, dst) in zip(seq, seq[1:]):
            if pdst != org:
                for seg in route_template2(pdst, org)['path']:
                    road[seg['resource']].append((pue + seg['offset'],
                                                  pue + seg['offset'] + seg['duration'], f'empty{pt}>{tid}'))
    for res, iv in road.items():
        # 道路占用标签有 int（装载车次 id）与 str（空车腿 'empty…'）两种，排序只按
        # (起, 止) 时间即可，避免混型标签参与比较。
        o = sorted(iv, key=lambda r: (r[0], r[1]))
        for (s, e, x), (s2, e2, x2) in zip(o, o[1:]):
            if s2 < e:
                errors.append(f'{res}: exclusivity conflict {x}/{x2}')
    for vid, iv in veh.items():
        o = sorted(iv)
        # C12: 车辆维护窗口不得与任何车次（load..unload_end）重叠。
        for a, b in instance.get('vehicle_maintenance', {}).get(vid, []):
            for (ls, ue, tid, org, dst) in o:
                if ls < b and a < ue:
                    errors.append(f'{tid}@{vid}: in vehicle maintenance [{a},{b})')
        for pos, (ls, ue, tid, org, dst) in enumerate(o):
            if pos == 0:
                if ls < reposition_cost(vinit[vid], org):
                    errors.append(f'{vid}: first trip before reposition')
                # Step 3 (C8): 车场->首车次的空车腿也占用道路资源。
                if vinit[vid] != org:
                    for seg in route_template2(vinit[vid], org)['path']:
                        road[seg['resource']].append((seg['offset'], seg['offset'] + seg['duration'],
                                                      f'depot{vid}>{tid}'))
            else:
                pls, pue, pt, porg, pdst = o[pos - 1]
                if ls < pue:
                    errors.append(f'{vid}: overlap {pt}/{tid}')
                elif ls < pue + reposition_cost(pdst, org):
                    errors.append(f'{vid}: teleport {pt}->{tid}')
    # A1: 每份订单的每个钢卷都必须出现；订单完成 = 其钢卷完成时刻的最大值。
    for o in instance['orders']:
        if any(jid not in sol['jobs'] for jid in o['jobs']):
            errors.append(f"{o['id']}: missing coil in solution")

    # A4: 出口/入口逐点容量，且 delta 直装不产生出口占位。
    def _peak(intervals):
        ev = []
        for s, e in intervals:
            if e > s:
                ev += [(s, 1), (e, -1)]
        ev.sort(key=lambda x: (x[0], x[1]))
        cur = peak = 0
        for _, d in ev:
            cur += d
            peak = max(peak, cur)
        return peak
    outlet, inlet, buf_iv = defaultdict(list), [], []
    for jid, rec in sol['jobs'].items():
        tr = trips[rec['trip']]
        buffered = bool(rec.get('buf')) and rec['premove'] is not None
        first_load = trips[rec['premove']]['load'] if buffered else tr['load']
        node = trips[rec['premove']]['origin'] if buffered else tr['origin']
        if rec['new']:
            if rec['delta']:
                if first_load != rec['processing'][1]:
                    errors.append(f'{jid}: delta direct-load but load != processing end')
            else:
                outlet[node].append((rec['processing'][1], first_load))
        inlet.append((tr['unload_end'], rec['packaging'][0]))
        if buffered:                                   # 缓存卷在 B 等待
            buf_iv.append((trips[rec['premove']]['unload_end'], tr['load']))
        elif not rec['new']:                           # 库存卷从其装载时刻起占用 B
            buf_iv.append((0, tr['load']))
    for node, iv in outlet.items():
        capn = instance.get('outlet_capacity', {}).get(node, len(iv))
        if _peak(iv) > capn:
            errors.append(f'outlet {node}: peak {_peak(iv)} over {capn}')
    capin = instance.get('inlet_capacity', {}).get('P', len(inlet))
    if _peak(inlet) > capin:
        errors.append(f'inlet P: peak {_peak(inlet)} over {capin}')
    bcap = instance.get('buffer', {}).get('capacity', len(buf_iv))
    if _peak(buf_iv) > bcap:
        errors.append(f'buffer B: peak {_peak(buf_iv)} over {bcap}')
    # B1: 有限装卸泊位。装载泊位 [load, load+1) 在起点，卸货泊位 [arrive, unload_end) 在终点。
    if 'dock_capacity' in instance:
        dock = defaultdict(list)
        for t in sol['trips']:
            dock[t['origin']].append((t['load'], t['load'] + 1))
            dock[t['dest']].append((t['arrive'], t['unload_end']))
        for node, iv in dock.items():
            capd = instance['dock_capacity'].get(node, len(iv))
            if _peak(iv) > capd:
                errors.append(f'dock {node}: peak {_peak(iv)} over {capd}')
    # B2: 节点停车容量，含每辆车终点节点的终端停车 [last UE, U)。
    park_iv = defaultdict(list)
    for t in sol['trips']:
        park_iv[t['origin']].append((t['load'], t['depart']))
        park_iv[t['dest']].append((t['arrive'], t['unload_end']))
    Uterm = instance['U']
    for vid, legs in veh.items():
        _, ue, _, _, dst = max(legs, key=lambda x: x[1])
        # 收尾转场可能让车辆最终停在与最后一腿不同的节点（用空驶腿表达）。
        if sol.get('terminal_node', {}).get(vid) is not None:
            dst = sol['terminal_node'][vid]
        park_iv[dst].append((ue, Uterm))
        # G1-5: 起点空闲停车：[0, first LS) 在车辆初始节点。
        first_ls = min(l[0] for l in legs)
        init_node = vinit[vid]
        park_iv[init_node].append((0, max(0, first_ls - reposition_cost(init_node, legs[0][3]))))
    for node, iv in park_iv.items():
        capp = instance.get('parking_capacity', {}).get(node, len(iv))
        if _peak(iv) > capp:
            errors.append(f'parking {node}: peak {_peak(iv)} over {capp}')
    # Step 3: 接货队列。每次卸载在 UE 之后占用一个接货位 reception_time 时长；
    # 逐点检查容量。字段缺失 -> NOT_ASSESSED。
    if 'reception_capacity' in instance:
        rtime = instance.get('reception_time', 1)
        recept = [(t['unload_end'], t['unload_end'] + rtime) for t in sol['trips']]
        capr = instance['reception_capacity']
        if _peak(recept) > capr:
            errors.append(f'reception P: peak {_peak(recept)} over {capr}')
    # D (Step 1): 因果分层 U3，独立重算（无环）。empty_move 与经过时间和 (UE-t0)
    # 从原语重算：空车腿从车辆序列重建，t0 从机器回放（release + 已验证的加工结束）。
    # 道路/泊位/车辆拆分机制在 causal_u3.py 中单独验证。
    if 'u3' in sol:
        relmap = {o['id']: o['release'] for o in instance['orders']}
        t_empty = 0
        for vid, legs in veh.items():
            seq = sorted(legs)
            first = seq[0]
            if vinit[vid] != first[3]:
                t_empty += route_template2(vinit[vid], first[3])['duration']   # 车场->首腿
            for (pls, pue, pt, porg, pdst), (ls, ue, tid, org, dst) in zip(seq, seq[1:]):
                if pdst != org:
                    t_empty += route_template2(pdst, org)['duration']
        t_loaded = sum(routes[rk[(t['origin'], t['dest'])]]['duration']
                       for t in sol['trips'])
        t_move = t_empty + t_loaded
        wait_replay = 0
        for jid, rec in sol['jobs'].items():
            tr = trips[rec['trip']]
            rele = relmap[data[jid]['order']]
            mc = rec['processing'][1] if rec['new'] else rele
            t0 = max(rele, mc)
            ue = tr['unload_end']
            wait_replay += ue - t0
            legs_ids = [rec['trip']] + ([rec['premove']] if rec.get('premove') is not None else [])
            base = sum(1 + routes[rk[(trips[li]['origin'], trips[li]['dest'])]]['duration'] + 1
                       for li in legs_ids)
            firstleg = trips[rec['premove']] if rec.get('premove') is not None else tr
            seq = sorted(veh[firstleg['vehicle']])
            vfree = reposition_cost(vinit[firstleg['vehicle']], firstleg['origin'])
            for pos, (ls, ue2, tid, org, dst) in enumerate(seq):
                if tid == firstleg['id']:
                    if pos > 0:
                        _, pue, _, _, pdst = seq[pos - 1]
                        vfree = pue + reposition_cost(pdst, org)
                    break
            w_vehicle = max(0, vfree - t0)
            if ue - t0 < base + w_vehicle:            # 物理下界必须成立
                errors.append(f'{jid}: U3 elapsed {ue - t0} below floor {base + w_vehicle}')
        # G1-1: 因果分层恒等式（回放侧）。每个钢卷的经过时间分解为
        #   UEc - t0 == base(每腿 2+dur) + gate(load - t0) + wtr(各腿出发驻留)
        #             + buf_wait(交付 LSc - 预移 gbUE，仅缓存卷)
        # 且模型钉死 gate == wv + wdk（车辆耦合 + 泊位层，无自由残差：自由残差会让
        # 求解器逃避因果拆分，在规模回放中被抓到）。
        base_total = 0
        gate_total = 0
        wtr_total = 0
        wdk_total = 0
        bm_total = 0
        buf_total = 0
        for jid, rec in sol['jobs'].items():
            tr_d = trips[rec['trip']]
            fl = trips[rec['premove']] if rec.get('premove') is not None else tr_d
            rele = relmap[data[jid]['order']]
            t0j = max(rele, rec['processing'][1] if rec['new'] else rele)
            legs = [rec['trip']] + ([rec['premove']] if rec.get('premove') is not None else [])
            base_total += sum(2 + routes[rk[(trips[li]['origin'], trips[li]['dest'])]]['duration']
                              for li in legs)
            gate_total += max(0, fl['load'] - t0j)
            # 钢卷所有腿（预移腿同样占道路时间）上的出发驻留
            wtr_total += sum(max(0, trips[li]['depart'] - trips[li]['load'] - 1) for li in legs)
            if rec.get('premove') is not None:
                buf_total += tr_d['load'] - trips[rec['premove']]['unload_end']
            # 重算两个未被经过时间恒等式捕获的目标分量：泊位层与 B_machine = F-E。
            if rec['new']:
                gs, ge = rec['processing']
                p = data[jid]['processing_by_machine'][rec['proc_machine']]
                bm_total += max(0, ge - gs - p)
            oh_r = max(0, fl['load'] - rec['processing'][1]) if rec['new'] else 0
            iw_r = max(0, rec['packaging'][0] - tr_d['unload_end'])
            wdk_r = oh_r + iw_r
            wdk_total += wdk_r
        elapsed_total = wait_replay
        # 恒等式：经过时间 elapsed = UE - t0 必须等于各层之和
        #   base(每腿 2+dur) + gate(首次装载 - t0) + wtr(各腿出发驻留)
        #   + buf(缓存驻留：交付装载 - 预移卸载)。
        # 入口等待 pack - UE 属于泊位层 W_dock（在下方 wdk_total 中核对），发生在
        # UE 之后，不落在经过时间 UE - t0 内，故不参与本恒等式。
        if base_total + gate_total + wtr_total + buf_total != elapsed_total:
            errors.append(f'causal decomposition mismatch: base+gate+wtr+buf '
                          f'{base_total + gate_total + wtr_total + buf_total}'
                          f' != elapsed {elapsed_total}')
        if sol['u3']['W_traffic'] != wtr_total:
            errors.append(f"W_traffic total {sol['u3']['W_traffic']} != replay {wtr_total}")
        if sol['u3']['W_dock'] != wdk_total:
            errors.append(f"W_dock total {sol['u3']['W_dock']} != replay {wdk_total}")
        if sol['u3']['B_machine'] != bm_total:
            errors.append(f"B_machine total {sol['u3']['B_machine']} != replay {bm_total}")
        if sol['u3']['T_move'] != t_move:
            errors.append(f"T_move {sol['u3']['T_move']} != replay {t_move}")
        if sol['u3']['total'] != t_move + wtr_total + wdk_total + bm_total:
            errors.append(f"U3 total {sol['u3']['total']} != replay "
                          f"{t_move + wtr_total + wdk_total + bm_total}")
        if sol['u3']['clamped_total'] != min(sol['u3']['total'], instance['H']):
            errors.append(f"U3 clamped {sol['u3']['clamped_total']} != "
                          f"min(total,H) {min(sol['u3']['total'], instance['H'])}")
        # G1-2 尾距清空（逐段真实语义，与模型一致）：
        # 车身在第 k 段上的区间是 [D+off-body, D+off+dur+body)。
        if instance.get('road_maintenance'):
            body_l = instance.get('body_length', 0)
            for t in sol['trips']:
                route = routes[rk[(t['origin'], t['dest'])]]
                for seg in route['path']:
                    seg_start = t['depart'] + seg['offset'] - body_l
                    seg_tail = t['depart'] + seg['offset'] + seg['duration'] + body_l
                    for a, b in instance['road_maintenance'].get('all', []):
                        if seg_start < b and a < seg_tail:
                            errors.append(f't{t["id"]}: body tail in road maintenance '
                                          f"seg {seg['resource']} [{a},{b})")
        # F2: 因果分层归因（回放侧）。每个钢卷的 W_traffic（超过就绪时刻的出发驻留）
        # 与 W_dock（出口驻留 + 入口等待）从原语重算，与模型钉死的分层变量比对。
        lay = sol['u3'].get('layers', {})
        for jid, rec in sol['jobs'].items():
            tr = trips[rec['trip']]
            buffered = rec.get('premove') is not None
            fl = trips[rec['premove']] if buffered else tr
            gload = fl['load']
            rele = relmap[data[jid]['order']]
            mc = rec['processing'][1] if rec['new'] else rele
            t0 = max(rele, mc)
            wtr_r = sum(max(0, trips[li]['depart'] - trips[li]['load'] - 1) for li in
                        [rec['trip']] + ([rec['premove']] if buffered else []))
            # 泊位层：入口等待 max(0, pack - UE)；出口驻留是 gate 槽位的一部分。
            # 模型 wdk = oh + iw，其中 oh = gload - proc_end（新卷）、iw = max(0, pack-UE)。
            # 回放必须与模型一致：oh = max(0, gload - proc_end)、iw = max(0, pack-UE)。
            oh_r = max(0, gload - mc) if rec['new'] else 0
            iw_r = max(0, rec['packaging'][0] - tr['unload_end'])
            wdk_r = oh_r + iw_r
            # 车辆层等待：gload - t0 减去出口驻留（泊位层在 gate 内的部分）。
            # 出发驻留 wtr 与入口等待 iw 都发生在首次装载之后，不属于 gate。
            wv_r = max(0, (gload - t0) - oh_r)
            if jid in lay:
                if lay[jid]['wtr'] != wtr_r:
                    errors.append(f'{jid}: W_traffic model {lay[jid]["wtr"]} != replay {wtr_r}')
                if lay[jid]['wdk'] != wdk_r:
                    errors.append(f'{jid}: W_dock model {lay[jid]["wdk"]} != replay {wdk_r}')
                if lay[jid]['wm'] != t0 - rele:
                    errors.append(f"{jid}: W_machine model {lay[jid]['wm']} != replay {t0 - rele}")
                if lay[jid]['wv'] != wv_r:
                    errors.append(f'{jid}: W_vehicle model {lay[jid]["wv"]} != replay {wv_r}')
    # G1-2（尾距清空，真实语义）：每条腿逐段车体区间。车身在第 k 段上占据
    # [D + off_k - body_x_k, A + 1)；卸载时车尾在 UE 时刻清出最后一段。回放检查
    # 每段平移后的区间是否落入道路维护。
    if instance.get('road_maintenance'):
        body = instance.get('body_length', 0)
        for t in sol['trips']:
            route = routes[rk[(t['origin'], t['dest'])]]
            segs = route['path']
            for k, seg in enumerate(segs):
                # 车头在 D+off 进入该段；车身提前 body 长度单位进入（下限 0），
                # 车尾在 head_enter + seg_dur + body 时刻清出该段
                seg_start = max(0, t['depart'] + seg['offset'] - body)
                seg_tail = t['depart'] + seg['offset'] + seg['duration'] + body
                for a, b in instance['road_maintenance'].get('all', []):
                    if seg_start < b and a < seg_tail:
                        errors.append(f't{t["id"]}: body tail in road maintenance '
                                      f"seg {seg['resource']} [{a},{b})")
    # Step 2（后半）：已实现车辆序列上的纵向跟驰 + 转弯扫掠。共享车头轨迹上同一
    # 车辆（含空车腿）的每一对连续腿都必须在断点满足 gap >= body_length + safe_gap；
    # 每个已用车次都必须通过转弯扫掠 vs 通道宽度。
    if 'turn_radius' in instance:
        for t in sol['trips']:
            items_w = sum(data[c]['length'] for c in t['coils'])
            cert_turn = cert.turn_sweep_certificate(
                {'length': items_w + instance.get('body_length', 2),
                 'width': max((data[c]['width'] for c in t['coils']), default=1)},
                instance['turn_radius'], instance['corridor_width'])
            if cert_turn['status'] != 'VALID':
                errors.append(f't{t["id"]}: turn sweep {cert_turn["status"]} swept={cert_turn.get("swept")}')
        vseq = {}
        for t in sol['trips']:
            vseq.setdefault(t['vehicle'], []).append((t['load'], t['unload_end'], t['id'], t['origin'], t['dest']))
        body = instance.get('body_length', 2)
        gap_need = body + instance.get('safe_gap', 1)
        for vid, legs in vseq.items():
            seq = sorted(legs)
            for (pls, pue, pt, porg, pdst), (ls, ue, tid, org, dst) in zip(seq, seq[1:]):
                if ls < pue:
                    errors.append(f'{vid}: follow overlap {pt}/{tid}')
                # 模型下界：同一车辆连续腿保持 body_length+safe_gap；非平凡空车腿
                # 额外清出其自身行驶时间。
                floor = pue + (route_template2(pdst, org)['duration'] if pdst != org else 0) \
                    + instance.get('body_length', 0) + instance.get('safe_gap', 0)
                if ls < floor:
                    errors.append(f'{vid}: follow floor {pt}->{tid}: {ls} < {floor}')
    return {'valid': not errors, 'errors': errors}
