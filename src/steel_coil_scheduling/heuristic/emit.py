"""sol dict 落地：把仿真产生的事件序列组装成与 FullModel.extract 完全同 schema 的解。

字段契约（replay_full 与 render_gantt 直接消费）：
  * sol['jobs'][jid] = {'new', 'buf', 'product', 'delta', 'stock', 'proc_machine',
    'processing', 'pack_machine', 'packaging', 'trip', 'premove', 't0'}
  * sol['trips'][t] = {'id', 'origin', 'dest', 'coils', 'vehicle', 'load',
    'depart', 'arrive', 'unload_end', 'layout': {'items', 'placements', 'orientations'}}
  * sol['u3'] 的分层字段由 emit 重算（与 replay 的分层恒等式一致）。

装载见证用 loading_catalog 选 feasible pattern；一卷时用 (0,0) 直放，多卷用
粗网格目录（step=2，秒级）保证 replay 的 2D 证书可过。
"""
from collections import defaultdict

from ..data.contract import changeover_cost
from ..geometry import certificates as cert
from ..geometry.loading import loading_catalog
from ..geometry.motion import reposition_cost

LAYOUT_STEP = 2          # 粗网格目录步长（仅回退路径使用）

_CATALOG_CACHE = {}      # (货台, 卷尺寸) -> placed 或 None，避免重复枚举


def place_coils(instance, coil_ids, vehicle, fallback_first_fit=True):
    """给 (钢卷集合, 车辆) 找一个证书合法的放置；返回 (placements, orientations)。

    通用策略：沿货台长边（y）单列堆叠，任意卷数都有解析解（每个卷宽 <= 货台宽、
    长度和 <= 货台长）。失败时回退到粗网格 loading_catalog（带缓存，避免重复
    枚举）。找不到时返回 None（调用方减少载量）。
    """
    data = {j['id']: j for j in instance['jobs']}
    items = [{'mass': data[c]['mass'], 'width': data[c]['width'],
              'length': data[c]['length'], 'mixing_class': data[c]['mixing_class']}
             for c in coil_ids]
    if not items:
        return [], []
    if all(it['width'] <= vehicle['deck_width'] for it in items) \
            and sum(it['length'] for it in items) <= vehicle['deck_length']:
        pls, y = [], 0
        for it in items:
            pls.append((0, y))
            y += it['length']
        return pls, [0] * len(items)
    # 回退：粗网格目录（带缓存）
    key = (vehicle['deck_width'], vehicle['deck_length'], vehicle['max_load'],
           tuple(sorted((it['width'], it['length'], it['mass']) for it in items)))
    if key in _CATALOG_CACHE:
        return _CATALOG_CACHE[key]
    cat = loading_catalog(vehicle, items, step=LAYOUT_STEP)
    placed = None
    if cat['status'] == cert.VALID and cat['patterns']:
        pat = cat['patterns'][0]              # generate() 返回 dict，loading_catalog 返回 list
        if isinstance(pat, dict):
            placed = (pat['placements'], pat['orientations'])
        else:
            placed = (pat, [0] * len(items))
    _CATALOG_CACHE[key] = placed
    return placed


def build_u3(instance, sol):
    """从 trips/jobs 原语重算 U3 分层（与 replay_full 的恒等式一致的独立实现）。"""
    routes = instance['routes']
    rk = {('G', 'P'): 'G', ('B', 'P'): 'B', ('G', 'B'): 'GB'}
    trips = {t['id']: t for t in sol['trips']}
    rel = {o['id']: o['release'] for o in instance['orders']}
    data = {j['id']: j for j in instance['jobs']}
    vinit = {v['id']: v['initial'] for v in instance['vehicles']}
    veh_seq = defaultdict(list)
    for t in sol['trips']:
        veh_seq[t['vehicle']].append((t['load'], t['unload_end'], t['origin'], t['dest'], t['id']))
    for vid in veh_seq:
        veh_seq[vid].sort()
    t_empty = 0
    for vid, seq in veh_seq.items():
        if vinit[vid] != seq[0][2]:
            t_empty += empty_leg_duration(instance, vinit[vid], seq[0][2])
        for (_, pue, _, pdst, _), (_, _, org, _, _) in zip(seq, seq[1:]):
            if pdst != org:
                t_empty += empty_leg_duration(instance, pdst, org)
    t_loaded = 0
    for t in sol['trips']:
        key = (t['origin'], t['dest'])
        if key in rk:
            t_loaded += routes[rk[key]]['duration']
        else:
            t_loaded += route_duration(instance, t['origin'], t['dest'])
    layers = {}
    wtr_total = wdk_total = bm_total = gate_total = base_total = buf_total = 0
    wait_total = 0
    for jid, rec in sol['jobs'].items():
        tr = trips[rec['trip']]
        buffered = rec.get('buf') and rec.get('premove') is not None
        fl = trips[rec['premove']] if buffered else tr
        rele = rel[data[jid]['order']]
        t0 = max(rele, rec['processing'][1] if rec['new'] else rele)
        wait_total += tr['unload_end'] - t0
        legs = [rec['trip']] + ([rec['premove']] if buffered else [])
        base = 0
        for li in legs:
            key = (trips[li]['origin'], trips[li]['dest'])
            dur = routes[rk[key]]['duration'] if key in rk \
                else route_duration(instance, key[0], key[1])
            base += 2 + dur
        wtr = sum(max(0, trips[li]['depart'] - trips[li]['load'] - 1) for li in legs)
        gate = max(0, fl['load'] - t0)
        buf = (tr['load'] - trips[rec['premove']]['unload_end']) if buffered else 0
        oh = max(0, fl['load'] - rec['processing'][1]) if rec['new'] else 0
        iw = max(0, rec['packaging'][0] - tr['unload_end'])
        wdk = oh + iw
        bm = max(0, rec['processing'][1] - rec['processing'][0]
                 - data[jid]['processing_by_machine'][rec['proc_machine']]) if rec['new'] else 0
        layers[jid] = {'wtr': wtr, 'wdk': wdk, 'wm': t0 - rele,
                       'wv': max(0, (fl['load'] - t0) - oh)}
        wtr_total += wtr
        wdk_total += wdk
        bm_total += bm
        gate_total += gate
        base_total += base
        buf_total += buf
    total = (t_empty + t_loaded) + wtr_total + wdk_total + bm_total
    return {'T_move': t_empty + t_loaded, 'W_machine': sum(l['wm'] for l in layers.values()),
            'W_vehicle': sum(l['wv'] for l in layers.values()),
            'W_traffic': wtr_total, 'W_dock': wdk_total, 'B_machine': bm_total,
            'total': total, 'clamped_total': min(total, instance['H']),
            'layers': layers,
            '_identity': {'base': base_total, 'gate': gate_total, 'buf': buf_total,
                          'elapsed': wait_total}}


def route_duration(instance, src, dst):
    """节点 src->dst 的行驶时长。

    装载腿语义（replay 的 rk 恒等式）：routes 里的 G/B/GB 模板用其声明时长。
    空车腿语义（replay 的 B3/C8）：一律用 motion.route_template2 的 hub 模板
    （时长 3），与 routes 中的专用模板无关。
    """
    from ..geometry.motion import route_template2
    for r in instance['routes'].values():
        if r['source'] == src and r['destination'] == dst:
            return r['duration']
    if src == dst:
        return 0
    return route_template2(src, dst)['duration']


def empty_leg_duration(instance, src, dst):
    """空车腿时长：与 replay 的 route_template2 完全同口径（3 tick）。"""
    if src == dst:
        return 0
    from ..geometry.motion import route_template2
    return route_template2(src, dst)['duration']


def finalize_sol(instance, sim_state):
    """把 sim 的决策记录组装成完整 sol dict（schema 与 FullModel.extract 一致）。"""
    data = {j['id']: j for j in instance['jobs']}
    rel = {o['id']: o['release'] for o in instance['orders']}
    jobs, trips = {}, []
    rec_trips = {}
    for t in sim_state['trips']:
        rec_trips[t['id']] = {'origin': t['origin'], 'dest': t['dest'],
                              'coils': list(t['coils']), 'vehicle': t['vehicle'],
                              'load': t['load'], 'depart': t['depart'],
                              'arrive': t['arrive'], 'unload_end': t['unload_end']}
    new_id = {}
    for ti, (old_id, t) in enumerate(sorted(rec_trips.items(),
                                            key=lambda kv: (kv[1]['load'], kv[0]))):
        new_id[old_id] = ti
        rec = dict(t)
        rec['id'] = ti
        veh = next(v for v in instance['vehicles'] if v['id'] == t['vehicle'])
        placed = place_coils(instance, t['coils'], veh)
        if placed is None:
            raise ValueError(f'trip {old_id}: no certificate-valid layout for '
                             f'{len(t["coils"])} coils on {t["vehicle"]}')
        pls, ors = placed
        items = [{'mass': data[c]['mass'], 'width': data[c]['width'],
                  'length': data[c]['length'], 'mixing_class': data[c]['mixing_class']}
                 for c in t['coils']]
        c = cert.layout_certificate(items, veh, pls, orientations=ors)
        if c['status'] != cert.VALID:
            raise ValueError(f'trip {old_id}: layout certificate {c["status"]} '
                             f'{c.get("violations", c.get("reason"))}')
        rec['layout'] = {'items': items, 'placements': pls, 'orientations': ors}
        trips.append(rec)
    for jid, rec in sim_state['jobs'].items():
        j = data[jid]
        if rec['trip'] is None:
            raise ValueError(f'{jid}: no delivery trip assigned (state '
                             f'{rec.get("state")})')
        if rec['trip'] not in new_id:
            raise ValueError(f'{jid}: trip id {rec["trip"]!r} not in emitted trip '
                             f'ids {sorted(t["id"] for t in sim_state["trips"])}')
        jobs[jid] = {'new': rec['new'], 'buf': rec['buf'], 'product': j['product'],
                     'delta': rec['delta'],
                     'stock': rec['stock'],
                     'proc_machine': rec['proc_machine'],
                     'processing': rec['processing'],
                     'pack_machine': rec['pack_machine'],
                     'packaging': rec['packaging'],
                     'trip': new_id[rec['trip']],
                     'premove': new_id[rec['premove']] if rec['premove'] is not None else None,
                     't0': max(rel[j['order']],
                               rec['processing'][1] if rec['new'] else rel[j['order']])}
    sol = {'jobs': jobs, 'trips': trips,
           'completed': sum(1 for o in instance['orders']
                            if all(jobs[j]['packaging'][1] <= instance['H'] for j in o['jobs']))}
    sol['u3'] = build_u3(instance, sol)
    ends = [r['packaging'][1] for r in jobs.values()] + [t['unload_end'] for t in trips]
    sol['makespan'] = max(ends) if ends else 0
    # 车辆最终停放节点（收尾转场用空驶腿表达时写入）。replay 的终端停车优先据
    # 此定位；缺省时仍取该车最后一腿的 dest。
    if sim_state.get('terminal_node'):
        sol['terminal_node'] = dict(sim_state['terminal_node'])
    return sol
