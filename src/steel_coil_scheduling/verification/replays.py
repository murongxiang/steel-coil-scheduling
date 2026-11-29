"""Independent replay: solution checkers for the machine stage, source
matching, and the fully coupled model.

None of the three replay functions **reuses any CP constraint**: everything is
recomputed from primitives (fields, geometric certificates, changeover costs,
repositioning and empty-leg costs), which keeps the solver output and the
verification verdict independent of each other. They depend on the data and
geometry layers only and never import the model layer.

Runtime error strings stay in English - they are ledger-grep tokens and part of
the verification contract.
"""
from collections import defaultdict

from ..data.contract import changeover_cost
from ..geometry import certificates as cert
from ..geometry.loading import has_feasible_layout, loading_catalog
from ..geometry.motion import reposition_cost, route_template2


def replay_machines(instance, sol):
    """Independent replay of a machine-stage solution; reuses no CP constraint."""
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
    """Independent replay of a source-matching solution; reuses no CP constraint."""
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
    """Independent replay of a fully coupled schedule; reuses no CP constraint.

    Everything is recomputed item by item from primitives: coil-to-trip
    membership, unique stock use, 2D layout / mass / mixing certificates,
    turning capability, machine NoOverlap with changeovers and maintenance,
    road exclusivity (including empty legs), the following lower bound,
    berth / parking / reception capacities, and the causal U3 tier identity.
    Any failure yields an English error string (a ledger token).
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
        # An empty trip is physically meaningless: it would occupy road
        # resources, a parking slot, and vehicle time while carrying nothing.
        # The CP side enforces used <= sum(members); replay must reject it too,
        # or the two engines would disagree on the same solution (the heuristic
        # once produced a coils=[] G->B trip at 12x4/seed1).
        if not t['coils']:
            errors.append(f't{t["id"]}: empty trip (no coils loaded)')
        if sum(it['mass'] for it in items) > veh['max_load']:
            errors.append(f't{t["id"]}: overweight')
        if 'layout' in t:   # Step 2: exact 2D certificate over the witnessed placements/orientations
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
        # Step 4: the assigned vehicle's turning capability must admit the load envelope.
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
    # B3: empty repositioning legs between consecutive trips also occupy road resources.
    for vid, legs in veh.items():
        seq = sorted(legs)
        for (pls, pue, pt, porg, pdst), (ls, ue, tid, org, dst) in zip(seq, seq[1:]):
            if pdst != org:
                for seg in route_template2(pdst, org)['path']:
                    road[seg['resource']].append((pue + seg['offset'],
                                                  pue + seg['offset'] + seg['duration'], f'empty{pt}>{tid}'))
    for res, iv in road.items():
        # Road-occupancy labels come in two kinds: int (loaded trip id) and
        # str (empty leg 'empty...'); sorting by (start, end) time only avoids
        # comparing labels of mixed types.
        o = sorted(iv, key=lambda r: (r[0], r[1]))
        for (s, e, x), (s2, e2, x2) in zip(o, o[1:]):
            if s2 < e:
                errors.append(f'{res}: exclusivity conflict {x}/{x2}')
    for vid, iv in veh.items():
        o = sorted(iv)
        # C12: vehicle maintenance windows must not overlap any trip (load..unload_end).
        for a, b in instance.get('vehicle_maintenance', {}).get(vid, []):
            for (ls, ue, tid, org, dst) in o:
                if ls < b and a < ue:
                    errors.append(f'{tid}@{vid}: in vehicle maintenance [{a},{b})')
        for pos, (ls, ue, tid, org, dst) in enumerate(o):
            if pos == 0:
                if ls < reposition_cost(vinit[vid], org):
                    errors.append(f'{vid}: first trip before reposition')
                # Step 3 (C8): the depot-to-first-trip empty leg also occupies road resources.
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
    # A1: every coil of every order must appear; order completion = max over its coil completion times.
    for o in instance['orders']:
        if any(jid not in sol['jobs'] for jid in o['jobs']):
            errors.append(f"{o['id']}: missing coil in solution")

    # A4: per-node outlet and inlet capacities; direct loading (delta) consumes no outlet slot.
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
        if buffered:                                   # buffered coils wait at B
            buf_iv.append((trips[rec['premove']]['unload_end'], tr['load']))
        elif not rec['new']:                           # stock coils occupy B from their load time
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
    # B1: finite loading/unloading berths. Loading berth [load, load+1) at the origin; unloading berth [arrive, unload_end) at the destination.
    if 'dock_capacity' in instance:
        dock = defaultdict(list)
        for t in sol['trips']:
            dock[t['origin']].append((t['load'], t['load'] + 1))
            dock[t['dest']].append((t['arrive'], t['unload_end']))
        for node, iv in dock.items():
            capd = instance['dock_capacity'].get(node, len(iv))
            if _peak(iv) > capd:
                errors.append(f'dock {node}: peak {_peak(iv)} over {capd}')
    # B2: node parking capacity, including terminal parking [last UE, U) at each vehicle's final node.
    park_iv = defaultdict(list)
    for t in sol['trips']:
        park_iv[t['origin']].append((t['load'], t['depart']))
        park_iv[t['dest']].append((t['arrive'], t['unload_end']))
    Uterm = instance['U']
    for vid, legs in veh.items():
        _, ue, _, _, dst = max(legs, key=lambda x: x[1])
        # A closing repositioning may leave the vehicle at a node different from its last leg (expressed as an empty leg).
        if sol.get('terminal_node', {}).get(vid) is not None:
            dst = sol['terminal_node'][vid]
        park_iv[dst].append((ue, Uterm))
        # G1-5: idle parking at the origin: [0, first LS) at the vehicle's initial node.
        first_ls = min(l[0] for l in legs)
        init_node = vinit[vid]
        park_iv[init_node].append((0, max(0, first_ls - reposition_cost(init_node, legs[0][3]))))
    for node, iv in park_iv.items():
        capp = instance.get('parking_capacity', {}).get(node, len(iv))
        if _peak(iv) > capp:
            errors.append(f'parking {node}: peak {_peak(iv)} over {capp}')
    # Step 3: reception queue. Each unload holds a reception slot for
    # reception_time after UE; capacities are checked per node. A missing
    # field yields NOT_ASSESSED.
    if 'reception_capacity' in instance:
        rtime = instance.get('reception_time', 1)
        recept = [(t['unload_end'], t['unload_end'] + rtime) for t in sol['trips']]
        capr = instance['reception_capacity']
        if _peak(recept) > capr:
            errors.append(f'reception P: peak {_peak(recept)} over {capr}')
    # D (Step 1): the causal tier U3, recomputed independently (acyclic).
    # empty_move and the elapsed time (UE-t0) are rebuilt from primitives:
    # empty legs from the vehicle sequences, t0 from the machine replay
    # (release + verified processing end). The road/berth/vehicle attribution
    # is verified separately in causal_u3.py.
    if 'u3' in sol:
        relmap = {o['id']: o['release'] for o in instance['orders']}
        t_empty = 0
        for vid, legs in veh.items():
            seq = sorted(legs)
            first = seq[0]
            if vinit[vid] != first[3]:
                t_empty += route_template2(vinit[vid], first[3])['duration']   # depot -> first leg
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
            if ue - t0 < base + w_vehicle:            # the physical floor must hold
                errors.append(f'{jid}: U3 elapsed {ue - t0} below floor {base + w_vehicle}')
        # G1-1: the causal tier identity (replay side). Each coil's elapsed
        # time decomposes as
        #   UEc - t0 == base(2+dur per leg) + gate(load - t0) + wtr(departure dwell per leg)
        #             + buf_wait(delivery LSc - pre-move gbUE, buffered coils only),
        # and the model pins gate == wv + wdk (vehicle coupling + berth layer,
        # no free residual: a free residual would let the solver escape the
        # causal split and be caught in the scale replay).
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
            # departure dwell over all of the coil's legs (pre-move legs
            # occupy road time too)
            wtr_total += sum(max(0, trips[li]['depart'] - trips[li]['load'] - 1) for li in legs)
            if rec.get('premove') is not None:
                buf_total += tr_d['load'] - trips[rec['premove']]['unload_end']
            # Recompute the two objective components not captured by the
        # elapsed-time identity: the berth layer and B_machine = F-E.
            if rec['new']:
                gs, ge = rec['processing']
                p = data[jid]['processing_by_machine'][rec['proc_machine']]
                bm_total += max(0, ge - gs - p)
            oh_r = max(0, fl['load'] - rec['processing'][1]) if rec['new'] else 0
            iw_r = max(0, rec['packaging'][0] - tr_d['unload_end'])
            wdk_r = oh_r + iw_r
            wdk_total += wdk_r
        elapsed_total = wait_replay
        # Identity: the elapsed time UE - t0 must equal the sum of the
        #   base(2+dur per leg) + gate(first load - t0) + wtr(departure dwell per leg)
        #   + buf(buffer dwell: delivery load - pre-move unload).
        # Inlet waiting pack - UE belongs to the berth layer W_dock (checked
        # in wdk_total below); it happens after UE, falls outside the elapsed
        # time UE - t0, and takes no part in this identity.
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
        # G1-2 tail clearance (per-segment true semantics, as in the model):
        # the vehicle body occupies [D+off-body, D+off+dur+body) on segment k.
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
        # F2: causal tier attribution (replay side). Each coil's W_traffic
        # (departure dwell beyond readiness) and W_dock (outlet dwell + inlet
        # wait) are recomputed from primitives and compared with the
        # model-pinned layer variables.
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
            # Berth layer: inlet wait max(0, pack - UE); outlet dwell is part
            # of the gate slot. The model pins wdk = oh + iw with
            # oh = gload - proc_end (new coils) and iw = max(0, pack-UE).
            # Replay must match the model: oh = max(0, gload - proc_end),
            # iw = max(0, pack-UE).
            oh_r = max(0, gload - mc) if rec['new'] else 0
            iw_r = max(0, rec['packaging'][0] - tr['unload_end'])
            wdk_r = oh_r + iw_r
            # Vehicle-layer wait: gload - t0 minus the outlet dwell (the
            # berth layer's share inside the gate). The departure dwell wtr
            # and the inlet wait iw both happen after the first loading and
            # are not part of the gate.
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
    # G1-2 (tail clearance, true semantics): per-segment body intervals for
    # every leg. The body occupies [D + off_k - body_x_k, A + 1) on segment k;
    # at unloading the tail clears the last segment at UE. Replay checks each
    # shifted interval against road maintenance.
    if instance.get('road_maintenance'):
        body = instance.get('body_length', 0)
        for t in sol['trips']:
            route = routes[rk[(t['origin'], t['dest'])]]
            segs = route['path']
            for k, seg in enumerate(segs):
                # The head enters the segment at D+off; the body enters
                # body-length units earlier (floored at 0) and the tail
                # clears it at head_enter + seg_dur + body
                seg_start = max(0, t['depart'] + seg['offset'] - body)
                seg_tail = t['depart'] + seg['offset'] + seg['duration'] + body
                for a, b in instance['road_maintenance'].get('all', []):
                    if seg_start < b and a < seg_tail:
                        errors.append(f't{t["id"]}: body tail in road maintenance '
                                      f"seg {seg['resource']} [{a},{b})")
    # Step 2 (second half): longitudinal following + turning sweep on the
    # realized vehicle sequences. Every consecutive pair of legs of the same
    # vehicle on the shared headway trajectory (empty legs included) must
    # satisfy gap >= body_length + safe_gap at the breakpoint, and every used
    # trip must pass the turning-sweep check against the corridor width.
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
                # Model floor: consecutive legs of the same vehicle keep
                # body_length+safe_gap; a non-trivial empty leg additionally
                # clears its own travel time.
                floor = pue + (route_template2(pdst, org)['duration'] if pdst != org else 0) \
                    + instance.get('body_length', 0) + instance.get('safe_gap', 0)
                if ls < floor:
                    errors.append(f'{vid}: follow floor {pt}->{tid}: {ls} < {floor}')
    return {'valid': not errors, 'errors': errors}
