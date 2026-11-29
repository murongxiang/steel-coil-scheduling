#!/usr/bin/env python3
"""E2 decoupled baseline: independent stage proposals -> assemble -> certify.

Three proposers each see only their own resources:

  production : machines + releases + maintenance + changeovers (stage G)
  logistics  : vehicles + routes + geometry/loading + road exclusivity
  packaging  : packagers + durations + maintenance + changeovers (stage P)

No proposer sees the shared spatial capacities (buffer B, outlet, inlet,
dock, parking, reception) or the other stages' timing — that is the
coordination gap the certification layer must catch.

The assembled schedule is submitted to replay_full; violations are counted
by constraint family.  A delay-only repair then simulates manual
reconciliation: insert the minimal forward shift at each violated
predicate, re-replay, and report residual violations plus total inserted
ticks.

Usage:
    python scripts/eval_decoupled.py --cases 6x2,12x4,16x4 \
        --seeds 0,1,2,3,4,5,6,7,8,9,20 --out artifacts/runs/decoupled_e2.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401

from steel_coil_scheduling.data.contract import changeover_cost
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.geometry.motion import reposition_cost, route_template2
from steel_coil_scheduling.heuristic.emit import finalize_sol, place_coils, build_u3
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.heuristic import sim as _sim
from steel_coil_scheduling.model.unified import scalar_objective
from steel_coil_scheduling.verification.replays import replay_full

ROUTE_KEY = {('G', 'P'): 'G', ('B', 'P'): 'B', ('G', 'B'): 'GB'}


# ---------------------------------------------------------------- proposers
def production_proposal(inst):
    """List-schedule new coils on machines. Sees machines/releases/maintenance/
    changeovers only. Priority = (release, due) — its local objective."""
    rel = {o['id']: o['release'] for o in inst['orders']}
    due = {o['id']: o['due'] for o in inst['orders']}
    new_jobs = [j for j in inst['jobs'] if j.get('initial_stock_id') is None]
    order = sorted(new_jobs, key=lambda j: (rel[j['order']], due[j['order']], j['id']))
    machs = sorted({m for j in new_jobs for m in j['eligible_machines']})
    init_prod = inst.get('machine_initial_product', {})
    busy = {m: [] for m in machs}          # committed (s, e, product)
    proc = {}
    for j in order:
        r = rel[j['order']]
        best = None
        for m in (j['eligible_machines'] or list(j['processing_by_machine'])):
            dur = j['processing_by_machine'][m]
            windows = inst['maintenance'].get(f'machine:{m}', [])
            s = r
            for _ in range(200):
                moved = False
                for a, b in windows:
                    if s < b and a < s + dur:
                        s = b; moved = True
                for a, b, _p in busy[m]:
                    if s < b and a < s + dur:
                        s = b; moved = True
                prev = [iv for iv in busy[m] if iv[1] <= s]
                prev = max(prev, key=lambda x: x[1], default=None)
                pp = prev[2] if prev else init_prod.get(m)
                if pp is not None and pp != j['product']:
                    co = changeover_cost(inst, 'G', pp, j['product'])
                    lo = (prev[1] if prev else 0) + co
                    if s < lo:
                        s = lo; moved = True
                # changeover owed to the NEXT committed job on this machine
                nxt = [iv for iv in busy[m] if iv[0] >= s + dur]
                nxt = min(nxt, key=lambda x: x[0], default=None)
                if nxt is not None and nxt[2] != j['product']:
                    co2 = changeover_cost(inst, 'G', j['product'], nxt[2])
                    if nxt[0] - (s + dur) < co2:
                        s = nxt[1] + changeover_cost(inst, 'G', nxt[2], j['product'])
                        moved = True
                if not moved:
                    break
            e = s + dur
            if best is None or e < best[2]:
                best = (m, s, e)
        m, s, e = best
        proc[j['id']] = (m, s, e)
        busy[m].append((s, e, j['product']))
        busy[m].sort()
    return proc


def logistics_proposal(inst, proc):
    """Pack coils into trips and assign vehicles honoring ready times, vehicle
    continuity, reposition, empty-leg road use, road exclusivity, loading
    geometry, mass, mixing and turn capability.  Does NOT see shared node
    capacities.  Returns (trips, job_assign)."""
    jobs = {j['id']: j for j in inst['jobs']}
    rel = {o['id']: o['release'] for o in inst['orders']}
    vmap = {v['id']: v for v in inst['vehicles']}
    vinit = {v['id']: v['initial'] for v in inst['vehicles']}
    vmnt = inst.get('vehicle_maintenance', {})
    routes = inst['routes']
    ready = {jid: (proc[jid][2] if jid in proc else rel[jobs[jid]['order']])
             for jid in jobs}
    # --- pack coils into trips: same mixing class + same origin, layout ok
    order = sorted(jobs, key=lambda j: (ready[j], j))
    used, groups = set(), []
    for jid in order:
        if jid in used:
            continue
        j = jobs[jid]
        coils = [jid]; used.add(jid)
        is_new = j.get('initial_stock_id') is None
        for jid2 in order:
            if jid2 in used or jid2 == jid:
                continue
            j2 = jobs[jid2]
            if (j2.get('initial_stock_id') is None) != is_new:
                continue
            if j2['mixing_class'] != j['mixing_class']:
                continue
            cand = coils + [jid2]
            mass_ok = all(sum(jobs[c]['mass'] for c in cand) <= v['max_load']
                          for v in inst['vehicles'])
            # analytic single-column feasibility (the case place_coils always
            # solves); avoid the 2-D catalog inside the packing loop entirely
            geom_ok = all(all(jobs[c]['width'] <= v['deck_width'] for c in cand)
                          and sum(jobs[c]['length'] for c in cand) <= v['deck_length']
                          for v in inst['vehicles'])
            if mass_ok and geom_ok:
                coils.append(jid2); used.add(jid2)
        groups.append((is_new, coils))
    # --- assign trips to vehicles honoring continuity + road exclusivity
    road = defaultdict(list)               # resource -> [(s,e)]
    body = inst.get('body_length', 2)
    gap = inst.get('safe_gap', 1)
    veh_state = {v['id']: [0, vinit[v['id']], False] for v in inst['vehicles']}
    trips, assign = [], {}
    pending = sorted(range(len(groups)),
                     key=lambda i: max(ready[c] for c in groups[i][1]))
    for gi in pending:
        is_new, coils = groups[gi]
        org = 'G' if is_new else 'B'
        rk = ROUTE_KEY[(org, 'P')]
        dur = routes[rk]['duration']
        segs = routes[rk]['path']
        earliest = max(ready[c] for c in coils)
        best = None
        for v in inst['vehicles']:
            vid = v['id']
            avail, node, ran = veh_state[vid]
            # reposition legs run immediately after the previous unload_end
            # (depot legs at t=0) and occupy road resources there.  If those
            # segments clash with committed occupancy this vehicle cannot
            # serve the trip without violating road exclusivity — skip it.
            if node != org:
                empty_segs = route_template2(node, org)['path']
                base = avail if ran else 0
                conflict = False
                for seg in empty_segs:
                    a = base + seg['offset']; b = a + seg['duration']
                    if any(a < e and s < b for s, e in road[seg['resource']]):
                        conflict = True
                if conflict:
                    continue
            if ran:
                empty = route_template2(node, org)['duration'] if node != org else 0
                lo = avail + empty + body + gap
            else:
                lo = reposition_cost(node, org)
            load = max(earliest, lo)
            for _ in range(300):
                moved = False
                for a, b in vmnt.get(vid, []):
                    if load < b and a < load + 1 + dur + 1:
                        load = b; moved = True
                depart = load + 1
                clash = 0
                for seg in segs:
                    s0 = depart + seg['offset']; e0 = s0 + seg['duration']
                    for a, b in road[seg['resource']]:
                        if s0 < b and a < e0:
                            clash = max(clash, b)
                if clash:
                    load += clash - depart; moved = True
                if not moved:
                    break
            ue = load + 1 + dur + 1
            if best is None or ue < best[3]:
                best = (vid, load, load + 1, ue)
        if best is None:
            # no vehicle can serve this trip under road exclusivity —
            # a genuine decoupled failure: leave coils unassigned
            for c in coils:
                assign[c] = {'trip': None, 'is_new': is_new}
            continue
        vid, load, depart, ue = best
        # commit empty-leg road occupancy (same model replay uses)
        avail, node, ran = veh_state[vid]
        if node != org:
            for seg in route_template2(node, org)['path']:
                a = avail + seg['offset']
                road[seg['resource']].append((a, a + seg['duration']))
        for seg in segs:
            a = depart + seg['offset']
            road[seg['resource']].append((a, a + seg['duration']))
        veh_state[vid] = [ue, 'P', True]
        tid = len(trips)
        trips.append({'id': tid, 'origin': org, 'dest': 'P', 'coils': list(coils),
                      'vehicle': vid, 'load': load, 'depart': depart,
                      'arrive': depart + dur, 'unload_end': ue})
        for c in coils:
            assign[c] = {'trip': tid, 'is_new': is_new}
    return trips, assign


def packaging_proposal(inst, trips, assign):
    """First-fit each job onto packagers. Sees packager durations, own
    no-overlap/changeover/maintenance only."""
    ue = {}
    for t in trips:
        for c in t['coils']:
            if assign[c]['trip'] is not None:
                ue[c] = t['unload_end']
    packers = sorted({p for j in inst['jobs'] for p in j['packaging_by_packager']})
    init_prod = inst.get('machine_initial_product', {})
    busy = {p: [] for p in packers}
    pack = {}
    jobs = {j['id']: j for j in inst['jobs']}
    for jid in sorted((j for j in jobs if j in ue), key=lambda j: (ue[j], j)):
        j = jobs[jid]
        best = None
        for p in (j['eligible_packagers'] or list(j['packaging_by_packager'])):
            dur = j['packaging_by_packager'][p]
            windows = inst['maintenance'].get(f'machine:{p}', [])
            s = ue[jid]
            for _ in range(200):
                moved = False
                for a, b in windows:
                    if s < b and a < s + dur:
                        s = b; moved = True
                for a, b, _p in busy[p]:
                    if s < b and a < s + dur:
                        s = b; moved = True
                prev = [iv for iv in busy[p] if iv[1] <= s]
                prev = max(prev, key=lambda x: x[1], default=None)
                pp = prev[2] if prev else init_prod.get(p)
                if pp is not None and pp != j['product']:
                    co = changeover_cost(inst, 'P', pp, j['product'])
                    lo = (prev[1] if prev else 0) + co
                    if s < lo:
                        s = lo; moved = True
                nxt = [iv for iv in busy[p] if iv[0] >= s + dur]
                nxt = min(nxt, key=lambda x: x[0], default=None)
                if nxt is not None and nxt[2] != j['product']:
                    co2 = changeover_cost(inst, 'P', j['product'], nxt[2])
                    if nxt[0] - (s + dur) < co2:
                        s = nxt[1] + changeover_cost(inst, 'P', nxt[2], j['product'])
                        moved = True
                if not moved:
                    break
            e = s + dur
            if best is None or e < best[2]:
                best = (p, s, e)
        p, s, e = best
        pack[jid] = (p, s, e)
        busy[p].append((s, e, j['product']))
        busy[p].sort()
    return pack


# ---------------------------------------------------------------- assemble
def assemble(inst, proc, trips, assign, pack):
    jobs = {j['id']: j for j in inst['jobs']}
    rel = {o['id']: o['release'] for o in inst['orders']}
    jrec = {}
    for jid, j in jobs.items():
        a = assign[jid]
        if a['trip'] is None:
            continue                    # undelivered coil -> 'missing coil'
        new = j.get('initial_stock_id') is None
        pm, ps, pe = pack[jid]
        if new:
            m, gs, ge = proc[jid]
            tr = trips[a['trip']]
            jrec[jid] = {'new': True, 'buf': False, 'delta': tr['load'] == ge,
                         'stock': None, 'proc_machine': m, 'processing': [gs, ge],
                         'pack_machine': pm, 'packaging': [ps, pe],
                         'trip': a['trip'], 'premove': None}
        else:
            jrec[jid] = {'new': False, 'buf': False, 'delta': False,
                         'stock': j['initial_stock_id'], 'proc_machine': None,
                         'processing': None, 'pack_machine': pm,
                         'packaging': [ps, pe], 'trip': a['trip'],
                         'premove': None}
    return finalize_sol(inst, {'jobs': jrec, 'trips': trips})


def family_of(err):
    """Map a replay error string to a constraint-family label."""
    if err.startswith(('outlet', 'inlet', 'buffer', 'dock', 'parking', 'reception')):
        return 'shared_capacity'
    if err.startswith(('edge:', 'hub:')) or 'exclusivity' in err:
        return 'road'
    low = err.lower()
    if any(k in low for k in ('processing duration', 'processing before release',
                              'load before processing', 'packaging before unload',
                              'delta direct-load', 'premove', 'buffered second leg')):
        return 'stage_interface'
    if 'in maintenance' in low and '@' in err:
        return 'maintenance'
    if 'overlap' in low or 'teleport' in low or 'reposition' in low:
        return 'sequencing'
    if 'changeover' in low:
        return 'changeover'
    if any(k in low for k in ('overweight', 'certificate', 'placement', 'mix',
                              'turn capability', 'travel duration', 'trip membership',
                              'delivery trip', 'direct new', 'stock', 'used')):
        return 'loading_source'
    if 'missing coil' in low:
        return 'completeness'
    return 'other'


def repair(inst, sol, max_iters=120):
    """Delay-only manual reconciliation: insert minimal forward shifts at
    violated predicates; cascades counted as residual.  Returns
    (repaired_sol, inserted_ticks, residual_errors)."""
    sol = json.loads(json.dumps(sol))
    trips = {t['id']: t for t in sol['trips']}
    inserted = 0
    shift_budget = defaultdict(int)        # per-trip shift cap to break cycles
    for _ in range(max_iters):
        sol['u3'] = build_u3(inst, sol)   # U3 identities must be recomputed
        rep = replay_full(inst, sol)
        if rep['valid']:
            _refresh(sol)
            return sol, inserted, []
        moved = False
        for err in rep['errors']:
            if 'load before processing end' in err:
                jid = err.split(':')[0]
                rec = sol['jobs'][jid]
                t = trips[rec['trip']]
                d = rec['processing'][1] - t['load']
                shift_trip(sol, t, d); shift_budget[t['id']] += 1
                inserted += d; moved = True
            elif 'packaging before unload' in err:
                jid = err.split(':')[0]
                rec = sol['jobs'][jid]
                t = trips[rec['trip']]
                d = t['unload_end'] - rec['packaging'][0]
                rec['packaging'][0] += d; rec['packaging'][1] += d
                inserted += d; moved = True
            elif 'overlap' in err or 'teleport' in err or 'exclusivity' in err:
                # vehicle/road conflict: shift the LATER-named trip by 1 tick
                # (bounded per trip — oscillation means re-coordination is
                # needed, not more delay).
                import re
                nums = [int(g) for m in re.findall(r't(\d+)|>(\d+)', err)
                        for g in m if g]
                nums = [n for n in nums if n in trips
                        and shift_budget[n] < 30]
                if nums:
                    t = trips[max(nums)]
                    shift_trip(sol, t, 1); shift_budget[t['id']] += 1
                    inserted += 1; moved = True
            # 'peak … over …' / 'processing before release' / 'missing coil'
            # are STRUCTURAL — delay cannot reconcile them; left as residual.
        if not moved:
            _refresh(sol)
            return sol, inserted, rep['errors']
    _refresh(sol)
    return sol, inserted, replay_full(inst, sol)['errors']


def _refresh(sol):
    ends = [r['packaging'][1] for r in sol['jobs'].values()]
    ends += [t['unload_end'] for t in sol['trips']]
    sol['makespan'] = max(ends) if ends else 0


def shift_trip(sol, t, d):
    t['load'] += d; t['depart'] += d; t['arrive'] += d; t['unload_end'] += d
    for c in t['coils']:
        rec = sol['jobs'][c]
        rec['packaging'][0] += d; rec['packaging'][1] += d


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cases', default='6x2,12x4,16x4')
    ap.add_argument('--seeds', default='0,1,2,3,4,5,6,7,8,9,20')
    ap.add_argument('--out', default='artifacts/runs/decoupled_e2.json')
    args = ap.parse_args()

    rows = []
    for raw in args.cases.split(','):
        c, v = (int(x) for x in raw.lower().split('x'))
        for seed in [int(x) for x in args.seeds.split(',')]:
            inst = semi_real_instance(seed=seed, n_coils=c, n_vehicles=v)
            active = max_feasible_fleet(inst)
            if len(active) < len(inst['vehicles']):
                inst = with_active_fleet(inst, active)
            # unified comparator: same-instance valid heuristic schedule
            # The baseline and the stage-wise assembly below are separate
            # things: at large scales the baseline simulation can deadlock on
            # terminal parking (a real limitation once placeholder trips are
            # gone). Record it as a missing baseline; do not block this
            # instance's stage-wise result or the batch.
            base_error = None
            try:
                base_sol, _ = _sim.run(inst, machine_rule='alns_priority',
                                       vehicle_rule='alns_priority',
                                       job_priority=None, max_ticks=5000,
                                       stall_limit=50)
            except Exception as ex:
                base_sol = None
                base_error = f'{type(ex).__name__}: {ex}'[:200]
            base_obj = scalar_objective(inst, base_sol) if base_sol is not None else None
            base_valid = (replay_full(inst, base_sol)['valid']
                          if base_sol is not None else False)
            proc = production_proposal(inst)
            trips, assign = logistics_proposal(inst, proc)
            pack = packaging_proposal(inst, trips, assign)
            try:
                sol = assemble(inst, proc, trips, assign, pack)
            except Exception as ex:
                rows.append({'case': raw, 'seed': seed, 'assembled': False,
                             'error': str(ex)})
                print(rows[-1], flush=True)
                continue
            rep = replay_full(inst, sol)
            fams = defaultdict(int)
            for e in rep['errors']:
                fams[family_of(e)] += 1
            sol_r, delay, residual = repair(inst, sol)
            fams_r = defaultdict(int)
            for e in residual:
                fams_r[family_of(e)] += 1
            rep_r = replay_full(inst, sol_r)
            row = {'case': raw, 'seed': seed, 'assembled': True,
                   'valid_as_assembled': rep['valid'],
                   'n_violations': len(rep['errors']),
                   'families': dict(fams),
                   'repair_delay_ticks': delay,
                   'valid_after_delay_repair': rep_r['valid'],
                   'residual_violations': len(residual),
                   'residual_families': dict(fams_r),
                   'base_obj': base_obj, 'base_valid': base_valid,
                   'assembled_makespan': sol['makespan']}
            if base_error:
                row['base_error'] = base_error
            if rep_r['valid']:
                row['repaired_obj'] = scalar_objective(inst, sol_r)
                row['repaired_makespan'] = sol_r['makespan']
                row['obj_gap_vs_base'] = row['repaired_obj'] - base_obj
            rows.append(row)
            print({k: row[k] for k in ('case', 'seed', 'valid_as_assembled',
                                       'n_violations', 'repair_delay_ticks',
                                       'valid_after_delay_repair',
                                       'residual_violations')}, flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {'generated_at': datetime.now().isoformat(timespec='seconds'),
               'rows': rows}
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
    print(f'saved {out}')


if __name__ == '__main__':
    sys.exit(main())
