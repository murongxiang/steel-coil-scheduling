"""源匹配模型（增量 2.2）：C1 源 / 库存匹配 + 机器阶段。

每个需求槽位由「新生产」或「共享库存池中任一产品兼容库存」满足；每个库存项最多
用一次。新槽位在选定可选机器上加工；库存槽位跳过加工。
"""
from collections import defaultdict

from ortools.sat.python import cp_model

from .common import solve
from .machine import sequence_machine


class SourceMatchingModel:
    def __init__(self, instance):
        self.instance = instance
        self.cp_model = cp_model.CpModel()
        self.U = instance['U']
        self.release = {o['id']: o['release'] for o in instance['orders']}
        self.new, self.proc_end, self.pack_end = {}, {}, {}
        self.use = defaultdict(dict)
        self.assign, self.pack_assign, self.lookup = defaultdict(dict), defaultdict(dict), {}
        self.build()

    def compatible(self, job, stock):
        return job['product'] == stock['product']

    def build(self):
        m = self.cp_model
        proc_items, pack_items, stock_users = defaultdict(list), defaultdict(list), defaultdict(list)
        for j in self.instance['jobs']:
            rel = self.release[j['order']]
            n = m.NewBoolVar(j['id'] + ':new')
            self.new[j['id']] = n
            us = []
            for s in self.instance.get('inventory_pool', []):
                if self.compatible(j, s):
                    u = m.NewBoolVar(f"{j['id']}:use:{s['id']}")
                    self.use[j['id']][s['id']] = u
                    us.append(u)
                    stock_users[s['id']].append(u)
            m.Add(n + sum(us) == 1)
            proc_end = m.NewIntVar(0, self.U, j['id'] + ':procend')
            xs = []
            for g in j.get('eligible_machines', []):
                dur = j['processing_by_machine'][g]
                pres = m.NewBoolVar(f"{j['id']}:proc:{g}")
                s_ = m.NewIntVar(0, self.U, f"{j['id']}:gs:{g}")
                e_ = m.NewIntVar(0, self.U, f"{j['id']}:ge:{g}")
                iv = m.NewOptionalIntervalVar(s_, dur, e_, pres, f"{j['id']}:pi:{g}")
                m.Add(s_ >= rel).OnlyEnforceIf(pres)
                m.Add(proc_end == e_).OnlyEnforceIf(pres)
                it = {'job': j['id'], 'machine': g, 'start': s_, 'end': e_,
                      'pres': pres, 'iv': iv, 'prod': j['product'], 'dur': dur}
                self.lookup[(j['id'], 'proc', g)] = it
                self.assign[j['id']][g] = pres
                proc_items[g].append(it)
                xs.append(pres)
            m.Add(sum(xs) == n)
            m.Add(proc_end == 0).OnlyEnforceIf(n.Not())
            self.proc_end[j['id']] = proc_end
            pres_list, choices = [], []
            for p in j['eligible_packagers']:
                dur = j['packaging_by_packager'][p]
                pres = m.NewBoolVar(f"{j['id']}:pack:{p}")
                s_ = m.NewIntVar(0, self.U, f"{j['id']}:ps:{p}")
                e_ = m.NewIntVar(0, self.U, f"{j['id']}:pe:{p}")
                iv = m.NewOptionalIntervalVar(s_, dur, e_, pres, f"{j['id']}:ki:{p}")
                m.Add(s_ >= rel).OnlyEnforceIf(pres)
                m.Add(s_ >= proc_end).OnlyEnforceIf([pres, n])
                it = {'job': j['id'], 'machine': p, 'start': s_, 'end': e_,
                      'pres': pres, 'iv': iv, 'prod': j['product'], 'dur': dur}
                self.lookup[(j['id'], 'pack', p)] = it
                self.pack_assign[j['id']][p] = pres
                pack_items[p].append(it)
                pres_list.append(pres)
                choices.append((pres, e_))
            m.AddExactlyOne(pres_list)
            pe = m.NewIntVar(0, self.U, j['id'] + ':packend')
            for pres, e_ in choices:
                m.Add(pe == e_).OnlyEnforceIf(pres)
            self.pack_end[j['id']] = pe
        for machine, items in proc_items.items():
            sequence_machine(m, self.instance, machine, items, 'G')
        for machine, items in pack_items.items():
            sequence_machine(m, self.instance, machine, items, 'P')
        for sid, users in stock_users.items():
            m.Add(sum(users) <= 1)
        m.Minimize(sum(self.pack_end.values()))


def solve_source(model, limit=5.0):
    status, solver = solve(model.cp_model, limit)
    name = solver.StatusName(status)
    sol = extract_source(model, solver) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    return name, sol, solver


def extract_source(model, solver):
    val = solver.Value
    jobs = {}
    for j in model.instance['jobs']:
        n = bool(val(model.new[j['id']]))
        rec = {'product': j['product'], 'new': n, 'stock': None,
               'processing': None, 'proc_machine': None}
        if n:
            mc = next(g for g, p in model.assign[j['id']].items() if val(p))
            it = model.lookup[(j['id'], 'proc', mc)]
            rec['proc_machine'] = mc
            rec['processing'] = [val(it['start']), val(it['end'])]
        else:
            rec['stock'] = next(sid for sid, u in model.use[j['id']].items() if val(u))
        pmc = next(p for p, pr in model.pack_assign[j['id']].items() if val(pr))
        pit = model.lookup[(j['id'], 'pack', pmc)]
        rec['pack_machine'] = pmc
        rec['packaging'] = [val(pit['start']), val(pit['end'])]
        jobs[j['id']] = rec
    return {'jobs': jobs, 'objective': sum(v['packaging'][1] for v in jobs.values())}
