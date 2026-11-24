"""冲突区模型（增量 2.4）：交叉口冲突区互斥，而非整枢纽锁死。

每个移动在其各冲突区内占用 [dep+in, dep+out)；只有同一冲突区内的占用才互相
排斥，因此穿过不同冲突区的轨迹可并行。这取代了 pilot 保守的整段 NoOverlap。
"""
from collections import defaultdict

from ortools.sat.python import cp_model

from .common import solve


class ConflictZoneModel:
    def __init__(self, movements, horizon):
        self.mv, self.H = movements, horizon
        self.cp_model = cp_model.CpModel()
        self.dep = {}
        self.build()

    def build(self):
        m = self.cp_model
        by_zone = defaultdict(list)
        for mv in self.mv:
            d = m.NewIntVar(mv.get('earliest', 0), self.H, mv['id'] + ':dep')
            self.dep[mv['id']] = d
            for z in mv['zones']:
                s = m.NewIntVar(0, self.H + 10, f"{mv['id']}:{z['zone']}:s")
                e = m.NewIntVar(0, self.H + 10, f"{mv['id']}:{z['zone']}:e")
                m.Add(s == d + z['in'])
                m.Add(e == d + z['out'])
                by_zone[z['zone']].append(
                    m.NewIntervalVar(s, z['out'] - z['in'], e, f"{mv['id']}:{z['zone']}"))
        for ivs in by_zone.values():
            m.AddNoOverlap(ivs)
        m.Minimize(sum(self.dep.values()))

    def solve(self, limit=5.0):
        status, solver = solve(self.cp_model, limit)
        name = solver.StatusName(status)
        occ = None
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            occ = []
            for mv in self.mv:
                d = solver.Value(self.dep[mv['id']])
                for z in mv['zones']:
                    occ.append({'zone': z['zone'], 'in': d + z['in'],
                                'out': d + z['out'], 'label': mv['id']})
        return name, occ, solver
