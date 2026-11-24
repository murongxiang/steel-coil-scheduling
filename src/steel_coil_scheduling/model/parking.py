"""停车模型（增量 2.5）：有限逐节点停车容量（对停驻做 cumulative）。"""
from collections import defaultdict

from ortools.sat.python import cp_model

from .common import solve


class ParkingModel:
    def __init__(self, stays, caps, horizon):
        self.stays, self.caps, self.H = stays, caps, horizon
        self.cp_model = cp_model.CpModel()
        self.start = {}
        self.build()

    def build(self):
        m = self.cp_model
        by_node = defaultdict(list)
        for k, st in enumerate(self.stays):
            s = m.NewIntVar(st.get('earliest', 0), self.H, f'stay{k}:s')
            e = m.NewIntVar(0, self.H + st['duration'], f'stay{k}:e')
            iv = m.NewIntervalVar(s, st['duration'], e, f'stay{k}')
            self.start[k] = (s, e)
            by_node[st['node']].append(iv)
        for node, ivs in by_node.items():
            m.AddCumulative(ivs, [1] * len(ivs), self.caps.get(node, len(ivs)))
        m.Minimize(sum(s for s, _ in self.start.values()))

    def solve(self, limit=5.0):
        status, solver = solve(self.cp_model, limit)
        name = solver.StatusName(status)
        spans = None
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            spans = [(solver.Value(s), solver.Value(e)) for s, e in self.start.values()]
        return name, spans, solver
