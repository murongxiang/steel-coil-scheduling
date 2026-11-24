"""装载分批模型（增量 2.3）：把钢卷分组为最少的可装载车次。

一个批次只有在其二维布局 / 重量通过几何层 loading_catalog 时才可接受（边界、
互不重叠、产品兼容、额定载重）。模型选择把钢卷划分成此类批次的最小基数划分。
"""
from itertools import combinations

from ortools.sat.python import cp_model

from ..geometry.loading import loading_catalog
from .common import solve


def loadable_batches(vehicle, coils, max_size=None):
    """在该车辆上存在合法二维布局且重量合法的钢卷子集（使用几何目录）。"""
    cap = max_size or len(coils)
    out = []
    for r in range(1, cap + 1):
        for combo in combinations(range(len(coils)), r):
            items = [coils[k] for k in combo]
            cat = loading_catalog(vehicle, items)
            if cat.get('patterns'):
                out.append({'coils': list(combo), 'placement': cat['patterns'][0]})
    return out


class BatchLoadingModel:
    """把钢卷分组为单辆车上的最少可装载车次。"""
    def __init__(self, vehicle, coils, max_size=None):
        self.vehicle, self.coils = vehicle, coils
        self.batches = loadable_batches(vehicle, coils, max_size)
        self.cp_model = cp_model.CpModel()
        self.build()

    def build(self):
        m = self.cp_model
        self.pick = [m.NewBoolVar('b_' + '_'.join(map(str, b['coils']))) for b in self.batches]
        for k in range(len(self.coils)):
            covering = [p for p, b in zip(self.pick, self.batches) if k in b['coils']]
            m.Add(sum(covering) == 1)
        m.Minimize(sum(self.pick))

    def solve(self, limit=5.0):
        status, solver = solve(self.cp_model, limit)
        name = solver.StatusName(status)
        chosen = None
        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            chosen = [b for b, p in zip(self.batches, self.pick) if solver.Value(p)]
        return name, chosen, solver
