"""机器阶段模型（增量 2.1）：加工 / 包装的异质机器、换型与维护。

补齐被锁定 pilot 遗漏的加工能力：多台可选机器 + 每台机器的加工时长、与序列相关
的非零产品换型、机器初始配置、维护规避。每个解都由独立回放 replay_machines 检查
（不复用任何 CP 约束）。

消费 Phase 0 全模式字段：eligible_machines、processing_by_machine、
eligible_packagers、packaging_by_packager、changeover、machine_initial_product、
maintenance。
"""
from collections import defaultdict

from ortools.sat.python import cp_model

from ..data.contract import changeover_cost
from .common import solve


def sequence_machine(m, instance, machine, items, stage):
    """带维护的 NoOverlap + 带换型间隙的回路排序。

    每个 item 字典需要：iv（可选区间）、pres（布尔）、start、end、prod。机器阶段
    与源匹配模型共用此函数。
    """
    ivs = [it['iv'] for it in items]
    for a, b in instance.get('maintenance', {}).get('machine:' + machine, []):
        ivs.append(m.NewFixedSizeIntervalVar(a, b - a, f'maint:{machine}:{a}:{b}'))
    m.AddNoOverlap(ivs)
    init = instance.get('machine_initial_product', {}).get(machine)
    present = [it['pres'] for it in items]
    none = m.NewBoolVar(f'{machine}:none')
    m.Add(sum(present) == 0).OnlyEnforceIf(none)
    m.Add(sum(present) >= 1).OnlyEnforceIf(none.Not())
    arcs = [(0, 0, none)]
    for idx, it in enumerate(items, 1):
        arcs.append((idx, idx, it['pres'].Not()))
        first = m.NewBoolVar(f'{machine}:first:{idx}')
        last = m.NewBoolVar(f'{machine}:last:{idx}')
        arcs.extend([(0, idx, first), (idx, 0, last)])
        m.AddImplication(first, it['pres'])
        m.AddImplication(last, it['pres'])
        if init is not None:
            sw0 = changeover_cost(instance, stage, init, it['prod'])
            if sw0 > 0:
                m.Add(it['start'] >= sw0).OnlyEnforceIf(first)
        for jdx, jt in enumerate(items, 1):
            if idx == jdx:
                continue
            arc = m.NewBoolVar(f'{machine}:arc:{idx}:{jdx}')
            arcs.append((idx, jdx, arc))
            m.AddImplication(arc, it['pres'])
            m.AddImplication(arc, jt['pres'])
            sw = changeover_cost(instance, stage, it['prod'], jt['prod'])
            m.Add(jt['start'] >= it['end'] + sw).OnlyEnforceIf(arc)
    m.AddCircuit(arcs)


class MachineStageModel:
    """机器阶段（加工 + 包装）CP 模型。"""
    def __init__(self, instance):
        self.instance = instance
        self.cp_model = cp_model.CpModel()
        self.U = instance['U']
        self.release = {o['id']: o['release'] for o in instance['orders']}
        self.proc = {}   # job -> 加工结束变量或 None
        self.pack = {}   # job -> 包装结束变量
        self.assign = defaultdict(dict)  # job -> {machine: bool}
        self.pack_assign = defaultdict(dict)
        self.times = {}  # job -> 选定阶段起止变量字典
        self.build()

    def _stage(self, job, stage, eligible, duration_of, earliest, assign_store):
        """每个可选机器一个可选区间；返回 (选定结束变量, items)。"""
        m = self.cp_model
        items, choices, presences = [], [], []
        for mc in eligible:
            dur = duration_of(mc)
            pres = m.NewBoolVar(f"{job['id']}:{stage}:{mc}")
            s = m.NewIntVar(0, self.U, f"{job['id']}:{stage}s:{mc}")
            e = m.NewIntVar(0, self.U, f"{job['id']}:{stage}e:{mc}")
            iv = m.NewOptionalIntervalVar(s, dur, e, pres, f"{job['id']}:{stage}iv:{mc}")
            m.Add(s >= earliest).OnlyEnforceIf(pres)
            assign_store[job['id']][mc] = pres
            item = {'job': job['id'], 'machine': mc, 'start': s, 'end': e,
                    'pres': pres, 'iv': iv, 'prod': job['product'], 'dur': dur}
            self.lookup[(job['id'], stage, mc)] = item
            items.append(item)
            choices.append((pres, e))
            presences.append(pres)
        m.AddExactlyOne(presences)
        chosen = m.NewIntVar(0, self.U, f"{job['id']}:{stage}end")
        for pres, e in choices:
            m.Add(chosen == e).OnlyEnforceIf(pres)
        return chosen, items

    def build(self):
        m = self.cp_model
        self.lookup = {}
        proc_items, pack_items = defaultdict(list), defaultdict(list)
        for j in self.instance['jobs']:
            rel = self.release[j['order']]
            if j.get('initial_stock_id'):
                proc_end = None
            else:
                proc_end, items = self._stage(
                    j, 'proc', j['eligible_machines'],
                    lambda mc, j=j: j['processing_by_machine'][mc], rel, self.assign)
                for it in items:
                    proc_items[it['machine']].append(it)
            self.proc[j['id']] = proc_end
            earliest = proc_end if proc_end is not None else rel
            pack_end, pitems = self._stage(
                j, 'pack', j['eligible_packagers'],
                lambda mc, j=j: j['packaging_by_packager'][mc], earliest, self.pack_assign)
            for it in pitems:
                pack_items[it['machine']].append(it)
            self.pack[j['id']] = pack_end
        for machine, items in proc_items.items():
            self._sequence(machine, items, 'G')
        for machine, items in pack_items.items():
            self._sequence(machine, items, 'P')
        m.Minimize(sum(self.pack.values()))

    def _sequence(self, machine, items, stage):
        sequence_machine(self.cp_model, self.instance, machine, items, stage)

    def extract(self, solver):
        val = solver.Value
        jobs = {}
        for j in self.instance['jobs']:
            rec = {'product': j['product'], 'processing': None, 'proc_machine': None}
            if self.proc[j['id']] is not None:
                mc = next(mc for mc, p in self.assign[j['id']].items() if val(p))
                it = self.lookup[(j['id'], 'proc', mc)]
                rec['proc_machine'] = mc
                rec['processing'] = [val(it['start']), val(it['end'])]
            pmc = next(mc for mc, p in self.pack_assign[j['id']].items() if val(p))
            pit = self.lookup[(j['id'], 'pack', pmc)]
            rec['pack_machine'] = pmc
            rec['packaging'] = [val(pit['start']), val(pit['end'])]
            jobs[j['id']] = rec
        return {'jobs': jobs, 'objective': sum(v['packaging'][1] for v in jobs.values())}

    def solve(self, limit=5.0):
        status, solver = solve(self.cp_model, limit)
        name = solver.StatusName(status)
        sol = self.extract(solver) if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
        return name, sol, solver
