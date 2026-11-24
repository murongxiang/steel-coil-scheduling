"""可插拔分派规则：机器侧与车辆侧的构造式优先级。

规则是纯函数：给定当前仿真状态（就绪卷、机器空闲时刻、车辆状态）返回一个
排序，由 sim 按序尝试。机器侧规则按 (start_time, priority) 排序；车辆侧规则
返回候选任务的偏好序。所有规则的接口都为 Phase 3 的 RL 决策点预留（同一
「可行候选集 + 打分」结构）。

运行时错误字符串保持英文——它们是账本 grep 的 token 与验证契约。
"""
from collections import defaultdict

from ..data.contract import changeover_cost


# --- 机器侧规则：给 (候选卷, 机器) 打分。 ---------------------------------------

def _due_of(jid, ctx):
    return ctx['due'].get(ctx['order_of'][jid], 10 ** 9)


def spt_rule(jid, machine, ctx):
    """SPT：最短加工时间优先（同产品优先，免除换型）。"""
    return (ctx['proc_dur'][jid][machine], ctx['product'][jid] != ctx['machine_state'][machine])


def edd_rule(jid, machine, ctx):
    """EDD：最早交期优先（同产品优先，免除换型）。"""
    return (ctx['due'].get(ctx['order_of'][jid], 10 ** 9),
            ctx['product'][jid] != ctx['machine_state'][machine])


def atc_rule(jid, machine, ctx):
    """ATC 风格：延迟代价 / 加工时间，加权交期紧迫度（同产品优先）。"""
    now = ctx['now']
    proc = ctx['proc_dur'][jid][machine]
    slack = max(0, _due_of(jid, ctx) - now - proc)
    score = (ctx['weight'].get(ctx['order_of'][jid], 1) / proc) \
        * (2.0 if ctx['product'][jid] == ctx['machine_state'][machine] else 1.0) \
        / (1.0 + slack)
    return -score


def priority_rule(jid, machine, ctx):
    """ALNS priority rule: lower rank first, then EDD/SPT tie-break."""
    pri = ctx.get('job_priority', {}).get(jid, 10 ** 9)
    return (pri, _due_of(jid, ctx), ctx['proc_dur'][jid][machine])


MACHINE_RULES = {'spt': spt_rule, 'edd': edd_rule, 'atc': atc_rule,
                 'alns_priority': priority_rule}


# --- 车辆侧规则：给候选任务打分。 ----------------------------------------------

def nearest_vehicle_rule(cand, ctx):
    """最近空驶：优先选择换位代价最小的候选。"""
    return (ctx['reposition'][cand['from_node']], -cand['urgency'])


def earliest_due_rule(cand, ctx):
    """最早到期订单：优先选择所属订单交期最早的候选。"""
    return (-cand['urgency'], ctx['reposition'][cand['from_node']])


def max_load_rule(cand, ctx):
    """满载优先：优先选择能凑齐多卷大载的候选（减少车次总数）。"""
    return (-cand['batch_size'], ctx['reposition'][cand['from_node']], -cand['urgency'])


def priority_vehicle_rule(cand, ctx):
    pri = ctx.get('priority', {})
    return (min(pri.get(c, 10 ** 9) for c in cand['coils']),
            -cand['urgency'], ctx['reposition'][cand['from_node']])


VEHICLE_RULES = {
    'nearest': nearest_vehicle_rule,
    'earliest_due': earliest_due_rule,
    'max_load': max_load_rule,
    'alns_priority': priority_vehicle_rule,
}


def rule_context(instance, ready_jobs, machine_state, now, job_priority=None):
    """构造规则打分所需的共享上下文（sim 每个决策点调用一次）。"""
    order_of = {j['id']: j['order'] for j in instance['jobs']}
    product = {j['id']: j['product'] for j in instance['jobs']}
    proc_dur = {j['id']: j.get('processing_by_machine', {}) for j in instance['jobs']}
    due = {o['id']: o['due'] for o in instance['orders']}
    weight = {o['id']: o.get('weight', 1) for o in instance['orders']}
    return {'now': now, 'ready_jobs': ready_jobs, 'order_of': order_of,
            'product': product, 'proc_dur': proc_dur, 'due': due,
            'weight': weight, 'machine_state': machine_state,
            'job_priority': job_priority or {},
            'changeover': lambda stage, a, b: changeover_cost(instance, stage, a, b)}


def pick_machine(ready_jobs, machines, ctx, rule_name):
    """对每台空闲机器选出最优 (卷, 机器) 分派；返回 {machine: (jid, ...)}。

    候选键是 (start_time, rule_score)：start_time 保证换型间隙被尊重，
    rule_score 是规则给出的次级偏好。
    """
    rule = MACHINE_RULES.get(rule_name)
    if rule is None:
        raise ValueError(f'unknown machine rule: {rule_name}')
    plan = {}
    for machine in machines:
        scored = []
        for jid in ready_jobs:
            proc = ctx['proc_dur'].get(jid, {}).get(machine)
            if proc is None:
                continue                      # 该卷不在此机器的可选集
            sw = ctx['changeover']('G' if machine.startswith('G') else 'P',
                                   ctx['machine_state'][machine],
                                   ctx['product'][jid])
            if rule_name == 'alns_priority':
                scored.append((rule(jid, machine, ctx), proc + sw, jid, proc, sw))
            else:
                scored.append((proc + sw, rule(jid, machine, ctx), jid, proc, sw))
        if scored:
            scored.sort()
            if rule_name == 'alns_priority':
                _, _, jid, proc, sw = scored[0]
            else:
                _, _, jid, proc, sw = scored[0]
            plan[machine] = (jid, proc, sw)
    return plan
