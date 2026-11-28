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


def priority_window_key(jid, machine, ctx):
    """窗口解码的机器侧键 (桶号, 加工+换型, 名次, jid)。

    首位取 ``floor(rank / w)`` 而非名次本身：w 决定「按名次分批」的粒度，
    批内的先后交还给加工时长与换型代价，解码器于是能表达 SPT 一类动态分派，
    而不像纯名次那样把加工/换型信息完全压掉。w=1 时桶号即名次且名次在完整
    置换上唯一，后续分量不参与比较，故与 priority_rule 的选择逐位相同。
    """
    w = max(1, int(ctx.get('priority_window') or 1))
    rank = ctx.get('job_priority', {}).get(jid, 10 ** 9)
    proc = ctx['proc_dur'][jid][machine]
    sw = ctx['changeover']('G' if machine.startswith('G') else 'P',
                           ctx['machine_state'][machine], ctx['product'][jid])
    return (rank // w, proc + sw, rank, jid)


MACHINE_RULES = {'spt': spt_rule, 'edd': edd_rule, 'atc': atc_rule,
                 'alns_priority': priority_rule,
                 # alns_window 的键含窗口参数，由 pick_machine 直接构造。
                 'alns_window': priority_window_key}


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


def priority_window_vehicle_rule(cand, ctx):
    """窗口解码的车辆侧键 (桶号, -紧急度, 空驶代价, -载量, 最小 jid)。

    批量构成先按名次窗口聚拢，再在批内看紧急度与空驶代价，末两位把载量与
    钢卷 id 作为全序兜底（排序结果与字典迭代序无关）。w=1 时首位即名次且
    名次唯一，与 priority_vehicle_rule 的选择完全一致。
    """
    w = max(1, int(ctx.get('priority_window') or 1))
    pri = ctx.get('priority', {})
    rank = min(pri.get(c, 10 ** 9) for c in cand['coils'])
    return (rank // w, -cand['urgency'], ctx['reposition'][cand['from_node']],
            -cand['batch_size'], min(cand['coils']))


VEHICLE_RULES = {
    'nearest': nearest_vehicle_rule,
    'earliest_due': earliest_due_rule,
    'max_load': max_load_rule,
    'alns_priority': priority_vehicle_rule,
    'alns_window': priority_window_vehicle_rule,
}


def rule_context(instance, ready_jobs, machine_state, now, job_priority=None,
                 priority_window=1):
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
            'priority_window': priority_window,
            'changeover': lambda stage, a, b: changeover_cost(instance, stage, a, b)}


def pick_machine(ready_jobs, machines, ctx, rule_name):
    """对每台空闲机器选出最优 (卷, 机器) 分派；返回 {machine: (jid, proc, sw)}。

    候选键以规则打分为主序：非优先级规则按 (加工+换型, 规则分) 排序，优先级
    规则按 (名次, 加工+换型) 排序；末尾一律以 jid 收尾，保证排序是全序、
    不依赖 dict 迭代序。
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
            if rule_name in ('alns_priority', 'alns_window'):
                key = (rule(jid, machine, ctx), proc + sw)
            else:
                key = (proc + sw, rule(jid, machine, ctx))
            scored.append((key, jid, proc, sw))
        if scored:
            scored.sort()
            _, jid, proc, sw = scored[0]
            plan[machine] = (jid, proc, sw)
    return plan
