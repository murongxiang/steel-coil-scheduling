"""自适应大邻域搜索（ALNS）：解的表示、算子池、自适应权重、接受与终止。

解 **S = (π, w)**：``π`` 是全体钢卷 job id 的完整置换，``w`` 是优先级窗口宽度。
解码完全交给 :func:`heuristic.sim.run`（``machine_rule='alns_window'`` +
``vehicle_rule='alns_window'`` + ``priority_window=w``）：机器侧键
``(⌊rank/w⌋, 加工+换型, rank, jid)``、车辆侧键
``(⌊min rank/w⌋, -urgency, 空驶代价, -载量, min jid)``。

为什么要把窗口加进表示：纯置换把优先级名次钉在决策首位，加工时长与换型代价
被完全压掉，静态置换于是无法表达 SPT 一类动态分派；窗口把名次切成桶，桶内
交还给加工/换型（车辆侧为紧急度/空驶代价），``w=n`` 退化为 SPT，``w=1``
退化为纯名次。两端都被包含，所以 (π,w) 空间是旧 π 空间的严格扩张，也是构造式
规则（SPT）的超集，搜索才有一个非退化的邻域可走。

三条贯穿全模块的不变量：

1. 进出每个算子的状态都是完整置换：修复时用「尾填充」把部分序列补成完整
   置换再解码（见 :func:`_tail_fill`）。若用截断置换去评估插入位置，等于在
   另一个目标函数上做决策，而这样的解通常还能通过 replay，错误会静默传播。
2. 任何进入 incumbent 的解都先过 :func:`verification.replays.replay_full`；
   目标值一律由 :func:`model.unified.scalar_objective` 给出，并用
   ``F = A·U1 + B·U2 + U3`` 的混合进制分解交叉校验 tier（不一致即报错）。
3. 决策只看计数器与单一 ``rng``；墙钟只出现在 ``seconds`` 与 ``history``
   的书写处，因此固定 (case, seed, 参数) 时轨迹可复现。
"""
from __future__ import annotations

import math
import random
import time

from collections import Counter, deque
from dataclasses import dataclass, field

from ..model.unified import lexical_scalar, scalar_objective
from ..verification.replays import replay_full
from . import sim


# --- 配置与结果契约 ------------------------------------------------------------

@dataclass(frozen=True)
class AlnsConfig:
    """一次 ALNS 运行的全部参数（默认值即论文口径）。"""

    # 终止：解码预算是主终止，迭代数是兜底；``0`` 表示按规模取默认。
    eval_budget: int = 0
    max_iterations: int = 5000
    stall: int = 0
    time_budget: float = 0.0          # 0 = 关闭；>0 是安全阀，一旦使用即 non-deterministic

    # 搜索空间与算子池
    seed: int | None = None
    ruin: int = 3                     # 毁坏规模上界（D1/D2/D3 的 k 由它封顶）
    window_set: tuple[int, ...] = ()  # 空 = W(n)
    destroy_pool: tuple[str, ...] = ('random', 'expensive', 'shaw', 'block', 'window')
    repair_pool: tuple[str, ...] = ('greedy', 'regret2', 'random')
    restrict_positions: bool = True   # n >= 16 时用受限位置集，否则全位置

    # 自适应权重
    rho: float = 0.10
    segment: int = 0                  # 0 = 按规模（n<=12 为 100 次迭代，否则 2000 次解码）
    sigma: tuple[int, int, int] = (33, 9, 13)
    p_min: float = 0.02
    p_max: float = 0.35

    # 接受准则（温度以 B = H + 2 为单位标定）
    t0_factor: float = 1.5
    t_end_factor: float = 0.02
    max_reheats: int = 2

    # 其余
    include_baseline_incumbent: bool = False
    expensive_layer: str = 'wdk'      # D2 的「贵」度量取自 u3.layers 的哪一层
    cache_limit: int = 2048
    max_ticks: int = 5000             # 传给 sim.run
    stall_limit: int = 50             # 传给 sim.run
    history_every: int = 25


@dataclass(frozen=True)
class Evaluation:
    """一次解码的结果；``solution`` 已通过 replay_full。"""

    objective: int
    u1: int
    u2: int
    u3: int
    solution: dict
    errors: tuple = ()


@dataclass
class AlnsResult:
    """一次 ALNS 运行的落盘对象（字段名即遥测契约）。"""

    valid: bool
    best_perm: list[str] = field(default_factory=list)
    best_window: int = 1
    best_solution: dict | None = None
    best_objective: int | None = None
    tiers: dict = field(default_factory=dict)
    init_objective: int | None = None
    iterations: int = 0
    decodes: int = 0
    invalid_candidates: int = 0
    invalid_reasons: list = field(default_factory=list)
    reheats: int = 0
    stop_reason: str = 'init_failed'
    operator_stats: dict = field(default_factory=dict)
    segments: list = field(default_factory=list)
    history: list = field(default_factory=list)
    seconds: float = 0.0
    deterministic: bool = True
    start_source: str = 'alns_window_init'
    seeded_with_baseline: bool = False
    baseline: dict = field(default_factory=dict)
    errors: list = field(default_factory=list)


# --- 规模相关的默认值 ----------------------------------------------------------

def windows_for(n_coils):
    """W(n) = {1, 2, 3, ⌈n/2⌉, n} 去重并升序。

    两端各有作用：``w=n`` 让桶号恒为 0，机器侧等价于 SPT；``w=1`` 等价于纯
    名次。中间窗口让「前若干名」内部再按加工/换型排序，这是构造式规则无法
    表达、而批次组合又需要的那一档自由度。
    """
    return tuple(sorted({1, 2, 3, (n_coils + 1) // 2, n_coils}
                        if n_coils >= 1 else {1}))


def default_eval_budget(n_coils):
    """解码预算：由单次解码耗时与目标运行时长反推，而不是按迭代数拍脑袋。

    n<=12 时单次解码中位数约 0.6–1.0 ms，20000 次约 12–20 s；
    n>=16 时单次解码约 2–4 ms，15000 次约 30–60 s。
    """
    return 20000 if n_coils <= 12 else 15000


def default_stall(n_coils):
    """连续无改进阈值 = max(250, 4L)，L 为小规模段长 100 次迭代。"""
    return max(250, 4 * 100)


def _segment_closed(n_coils, segment, iters, decodes, it0, dec0):
    """段是否结束。

    小规模按迭代计段（单次迭代成本稳定）；大实例单迭代解码数随算子波动 3–10
    倍，按解码计段才能让各算子的 ``avg_score`` 可比——否则「便宜算子」的每次
    调用得分会被系统性放大。大实例同时给迭代数上下限，避免成本极端时一段拖太久。
    """
    if n_coils <= 12:
        return (iters - it0) >= (segment or 100)
    if iters - it0 < 25:
        return False
    return (decodes - dec0) >= (segment or 2000) or (iters - it0) >= 200


# --- 目标值与层分解 ------------------------------------------------------------

def tiers_of(instance, sol):
    """从已通过 replay 的解算 (U1, U2, U3)，与 scalar_objective 的分层同口径。"""
    horizon, kappa = instance['H'], instance['kappa']
    u1 = u2 = 0
    for order in instance['orders']:
        end = max(sol['jobs'][jid]['packaging'][1] for jid in order['jobs'])
        on_time = end <= horizon
        tard = max(0, min(end, horizon) - order['due'])
        u1 += 0 if on_time else 1
        u2 += order.get('weight', 1) * (tard + kappa * (0 if on_time else 1))
    u3_layers = sol.get('u3') or {}
    u3 = u3_layers.get('clamped_total')
    if u3 is None:
        u3 = min(u3_layers.get('total', 0), horizon)
    return int(u1), int(u2), int(u3)


class Evaluator:
    """唯一解码入口：sim.run -> replay_full -> scalar_objective -> 交叉校验。

    缓存键是 ``(tuple(π), w)`` 且每个实例一份（实例自身存在于本对象中），
    因为同一个 π 在不同窗口下的目标值不同，漏掉 w 会得到一个「看起来合理」
    的错误目标值。缓存是纯函数记忆，命中与否不改变任何决策，只改变
    ``decodes`` 计数。
    """

    def __init__(self, instance, config=None):
        self.instance = instance
        self.config = config or AlnsConfig()
        self.job_ids = [j['id'] for j in instance['jobs']]
        self._job_set = set(self.job_ids)
        self.B, self.A = lexical_scalar(instance)
        self.cache = {}
        self._fifo = deque()
        self.decodes = 0
        self.invalid = 0
        self.last_errors = []
        # 非法候选的原因分布：只保留"整句"计数，便于事后复核闸门是否在按预期拒绝。
        self.error_counter = Counter()

    def __call__(self, perm, window):
        window = max(1, int(window))
        if len(perm) != len(self.job_ids) or set(perm) != self._job_set:
            raise ValueError('candidate priority sequence is not a full permutation')
        key = (tuple(perm), window)
        if key in self.cache:
            return self.cache[key]
        evaluation = self._decode(key[0], window)
        self.decodes += 1
        self._remember(key, evaluation)
        return evaluation

    def _remember(self, key, evaluation):
        self.cache[key] = evaluation
        self._fifo.append(key)
        limit = max(1, int(self.config.cache_limit))
        while len(self.cache) > limit:
            old = self._fifo.popleft()
            self.cache.pop(old, None)

    def _decode(self, perm, window):
        priority = {jid: i for i, jid in enumerate(perm)}
        try:
            sol, _ = sim.run(self.instance, machine_rule='alns_window',
                             vehicle_rule='alns_window', seed=0,
                             job_priority=priority, priority_window=window,
                             max_ticks=self.config.max_ticks,
                             stall_limit=self.config.stall_limit)
        except Exception as exc:                 # 死锁 / 无合法装载 / 视野溢出
            self.invalid += 1
            self.last_errors = [f'{type(exc).__name__}: {exc}']
            self.error_counter[self.last_errors[0]] += 1
            return None
        report = replay_full(self.instance, sol)
        if not report['valid']:
            self.invalid += 1
            self.last_errors = list(report['errors'])
            for err in self.last_errors:
                self.error_counter[err] += 1
            return None
        u1, u2, u3 = tiers_of(self.instance, sol)
        objective = scalar_objective(self.instance, sol)
        # 混合进制分解是 lexical_scalar 前提的直接检验：B = H+2 > U3 且
        # A = (Pmax+1)·B > U2，故 F 能唯一还原 tier。若对不上，说明标量化
        # 的前提被破坏，继续搜索只会围绕一个错误的目标值转，必须立刻报错。
        expect = self.A * u1 + self.B * u2 + u3
        if objective != expect:
            raise RuntimeError(
                f'lexicographic scalarization broken: F={objective} != '
                f'A*U1+B*U2+U3={expect} (A={self.A}, B={self.B}, '
                f'tiers={(u1, u2, u3)})')
        if (objective // self.A, (objective % self.A) // self.B,
                (objective % self.A) % self.B) != (u1, u2, u3):
            raise RuntimeError(
                f'F={objective} does not decode to tiers {(u1, u2, u3)}')
        return Evaluation(objective=objective, u1=u1, u2=u2, u3=u3,
                          solution=sol, errors=tuple())


# --- 状态与上下文 --------------------------------------------------------------

@dataclass
class State:
    """一个完整置换 + 它的窗口与（可选的）解码结果。

    ``reference`` 是本轮迭代的现任置换：尾填充用它决定未插入元素之间的相对
    次序，从而「部分序列 + 尚未插入元素」总是补成完整置换。
    """

    perm: list[str]
    window: int
    evaluation: Evaluation | None
    reference: list[str]
    ctx: 'Ctx | None' = None

    @property
    def n(self):
        return len(self.perm)


@dataclass
class Ctx:
    """算子共享的只读上下文（每轮迭代重建一次）。"""

    instance: dict
    evaluator: Evaluator
    config: AlnsConfig
    windows: tuple
    n: int
    job: dict
    release_of: object
    due_of: dict
    position: dict
    release_rank: dict
    next_window: int | None = None

    def new_window(self, state, rng):
        """D5 之外的算子不改窗口；这里给出「换成哪个窗口」的确定性抽签。"""
        options = [w for w in self.windows if w != state.window]
        if not options:
            return None
        return options[rng.randrange(len(options))]


def _build_ctx(instance, evaluator, config, windows, reference):
    job = {j['id']: j for j in instance['jobs']}
    release = {o['id']: o['release'] for o in instance['orders']}
    due = {o['id']: o['due'] for o in instance['orders']}
    release_of = {jid: release[job[jid]['order']] for jid in job}
    ordered = sorted(job, key=lambda j: (release_of[j], j))
    release_rank = {jid: i for i, jid in enumerate(ordered)}
    position = {jid: i for i, jid in enumerate(reference)}
    return Ctx(instance=instance, evaluator=evaluator, config=config,
               windows=windows, n=len(job), job=job, release_of=release_of,
               due_of={jid: due[job[jid]['order']] for jid in job},
               position=position, release_rank=release_rank)


# --- 共用小工具 ----------------------------------------------------------------

def _tail_fill(state, partial, pending):
    """把部分序列补成完整置换：先按参考序补，最后按 jid 升序兜底。

    插入位置的真实代价只能在对完整置换解码时读到；用截断序列评估会把「其余
    元素暂时排在末尾」的假目标当成真目标，因此修复算子每一次 oracle 调用都
    经过这里。
    """
    used = set(partial)
    rest = []
    for jid in state.reference:
        if jid in pending and jid not in used:
            rest.append(jid)
            used.add(jid)
    for jid in sorted(pending):
        if jid not in used:
            rest.append(jid)
            used.add(jid)
    return list(partial) + rest


def _remove_positions(state, positions):
    """按位置集合移除，返回 (剩余序列, 被移除序列)，两者都保持参考相对序。"""
    kill = set(positions)
    partial, removed = [], []
    for i, jid in enumerate(state.perm):
        (removed if i in kill else partial).append(jid)
    return partial, removed


def _roulette_without_replacement(pool, weights, k, rng):
    """按权重不放回抽 k 个；权重全为 0 时退化为均匀抽样。

    轮盘用单一 rng 且每次抽样都消耗固定数量的随机数（一次 random()），
    所以给定 rng 状态时抽取序列唯一。
    """
    pool = list(pool)
    weights = [float(w) for w in weights]
    picked = []
    while pool and len(picked) < k:
        total = sum(weights)
        if total <= 0.0:
            idx = rng.randrange(len(pool))
        else:
            target = rng.random() * total
            acc = 0.0
            idx = len(pool) - 1
            for i, w in enumerate(weights):
                acc += w
                if target < acc:
                    idx = i
                    break
        picked.append(pool.pop(idx))
        weights.pop(idx)
    return picked


def _k_upper(ctx):
    """D1/D2 的移除数上界：min(ruin, 3, ⌊n/3⌋)，至少 1。"""
    return max(1, min(int(ctx.config.ruin), 3, ctx.n // 3 or 1))


def _positions_for(state, partial, jid, ctx):
    """插入位置集：小规模用全位置，大规模用受限集以压住单迭代解码数。

    n=20 时全位置修复单次要 ~60 次解码（约 0.25 s），预算内只能跑几百次
    迭代，采样不足；受限集把单次压到 ~25 次解码，迭代数与算子覆盖才够。
    """
    limit = len(partial)
    if ctx.n <= 12 or not ctx.config.restrict_positions:
        return list(range(limit + 1))
    ordered = [0, limit]
    ordered.append(min(limit, max(0, ctx.release_rank.get(jid, 0))))
    orig = ctx.position.get(jid)
    if orig is not None:
        for delta in (-2, -1, 0, 1, 2):
            ordered.append(min(limit, max(0, orig + delta)))
    order_id = ctx.job[jid]['order']
    for i, other in enumerate(partial):
        if ctx.job[other]['order'] == order_id:
            ordered.append(i)
            ordered.append(min(limit, i + 1))
    seen = []
    for pos in ordered:
        if 0 <= pos <= limit and pos not in seen:
            seen.append(pos)
        if len(seen) >= 12:
            break
    return seen


# --- D. 毁坏算子 ---------------------------------------------------------------
#
# 全部算子返回 (partial, removed)，且 partial 保持参考相对序；除 D5 之外都不
# 解码（D2 直接复用现任解的 u3.layers，边际信息免费）。所有「取哪些」都只经
# 单一 rng 与以 jid 收尾的排序，因此调用序列确定。

def destroy_random(state, rng, ctx):
    """D1：随机位置。最小侵入的多样化来源。"""
    k = rng.randint(1, _k_upper(ctx))
    return _remove_positions(state, rng.sample(range(state.n), k))


def destroy_expensive(state, rng, ctx):
    """D2：按现任解的分层代价做 ``score^3`` 轮盘。

    直接利用 :func:`heuristic.emit.build_u3` 已产出的逐卷分层代价：搬走最拖累
    泊位/出口驻留的那几卷。用轮盘而非确定性 top-k，是为了不让搜索反复只看
    同一批「最贵」卷而放弃次贵但结构上更关键的卷；三次方放大差距，使代价
    量级差异能被读到，同时保留低代价卷被抽中的可能。
    """
    layers = ((state.evaluation.solution.get('u3') or {}).get('layers') or {})
    key = ctx.config.expensive_layer
    scores = [float(layers.get(jid, {}).get(key, 0.0)) for jid in state.perm]
    k = rng.randint(1, _k_upper(ctx))
    picked = _roulette_without_replacement(state.perm, [s ** 3 for s in scores],
                                           k, rng)
    positions = [ctx.position[jid] for jid in picked]
    return _remove_positions(state, positions)


def destroy_marginal(state, rng, ctx):
    """D2'：边际代价移除（逐个移除后重解码，取 F 增量最大的 k 个）。

    只在 n<=12 默认启用；n>=16 时只在一份随机子样本上算边际，否则单次调用
    就要 n 次解码。它是唯一自带 O(n) 解码成本的毁坏算子。
    """
    candidates = list(state.perm)
    if ctx.n > 12:
        candidates = rng.sample(candidates, min(8, ctx.n))
    base = state.evaluation.objective
    gains = []
    for jid in candidates:
        # 完整置换 = 其余卷保持原序 + 该卷推到末尾；这就是「移除它」在
        # (π, w) 空间里的确切含义，截断序列会让目标值不可比。
        perm = [j for j in state.perm if j != jid] + [jid]
        evaluation = ctx.evaluator(perm, state.window)
        gain = (evaluation.objective - base) if evaluation is not None else -1
        gains.append((gain, jid))
    gains.sort()                                  # (增量降序, jid)
    k = max(1, min(int(ctx.config.ruin), 3, ctx.n // 3 or 1))
    picked = [jid for _, jid in gains[:k]]
    return _remove_positions(state, [ctx.position[j] for j in picked])


def destroy_shaw(state, rng, ctx):
    """D3：Shaw 相关性移除。

    R = |release 差| + |due 差| + [产品不同] + |质量差| + |位置差|，锚点随机、
    其余按 R² 轮盘不放回抽。相关性邻域是「同一时间窗、同一产品、同一批次」
    这几类耦合的代理：它们共享车辆、泊位与换型，搬动一个往往必须搬动另一个
    才能腾出真实的空间。
    """
    anchor = state.perm[rng.randrange(state.n)]
    k = max(2, min(int(ctx.config.ruin), max(3, ctx.n // 4)))
    k = min(k, state.n)
    rest = [j for j in state.perm if j != anchor]
    weights = []
    for jid in rest:
        r = (abs(ctx.release_of[jid] - ctx.release_of[anchor])
             + abs(ctx.due_of[jid] - ctx.due_of[anchor])
             + (0 if ctx.job[jid]['product'] == ctx.job[anchor]['product'] else 1)
             + abs(ctx.job[jid]['mass'] - ctx.job[anchor]['mass'])
             + abs(ctx.position[jid] - ctx.position[anchor]))
        weights.append(float(r) ** 2)
    picked = [anchor] + _roulette_without_replacement(rest, weights, k - 1, rng)
    return _remove_positions(state, [ctx.position[j] for j in picked])


def destroy_block(state, rng, ctx):
    """D4：连续块或整单移除（各 50%）。

    纯位置级移动改不动「哪些卷同车、换型如何分块」；整单移除第一次让批次
    组合本身成为可搜索对象——订单两卷成对，移除整单相当于强制重新编组。
    """
    if rng.random() < 0.5:
        length = min(rng.randint(2, max(2, min(6, ctx.n))), ctx.n)
        start = rng.randrange(max(1, ctx.n - length + 1))
        return _remove_positions(state, range(start, start + length))
    order_id = sorted({ctx.job[jid]['order'] for jid in state.perm})
    pick = order_id[rng.randrange(len(order_id))]
    positions = [i for i, jid in enumerate(state.perm)
                 if ctx.job[jid]['order'] == pick]
    return _remove_positions(state, positions)


def destroy_window(state, rng, ctx):
    """D5：只换窗口宽度，置换不动。

    它把「同一置换在不同分派粒度下」的解耦开，成本只有 1 次解码；没有它，
    窗口维度只能靠毁坏-修复间接漂移，权重统计也无法区分「换窗口」与「搬家」。
    """
    new_window = ctx.new_window(state, rng)
    if new_window is not None:
        ctx.next_window = new_window
    return list(state.perm), []


# --- R. 修复算子 ---------------------------------------------------------------
#
# 签名统一为 (state, evaluator, rng, removed) -> 完整置换；state.perm 是待填充
# 的部分序列，state.reference 是被移除前的参考序。

def repair_greedy(state, evaluator, rng, removed):
    """R1：逐个元素做「最优插入」，并列取更靠前的插入位。"""
    partial = list(state.perm)
    order = list(removed)
    rng.shuffle(order)
    remaining = set(order)
    for jid in order:
        remaining.discard(jid)
        best = None
        for pos in _positions_for(state, partial, jid, state.ctx):
            candidate = _tail_fill(state, partial[:pos] + [jid] + partial[pos:],
                                   remaining)
            evaluation = evaluator(candidate, state.window)
            if evaluation is None:
                continue
            key = (evaluation.objective, pos)
            if best is None or key < best[0]:
                best = (key, pos)
        if best is None:
            partial.append(jid)
        else:
            partial.insert(best[1], jid)
    return partial


def repair_regret2(state, evaluator, rng, removed):
    """R2：regret-2 精修。每轮插入「次优-最优」差最大的元素。

    先插入后悔值最大的元素，是为了避免「先把别人家最好的位置占掉」这种
    只在后期才暴露的坏决策；并列时优先 c1 更小者、再优先 jid。
    """
    partial = list(state.perm)
    remaining = set(removed)
    ctx = state.ctx
    while remaining:
        choice = None
        for jid in sorted(remaining):
            costs = []
            for pos in _positions_for(state, partial, jid, ctx):
                candidate = _tail_fill(
                    state, partial[:pos] + [jid] + partial[pos:],
                    remaining - {jid})
                evaluation = evaluator(candidate, state.window)
                if evaluation is not None:
                    costs.append((evaluation.objective, pos))
            if not costs:
                continue
            costs.sort()
            c1 = costs[0][0]
            c2 = costs[1][0] if len(costs) > 1 else c1
            key = (-(c2 - c1), c1, jid)
            if choice is None or key < choice[0]:
                choice = (key, jid, costs[0][1])
        if choice is None:                       # 无法插入：按 jid 顺序补尾
            partial.extend(sorted(remaining))
            break
        _, jid, pos = choice
        partial.insert(pos, jid)
        remaining.discard(jid)
    return partial


def repair_random(state, evaluator, rng, removed):
    """R3：阈值化随机插入。

    每个元素在「F 不超过其最优值 + θ」的位置里随机选一个，θ 取该元素插入
    代价分布的 30 分位与 5 个 tick 的较大者。阈值以 tick 为单位而不是按 F
    的百分比：F 是分层标量，跨 instance 跨 4 个数量级，百分比阈值会把一个
    U2 单位的差异当成微小扰动。
    """
    partial = list(state.perm)
    order = list(removed)
    rng.shuffle(order)
    remaining = set(order)
    ctx = state.ctx
    for jid in order:
        remaining.discard(jid)
        scored = []
        for pos in _positions_for(state, partial, jid, ctx):
            candidate = _tail_fill(state, partial[:pos] + [jid] + partial[pos:],
                                   remaining)
            evaluation = evaluator(candidate, state.window)
            if evaluation is not None:
                scored.append((evaluation.objective, pos))
        if not scored:
            partial.append(jid)
            continue
        scored.sort()
        best_cost = scored[0][0]
        costs = sorted(c for c, _ in scored)
        quantile = costs[min(len(costs) - 1, int(0.30 * (len(costs) - 1)))]
        theta = max(quantile - best_cost, 5)
        allowed = [entry for entry in scored if entry[0] <= best_cost + theta]
        pick = allowed[rng.randrange(len(allowed))]
        partial.insert(pick[1], jid)
    return partial


def destroy_trip(state, rng, ctx):
    """D6：车次级批组重组。

    现有毁坏算子都作用在「卷」的层面上（随机/贵/相关/块/窗口），没有任何一个
    专门打散**一辆车已配好的批组**——而批组（哪几卷同车、走哪条走廊）正是本问题
    最难、也最容易被搜索锁死的决策。本算子整辆移出，迫使 repair 重新组批，
    从而进入「同样这些卷、不同分组」的邻域。
    """
    sol = (state.evaluation.solution or {})
    trips = [t for t in (sol.get('trips') or []) if len(t.get('coils') or []) >= 2]
    if not trips:
        return destroy_random(state, rng, ctx)
    trips.sort(key=lambda t: -len(t['coils']))
    head = trips[:max(1, len(trips) // 2)]        # 偏向装载重的车次
    picked = list(rng.choice(head)['coils'])
    positions = [ctx.position[jid] for jid in picked if jid in ctx.position]
    if not positions:
        return destroy_random(state, rng, ctx)
    return _remove_positions(state, positions)


DESTROY_OPERATORS = {
    'random': destroy_random,
    'expensive': destroy_expensive,
    'marginal': destroy_marginal,
    'shaw': destroy_shaw,
    'block': destroy_block,
    'window': destroy_window,
    'trip': destroy_trip,
}

REPAIR_OPERATORS = {
    'greedy': repair_greedy,
    'regret2': repair_regret2,
    'random': repair_random,
}


# --- 自适应权重 ----------------------------------------------------------------

def _project_capped_simplex(raw, p_min, p_max, iterations=80):
    """把非负向量投影到 {p : sum(p)=1, p_min <= p_i <= p_max} 上。

    对移位量 lambda 做二分：``p_i(lambda) = clamp(raw_i + lambda, p_min, p_max)``，
    ``sum(p(lambda))`` 关于 lambda 单调不减，故可行域非空时二分必收敛。
    可行域要求 ``n*p_min <= 1 <= n*p_max``；不满足时退化为等概率，并保证仍在界内。
    """
    n = len(raw)
    if n == 0:
        return []
    lo_bound, hi_bound = p_min, p_max
    if n * lo_bound > 1.0:            # 不可能同时满足下限
        return [1.0 / n] * n
    if n * hi_bound < 1.0:            # 不可能同时满足上限
        return [1.0 / n] * n
    lo = min(raw) - 1.0
    hi = max(raw) + 1.0
    for _ in range(iterations):
        mid = 0.5 * (lo + hi)
        total = sum(min(hi_bound, max(lo_bound, r + mid)) for r in raw)
        if total > 1.0:
            hi = mid
        else:
            lo = mid
    lam = 0.5 * (lo + hi)
    p = [min(hi_bound, max(lo_bound, r + lam)) for r in raw]
    total = sum(p)
    if total <= 0.0:
        return [1.0 / n] * n
    return [v / total for v in p]


class AdaptiveWeights:
    """Ropke–Pisinger 风格算子权重。

    每段末按 ``s_k = S_k / max(1, n_k)``（每调用平均分，分母是**该算子**被调用
    次数而不是总迭代数）做指数平滑，然后投影到「带上下限的概率单纯形」上：
    既要求 sum(p)=1，又要求 p in [p_min, p_max]。

    「先钳制再归一化」与「先归一化再钳制」都是错的：前者在钳制后除以一个偏小的
    总和，会把被压到上限的项重新顶上去（3 算子池 (0.9,0.05,0.05) 会变成
    (0.926,0.037,0.037)，上限 0.5 形同虚设）；后者则使 sum(p) != 1。
    这里用移位二分求 ``p_i = clamp(raw_i + lambda, p_min, p_max)`` 且 sum=1，
    上下限与归一化同时满足。

    ``weight`` 停留在 σ 的尺度上（初值 1，段末是被平滑过的平均分），因为
    ``w ← (1−ρ)w + ρs`` 只有在同一尺度上才有「记住过去几段」的含义；若每段末
    把它改写成概率，下一段就从概率尺度重新起步，平滑会退化成「只看本段」。
    ``prob`` 才是选择概率，也是落盘的 ``weight`` 字段。

    ``p_max`` 取 ``max(p_max, 1.5/|pool|)``：钳制的目的是不让便宜算子吃干预算，
    而不是把「自适应是否成立」本身钳掉。3 个算子的修复池在 0.35 上限下
    max/mean 天花板只有 1.05，权重再分化也表达不出来；提升到 0.5 后既保留
    「单个算子最多拿一半」的约束，又让分化可观测。
    """

    def __init__(self, names, rho=0.10, p_min=0.02, p_max=0.35):
        self.names = list(names)
        self.rho = float(rho)
        self.p_min = float(p_min)
        self.p_max = max(float(p_max), 1.5 / max(1, len(self.names)))
        self.weight = {name: 1.0 for name in self.names}
        self.score = {name: 0.0 for name in self.names}
        self.calls = {name: 0 for name in self.names}
        self.sigma1 = {name: 0 for name in self.names}
        self.sigma2 = {name: 0 for name in self.names}
        self.sigma3 = {name: 0 for name in self.names}
        self.sigma_fail = {name: 0 for name in self.names}
        self.trace = {name: [] for name in self.names}
        self.prob = {name: 1.0 / len(self.names) for name in self.names}

    def probabilities(self):
        return dict(self.prob)

    def select(self, rng):
        target = rng.random()
        acc = 0.0
        for name in self.names:                  # 固定名字顺序：抽样只依赖 rng
            acc += self.prob[name]
            if target < acc:
                return name
        return self.names[-1]

    def record(self, name, sigma=0, kind=None):
        self.calls[name] += 1
        self.score[name] += float(sigma)
        if kind == 'new_best':
            self.sigma1[name] += 1
        elif kind == 'improve':
            self.sigma2[name] += 1
        elif kind == 'accepted':
            self.sigma3[name] += 1
        elif kind == 'fail':
            self.sigma_fail[name] += 1

    def segment_end(self):
        """段末更新：平均分 -> 平滑 -> 概率 -> 钳制 -> 归一化。"""
        for name in self.names:
            avg = self.score[name] / max(1, self.calls[name])
            self.weight[name] = ((1.0 - self.rho) * self.weight[name]
                                 + self.rho * avg)
        total = sum(self.weight[n] for n in self.names)
        if total <= 0.0:
            self.prob = {n: 1.0 / len(self.names) for n in self.names}
        else:
            raw = [self.weight[n] / total for n in self.names]
            probs = _project_capped_simplex(raw, self.p_min, self.p_max)
            self.prob = {n: v for n, v in zip(self.names, probs)}
        for n in self.names:
            self.trace[n].append(self.prob[n])
            self.score[n] = 0.0
            self.calls[n] = 0
        return dict(self.prob)


class Cooling:
    """按解码进度几何降温的模拟退火温度，单位是 B = H + 2。

    F 的增量是量化的：单个 U3 变化落在 [−H, +H]，单个 U2 单位 = B，单个 U1
    单位 = A。取 T₀ = 1.5B 时，牺牲一个 U2 单位的概率约 0.51、牺牲 240 个
    U3 tick 的概率约 0.37；T→0.02B≈5 时实际冻结成「只接受 ≤5 tick 的劣化」。
    温度 ≪ 1 会退化成纯爬坡（在退化表示上表现为几千次迭代锁死不动），
    ≫ B 则是随机游走，所以标定必须落在 B 的量级。
    """

    def __init__(self, t0, t_end, budget):
        self.t0 = float(t0)
        self.t_end = float(t_end)
        self.budget = max(1, int(budget))
        self.anchor = 0
        self.reheats = 0

    def temperature(self, decodes):
        span = max(1, self.budget - self.anchor)
        frac = (decodes - self.anchor) / float(span)
        frac = min(1.0, max(0.0, frac))
        if self.t0 <= 0.0:
            return 0.0
        return self.t0 * (self.t_end / self.t0) ** frac

    def reset_progress(self, decodes):
        """重锚冷却起点：剩余预算内按同一几何曲线重新起算。"""
        self.anchor = int(decodes)

    def reheat(self, decodes):
        """停滞再加热（计入次数上限）：等价于重锚但不消耗 rng、不改变轨迹。"""
        self.reset_progress(decodes)
        self.reheats += 1


# --- 初始 incumbent ------------------------------------------------------------

def initial_incumbent(instance, evaluator, rng=None, windows=None, include_spt=False,
                      report=None):
    """静态属性序 × W(n) 的 (π,w) 组合，全部合法者取最优。

    初始解是否合法决定整次运行能否成立，所以起点不能押在一个排序上：把
    「构造式顺序」与「分派窗口」的组合全部枚举，取 replay 合法者中的最优。
    起点因此不依赖单点运气，也不从随机置换起步——随机置换与静态规则相比在
    批次构成上没有任何结构信息可用。

    返回 ``(π, w)``；30 次以内找不到合法组合则返回 ``None``。
    """
    job = {j['id']: j for j in instance['jobs']}
    release = {o['id']: o['release'] for o in instance['orders']}
    ids = [j['id'] for j in instance['jobs']]
    n = len(ids)
    windows = tuple(windows) if windows else windows_for(n)

    def rel(jid):
        return release[job[jid]['order']]

    variants = [
        ('release', sorted(ids, key=lambda j: (rel(j), job[j]['order'], j))),
        ('product', sorted(ids, key=lambda j: (job[j]['product'], rel(j), j))),
        ('mass', sorted(ids, key=lambda j: (-job[j]['mass'], rel(j), j))),
        ('processing', sorted(ids, key=lambda j: (
            min(job[j].get('processing_by_machine', {}).values(), default=0), j))),
        ('due_release', sorted(ids, key=lambda j: (job[j]['order'], rel(j), j))),
    ]
    if include_spt:
        # 构造式 spt+nearest 本身不在 (π,w) 空间内；它在表示内的对应物是
        # 「按最短加工排名的 π + w=n」，于是桶号恒 0、机器侧即 SPT。
        variants.append(('spt', sorted(ids, key=lambda j: (
            min(job[j].get('processing_by_machine', {}).values(), default=0),
            job[j]['product'], j))))

    best = None
    budget = 30
    used = 0
    for label, order in variants:
        for window in windows:
            if used >= budget:
                break
            used += 1
            evaluation = evaluator(order, window)
            if evaluation is None:
                continue
            key = (evaluation.objective, window, label)
            if best is None or key < best[0]:
                best = (key, list(order), window, label)
        if used >= budget:
            break
    if best is not None:
        if report is not None:
            report['label'] = best[3]
            report['objective'] = best[0][0]
        return best[1], best[2]

    # 兜底：对 due 序做相邻交换与整体轮转。仍然只接受 replay 通过的组合。
    base = variants[-1][1]
    for i in range(n):
        for j in range(i + 1, min(n, i + 4)):
            cand = list(base)
            cand[i], cand[j] = cand[j], cand[i]
            for window in windows:
                evaluation = evaluator(cand, window)
                if evaluation is not None:
                    return cand, window
    for shift in range(1, n):
        cand = base[shift:] + base[:shift]
        for window in windows:
            evaluation = evaluator(cand, window)
            if evaluation is not None:
                return cand, window
    return None


def constructive_baseline(instance, stall_limit=50, max_ticks=5000):
    """同协议构造式基线：spt 机器规则 + nearest 车辆规则。

    与 ALNS 用同一实例、同一活跃车队、同一 ``stall_limit``；失败时如实记
    ``valid=False`` 且目标值为 ``None``——记成 0 或 inf 会让「不劣于构造式」
    这条判据失去意义。基线不计入解码预算。
    """
    try:
        sol, _ = sim.run(instance, machine_rule='spt', vehicle_rule='nearest',
                         seed=0, max_ticks=max_ticks, stall_limit=stall_limit)
    except Exception as exc:
        return {'valid': False, 'objective': None,
                'errors': [f'{type(exc).__name__}: {exc}']}
    report = replay_full(instance, sol)
    if not report['valid']:
        return {'valid': False, 'objective': None,
                'errors': list(report['errors'])}
    return {'valid': True, 'objective': scalar_objective(instance, sol),
            'errors': [], 'solution': sol}


# --- 主循环 --------------------------------------------------------------------

def _empty_stats(names):
    return {name: {'name': name, 'calls': 0, 'decodes': 0, 'score': 0.0,
                   'avg_score': 0.0, 'sigma1': 0, 'sigma2': 0, 'sigma3': 0,
                   'sigma_fail': 0,
                   'best_gain': {'dU1': 0, 'dU2': 0, 'dU3': 0},
                   'weight': 0.0, 'weight_trace': []}
            for name in names}


def _bump_gain(stat, gain):
    """记录单次最大分层改进，按 (dU1, dU2, dU3) 字典序取最大。"""
    current = (stat['best_gain']['dU1'], stat['best_gain']['dU2'],
               stat['best_gain']['dU3'])
    if tuple(gain) > current:
        stat['best_gain'] = {'dU1': int(gain[0]), 'dU2': int(gain[1]),
                             'dU3': int(gain[2])}


def run_alns(instance, config=None):
    """跑一次 ALNS，返回 :class:`AlnsResult`（含遥测与算子统计）。"""
    config = config or AlnsConfig()
    started = time.perf_counter()
    ids = [j['id'] for j in instance['jobs']]
    n = len(ids)
    active_names = [d for d in config.destroy_pool if d in DESTROY_OPERATORS]
    repair_names = [r for r in config.repair_pool if r in REPAIR_OPERATORS]
    if not active_names or not repair_names:
        raise ValueError('destroy/repair pool must contain at least one known operator')
    windows = tuple(config.window_set) if config.window_set else windows_for(n)
    windows = tuple(sorted({int(w) for w in windows if 1 <= int(w) <= n})) or (1,)
    seed = config.seed if config.seed is not None else 0
    rng = random.Random(f'{seed}|{n}x{len(instance["vehicles"])}|alns-v2')

    evaluator = Evaluator(instance, config)

    result = AlnsResult(valid=False)
    baseline = constructive_baseline(instance, stall_limit=config.stall_limit,
                                     max_ticks=config.max_ticks)
    result.baseline = baseline

    provenance = {}
    init = initial_incumbent(instance, evaluator, rng=rng, windows=windows,
                             include_spt=config.include_baseline_incumbent,
                             report=provenance)
    if init is None:
        result.stop_reason = 'init_failed'
        result.decodes = evaluator.decodes
        result.invalid_candidates = evaluator.invalid
        result.invalid_reasons = [f'{n}x {reason}'
                                  for reason, n in evaluator.error_counter.most_common(6)]
        result.seconds = round(time.perf_counter() - started, 3)
        result.errors = ['no replay-valid initial solution within 30 tries']
        result.operator_stats = {'destroy': list(_empty_stats(active_names).values()),
                                 'repair': list(_empty_stats(repair_names).values())}
        return result

    best_perm, best_window = init
    best_eval = evaluator(best_perm, best_window)      # 缓存命中，不计解码
    if best_eval is None:                             # 理论上不可达，防御性处理
        result.stop_reason = 'init_failed'
        result.errors = ['initial solution missing from cache']
        return result
    current_perm, current_window = list(best_perm), best_window
    current_eval = best_eval
    result.init_objective = best_eval.objective
    result.start_source = 'alns_window_init'
    # seeded_with_baseline 只表示「起点取自构造式规则在 (π, w) 空间内的对应物」
    # （SPT 排名 + w=n），而不是把构造式解本身塞进 incumbent：后者不是 (π,w)，
    # 会把 order/window 与 objective 脱钩，审计时无法重解码复现。
    result.seeded_with_baseline = bool(
        config.include_baseline_incumbent and provenance.get('label') == 'spt')

    budget = int(config.eval_budget or default_eval_budget(n))
    stall_limit = int(config.stall or default_stall(n))
    t0 = config.t0_factor * (instance['H'] + 2)
    t_end = config.t_end_factor * (instance['H'] + 2)
    cooling = Cooling(t0, t_end, budget)

    destroy_weights = AdaptiveWeights(active_names, rho=config.rho,
                                      p_min=config.p_min, p_max=config.p_max)
    repair_weights = AdaptiveWeights(repair_names, rho=config.rho,
                                      p_min=config.p_min, p_max=config.p_max)
    stats = {'destroy': _empty_stats(active_names),
             'repair': _empty_stats(repair_names)}
    segments = []
    history = [{'iteration': 0, 'decodes': evaluator.decodes,
                'objective': best_eval.objective,
                'current_objective': current_eval.objective,
                'temperature': round(cooling.temperature(evaluator.decodes), 3),
                'seconds': 0.0}]
    stop_reason = None
    no_improve = 0
    iteration = 0
    seg_it0, seg_dec0 = 0, evaluator.decodes
    # 只有在墙钟阀真的截断了本次运行时才失去可复现性：仅"启用"阀门但由
    # 解码预算或 stall 先停的运行，轨迹仍完全由 (seed, 规模) 决定。
    deterministic = True

    while True:
        # 终止判定只发生在迭代边界：任何「剩余预算不足就少插几个位置」的
        # 逻辑都会让 rng 消耗依赖机器速度，固定 seed 就不再可复现。
        if evaluator.decodes >= budget:
            stop_reason = 'eval_budget'
            break
        if iteration >= config.max_iterations:
            stop_reason = 'max_iterations'
            break
        if config.time_budget > 0 and time.perf_counter() - started >= config.time_budget:
            stop_reason = 'time_budget'
            deterministic = False
            break

        iteration += 1
        ctx = _build_ctx(instance, evaluator, config, windows, current_perm)
        state = State(perm=list(current_perm), window=current_window,
                      evaluation=current_eval, reference=list(current_perm),
                      ctx=ctx)

        d_name = destroy_weights.select(rng)
        d0 = evaluator.decodes
        partial, removed = DESTROY_OPERATORS[d_name](state, rng, ctx)
        d_decodes = evaluator.decodes - d0

        cand_window = ctx.next_window if ctx.next_window is not None else current_window
        r_name = repair_weights.select(rng)
        repair_state = State(perm=list(partial), window=cand_window,
                             evaluation=current_eval, reference=list(current_perm),
                             ctx=ctx)
        r0 = evaluator.decodes
        cand_perm = REPAIR_OPERATORS[r_name](repair_state, evaluator, rng, removed)
        cand_eval = evaluator(cand_perm, cand_window)
        r_decodes = evaluator.decodes - r0

        # ---- 评分与接受 ----
        accepted = False
        kind = None
        sigma = 0
        if cand_eval is None:
            kind = 'fail'
            sigma = 0
        else:
            gain = (current_eval.u1 - cand_eval.u1,
                    current_eval.u2 - cand_eval.u2,
                    current_eval.u3 - cand_eval.u3)
            _bump_gain(stats['destroy'][d_name], gain)
            _bump_gain(stats['repair'][r_name], gain)
            delta = cand_eval.objective - current_eval.objective
            if cand_eval.u1 > current_eval.u1:
                accepted = False                      # tier-1 硬闸
            elif cand_eval.u1 < current_eval.u1:
                accepted = True                       # 重大改进：重锚温度
                cooling.reset_progress(evaluator.decodes)
            elif delta <= 0:
                accepted = True
            else:
                temperature = cooling.temperature(evaluator.decodes)
                accepted = (temperature > 0.0
                            and rng.random() < math.exp(-delta / temperature))
            if accepted:
                if cand_eval.objective < best_eval.objective:
                    kind, sigma = 'new_best', config.sigma[0]
                elif delta < 0:
                    kind, sigma = 'improve', config.sigma[1]
                else:
                    kind, sigma = 'accepted', config.sigma[2]
        destroy_weights.record(d_name, sigma, kind)
        repair_weights.record(r_name, sigma, kind)
        stats['destroy'][d_name]['calls'] += 1
        stats['destroy'][d_name]['decodes'] += d_decodes
        stats['destroy'][d_name]['score'] += float(sigma)
        stats['repair'][r_name]['calls'] += 1
        stats['repair'][r_name]['decodes'] += r_decodes
        stats['repair'][r_name]['score'] += float(sigma)

        improved_best = (cand_eval is not None and accepted
                         and cand_eval.objective < best_eval.objective)
        if improved_best:
            current_perm, current_window, current_eval = (
                list(cand_perm), cand_window, cand_eval)
            best_perm, best_window, best_eval = (list(cand_perm), cand_window,
                                                 cand_eval)
            no_improve = 0
        else:
            if accepted:
                current_perm, current_window, current_eval = (
                    list(cand_perm), cand_window, cand_eval)
            no_improve += 1

        # ---- 段末整理权重 ----
        if _segment_closed(n, config.segment, iteration, evaluator.decodes,
                           seg_it0, seg_dec0):
            probs_d = destroy_weights.segment_end()
            probs_r = repair_weights.segment_end()
            segments.append({'segment': len(segments) + 1,
                             'iteration': iteration,
                             'decodes': evaluator.decodes,
                             'destroy': dict(probs_d),
                             'repair': dict(probs_r)})
            for name in active_names:
                stats['destroy'][name]['weight_trace'] = list(
                    destroy_weights.trace[name])
            for name in repair_names:
                stats['repair'][name]['weight_trace'] = list(
                    repair_weights.trace[name])
            seg_it0, seg_dec0 = iteration, evaluator.decodes

        # ---- 收敛判定与再加热 ----
        if no_improve >= stall_limit:
            if cooling.reheats < config.max_reheats:
                cooling.reheat(evaluator.decodes)      # 重锚，剩余预算内重新起算
                no_improve = 0
            else:
                stop_reason = 'stall'
                break

        if (iteration % max(1, config.history_every) == 0):
            history.append({'iteration': iteration, 'decodes': evaluator.decodes,
                            'objective': best_eval.objective,
                            'current_objective': current_eval.objective,
                            'temperature': round(
                                cooling.temperature(evaluator.decodes), 3),
                            'seconds': round(time.perf_counter() - started, 3)})

    # ---- 收尾：算子统计的最终权重与平均分 ----
    probs_d = destroy_weights.probabilities()
    probs_r = repair_weights.probabilities()
    for group, names, weights, probs in (
            ('destroy', active_names, destroy_weights, probs_d),
            ('repair', repair_names, repair_weights, probs_r)):
        for name in names:
            stat = stats[group][name]
            stat['weight'] = probs[name]
            # score 是整段累计的 σ（calls 同口径累计），avg_score 因此是
            # 「每调用平均分」；它跨规模可比，因为 σ 是序数量，不是 F 的差。
            stat['avg_score'] = stat['score'] / max(1, stat['calls'])
            stat['sigma1'] = weights.sigma1[name]
            stat['sigma2'] = weights.sigma2[name]
            stat['sigma3'] = weights.sigma3[name]
            stat['sigma_fail'] = weights.sigma_fail[name]
            if not stat['weight_trace']:
                stat['weight_trace'] = list(weights.trace[name]) or [probs[name]]

    result.valid = True
    result.best_perm = list(best_perm)
    result.best_window = int(best_window)
    result.best_solution = best_eval.solution
    result.best_objective = int(best_eval.objective)
    result.tiers = {'U1': best_eval.u1, 'U2': best_eval.u2, 'U3': best_eval.u3}
    result.iterations = iteration
    result.decodes = evaluator.decodes
    result.invalid_candidates = evaluator.invalid
    result.invalid_reasons = [f'{n}x {reason}'
                              for reason, n in evaluator.error_counter.most_common(6)]
    result.reheats = cooling.reheats
    result.stop_reason = stop_reason or 'max_iterations'
    result.operator_stats = {'destroy': [stats['destroy'][x] for x in active_names],
                             'repair': [stats['repair'][x] for x in repair_names]}
    result.segments = segments
    result.history = history
    result.seconds = round(time.perf_counter() - started, 3)
    result.deterministic = deterministic
    return result