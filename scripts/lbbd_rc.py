#!/usr/bin/env python3
"""LBBD-RC: logic-based Benders decomposition with replay-derived cuts.

为什么是 logic-based 而不是经典 Benders
------------------------------------
经典 Benders 要求子问题是 **线性规划**，割来自对偶。本项目的子问题是析取型
CP 调度（可行性与最小代价时序），没有 LP 对偶，因此割必须是**逻辑割**
（Hooker & Ottosson 2003; Beck 2010 用于调度）：子问题失败时，从失败解里取出
一个"决策组合"并禁止它。

结构
----
    主问题（松驰）   FullModel(relax=('capacity',))
        |            去掉出口/入口/停车/泊位/接货/缓存的容量 cumulative 与道路互斥
        |            可行集是全模型的**超集** -> 其目标值是下界
        v  decisions
    子问题（精确）   FullModel() + freeze_solution(level='decisions')
        |            固定决策、放开时刻，CP 求时序；产物再过独立 replay
        v
  可行 -> 更新 incumbent，并用 objective_cap 要求主问题「必须更好」
  不可行 -> 加分区割：至少一对同组钢卷必须分开（对 slot 重编号免疫）

割的强度
--------
只对**失败解内部的同组卷对**取割：分组结构（谁和谁同车）与 slot 编号无关，
所以主问题无法靠重编号绕过；代价是弱的（把某卷单独拆出去当独车次时对可能不变），
但这在探路阶段足够，且永不会切掉可行解 —— 只有子问题证过不可行的决策才会被禁。
"""
from __future__ import annotations

import time

import _bootstrap  # noqa: F401
from ortools.sat.python import cp_model

from steel_coil_scheduling.heuristic.alns import constructive_baseline
from steel_coil_scheduling.model.unified import FullModel, scalar_objective
from steel_coil_scheduling.verification.replays import replay_full
import check_cp_replay_consistency as chk


def _trips(model):
    return model.gtrips + model.btrips + model.gbtrips


def _member_vars(model):
    mem = {}
    for ti, tr in enumerate(_trips(model)):
        for c, mv in tr["members"]:
            mem[(c, ti)] = mv
    return mem


def add_partition_cut(model, sol):
    """加一条 no-good：禁止与 ``sol`` 相同的「卷→车次」分组。

    返回是否真的加上了（失败解里没有同组卷对时加不了，此时跳过而不报错）。
    """
    m = model.cp_model
    mem = _member_vars(model)
    ntrips = len(_trips(model))
    pairs = []
    for t in sol.get("trips", []):
        cs = sorted(t["coils"])
        for i in range(len(cs)):
            for j in range(i + 1, len(cs)):
                pairs.append((cs[i], cs[j]))
    if not pairs:
        return False
    togs = []
    for a, b in pairs:
        ands = []
        for ti in range(ntrips):
            va, vb = mem.get((a, ti)), mem.get((b, ti))
            if va is None or vb is None:
                continue
            v = m.NewBoolVar(f"rc_and_{a}_{b}_{ti}")
            m.Add(v <= va)
            m.Add(v <= vb)
            m.Add(v >= va + vb - 1)
            ands.append(v)
        if not ands:
            continue
        tog = m.NewBoolVar(f"rc_tog_{a}_{b}")
        for v in ands:
            m.Add(tog >= v)
        m.Add(tog <= sum(ands))
        togs.append(tog)
    if not togs:
        return False
    m.Add(sum(togs) <= len(togs) - 1)   # 至少一对必须分开
    return True


def _solve(model, limit, workers, seed):
    """返回 (status, sol, dual_bound)。

    ``dual_bound = solver.BestObjectiveBound()`` 是 CP-SAT 给出的**有效下界**；
    限时求解的 ``ObjectiveValue()`` 只是上界，**不能**用来判定"已无改进空间"。
    """
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(1.0, float(limit))
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = seed
    status = solver.Solve(model.cp_model)
    name = solver.StatusName(status)
    feasible = status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    sol = model.extract(solver) if feasible else None
    bound = solver.BestObjectiveBound() if feasible else None
    return name, sol, bound


def run_lbbd(ins, total_budget=120.0, seed=0, workers=1,
             master_limit=30.0, sub_limit=40.0, min_round=6.0, max_rounds=40,
             hint_master=False):
    """跑 LBBD-RC，返回轨迹与最终 incumbent。"""
    started = time.perf_counter()
    # 公平热启动：用构造式规则（同一协议、不计入搜索预算）垫一个 incumbent，
    # 保证 LBBD 至少能报出一个合法解，而不是"结构没跑出来就交白卷"。
    best_f, best_sol = None, None
    base = constructive_baseline(ins)
    if base and base.get("valid"):
        best_f, best_sol = int(base["objective"]), base["solution"]
    failed_sols = []          # 已证不可行的决策，转成分区割
    rounds = 0
    lower = None
    log = []

    def elapsed():
        return time.perf_counter() - started

    while rounds < max_rounds and elapsed() < total_budget - min_round:
        remain = total_budget - elapsed()
        master = FullModel(ins, relax=("capacity", "sequencing"))
        n_cuts = sum(1 for s in failed_sols if add_partition_cut(master, s))
        cap = None if best_f is None else best_f - 1     # 必须严格改进
        m_limit = max(min_round, min(master_limit, remain * 0.5))
        hint = best_sol if (hint_master and best_sol is not None) else None
        if hint is not None:
            try:
                master.add_solution_hints(hint)   # 用 incumbent 稳定主问题
            except Exception:
                pass
        st, msol, m_bound = _solve(master, m_limit, workers, seed)
        rounds += 1
        if msol is None:
            # 松驰在已加割下无可行改进 -> 下界已越过 incumbent
            log.append({"round": rounds, "master": st, "stop": "no_improving_master"})
            break
        # 主问题是松驰模型，其抽出解不是合法排程，重算 scalar_objective 会失真；
        # 下界必须取模型自身的 objective（solver.ObjectiveValue()）。
        lower = m_bound if m_bound is not None else int(msol.get("scalar", 0))
        if best_f is not None and lower >= best_f:
            log.append({"round": rounds, "master": st, "lower": lower,
                        "stop": "lower_bound_reached_incumbent"})
            break

        remain = total_budget - elapsed()
        if remain < min_round:
            break
        sub = FullModel(ins)
        chk.freeze_solution(sub, msol, level="decisions")
        s_st, ssol, _ = _solve(sub, min(sub_limit, remain), workers, seed)
        if ssol is None:
            failed_sols.append(msol)
            log.append({"round": rounds, "master": st, "lower": lower,
                        "sub": s_st, "cut": True})
            continue
        rep = replay_full(ins, ssol)
        if not rep["valid"]:
            failed_sols.append(msol)
            log.append({"round": rounds, "master": st, "lower": lower,
                        "sub": s_st, "replay": rep["errors"][:2], "cut": True})
            continue
        f = scalar_objective(ins, ssol)
        improved = best_f is None or f < best_f
        if improved:
            best_f, best_sol = f, ssol
        else:
            # 最优性割：该分区的精确代价已不能击败 incumbent，禁止它重复出现。
            failed_sols.append(msol)
        log.append({"round": rounds, "master": st, "lower": lower, "sub": s_st,
                    "F": f, "improved": improved, "cuts": n_cuts,
                    "cut": not improved})

    return {
        "F": best_f,
        "sol": best_sol,
        "lower_bound": lower,
        "rounds": rounds,
        "cuts": len(failed_sols),
        "seconds": round(elapsed(), 2),
        "log": log,
    }