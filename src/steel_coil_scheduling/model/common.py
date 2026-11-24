"""模型层公共脚手架：统一的 CP-SAT 求解样板。

各模型类（机器阶段、源匹配、装载分批、冲突区、停车、总耦合）共享同一套求解器
参数，收敛到此一处，避免六份重复的 solve()。
"""
from ortools.sat.python import cp_model


def solve(cp, limit=5.0, seed=0, workers=1):
    """统一求解样板：时间上限、线程数、固定随机种子，返回 (状态, 求解器)。

    返回的 ``status`` 是原始枚举（cp_model.OPTIMAL / FEASIBLE / ...），调用方自行
    用 ``solver.StatusName(status)`` 取名并决定是否提取解。

    ``workers`` 是并行搜索线程数；>1 时各 worker 采用不同搜索策略、收敛可行解更快，
    但解在多次运行间不再逐位确定（线程调度差异），适合按次归档的演示运行，而非
    可复现断言。
    """
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = limit
    solver.parameters.num_search_workers = workers
    solver.parameters.random_seed = seed
    status = solver.Solve(cp)
    return status, solver
