"""ALNS 的表示等价性、合法性与确定性验收。

三条都是「表示/搜索能否成立」的前提，而不是性能回归：

* 窗口解码在 ``w=1`` 时必须与旧的纯名次规则逐位相同，否则新规则会悄悄改变
  既有脚本的语义；
* 每个落盘解都必须能过 :func:`replays.replay_full`，且目标值与 tier 分解自洽；
* 固定 seed 的两次运行必须给出同一决策轨迹（墙钟只进 ``seconds``）。
"""
import random

from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic import alns, sim
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.model.unified import lexical_scalar, scalar_objective
from steel_coil_scheduling.verification.replays import replay_full


def _instance(coils, vehicles, seed):
    instance = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=vehicles)
    active = max_feasible_fleet(instance)
    if len(active) < len(instance["vehicles"]):
        instance = with_active_fleet(instance, active)
    return instance


def test_window_decoder_reduces_to_priority_rule():
    """decode(π, w=1, alns_window) 与 decode(π, alns_priority) 逐位相同。

    名次在完整置换上唯一，w=1 时桶号即名次，机器侧与车辆侧的后续分量都不
    参与比较，所以两条规则选出的车次、加工区间与包装区间必须完全一致。
    """
    instance = _instance(6, 2, 0)
    jobs = [j["id"] for j in instance["jobs"]]
    rng = random.Random("alns-window-equivalence")
    compared = 0
    for _ in range(60):
        order = list(jobs)
        rng.shuffle(order)
        priority = {jid: i for i, jid in enumerate(order)}
        try:
            old, _ = sim.run(instance, machine_rule="alns_priority",
                             vehicle_rule="alns_priority",
                             job_priority=priority, stall_limit=50)
        except RuntimeError:
            continue
        new, _ = sim.run(instance, machine_rule="alns_window",
                         vehicle_rule="alns_window", job_priority=priority,
                         priority_window=1, stall_limit=50)
        assert old["trips"] == new["trips"]
        for jid in jobs:
            assert old["jobs"][jid]["processing"] == new["jobs"][jid]["processing"]
            assert old["jobs"][jid]["packaging"] == new["jobs"][jid]["packaging"]
            assert old["jobs"][jid]["trip"] == new["jobs"][jid]["trip"]
        assert scalar_objective(instance, old) == scalar_objective(instance, new)
        compared += 1
    assert compared >= 50


def test_alns_solution_satisfies_replay_and_scalarization():
    instance = _instance(6, 2, 5)
    config = alns.AlnsConfig(eval_budget=400, max_iterations=60, seed=5)
    result = alns.run_alns(instance, config)

    assert result.valid
    assert result.best_solution is not None
    report = replay_full(instance, result.best_solution)
    assert report["valid"], report["errors"]

    objective = scalar_objective(instance, result.best_solution)
    assert objective == result.best_objective
    B, A = lexical_scalar(instance)
    tiers = result.tiers
    assert objective == A * tiers["U1"] + B * tiers["U2"] + tiers["U3"]
    assert tiers["U3"] < B

    # order 与 window 必须能被独立重解码成同一个目标值（防缓存串味）。
    priority = {jid: i for i, jid in enumerate(result.best_perm)}
    sol, _ = sim.run(instance, machine_rule="alns_window",
                     vehicle_rule="alns_window", job_priority=priority,
                     priority_window=result.best_window, stall_limit=50)
    assert scalar_objective(instance, sol) == result.best_objective
    assert replay_full(instance, sol)["valid"]
    assert result.stop_reason in {"eval_budget", "max_iterations", "stall",
                                  "time_budget"}


def test_alns_is_deterministic_for_fixed_seed():
    instance = _instance(6, 2, 3)
    config = alns.AlnsConfig(eval_budget=300, max_iterations=50, seed=3)
    first = alns.run_alns(instance, config)
    second = alns.run_alns(instance, config)

    assert first.best_objective == second.best_objective
    assert first.best_perm == second.best_perm
    assert first.best_window == second.best_window
    assert first.iterations == second.iterations
    assert first.decodes == second.decodes
    for group in ("destroy", "repair"):
        left = [(s["name"], s["calls"], s["decodes"], s["score"])
                for s in first.operator_stats[group]]
        right = [(s["name"], s["calls"], s["decodes"], s["score"])
                 for s in second.operator_stats[group]]
        assert left == right
    assert first.deterministic and second.deterministic