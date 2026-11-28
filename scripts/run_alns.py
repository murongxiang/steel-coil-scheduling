#!/usr/bin/env python3
"""ALNS 命令行入口（薄封装）：参数解析 + 落盘，搜索逻辑全部在 heuristic/alns。

每个 (case, seed) 先按 ``max_feasible_fleet`` / ``with_active_fleet`` 归一车队，
再在归一后的实例上跑一次 ALNS。合法性由 :func:`replays.replay_full` 独立判定，
目标值由 :func:`model.unified.scalar_objective` 给出；两者都不在本脚本里重算。

旧参数保持语义可映射：``--iterations`` -> ALNS 的迭代上限（解预算为主终止，
该值是兜底）、``--ruin`` -> 毁坏规模上界、``--temperature`` -> T₀/B 的倍率
（0 表示用默认 1.5）。
"""
import argparse
import json
import sys
import time

from datetime import datetime
from pathlib import Path

import _bootstrap  # noqa: F401
from steel_coil_scheduling.data.generator import semi_real_instance
from steel_coil_scheduling.heuristic import alns
from steel_coil_scheduling.heuristic.fleet import max_feasible_fleet, with_active_fleet
from steel_coil_scheduling.paths import ARTIFACTS_DIR
from steel_coil_scheduling.verification.replays import replay_full


def repair_priority(instance, base_order, windows=None):
    """兼容旧调用点：为一组静态属性序找一个 replay 合法的 (π, w)。

    ``eval_mcts_alns.py`` 与 ``eval_rl_alns_anytime_expanded.py`` 用它把
    「按属性排好的顺序」变成可解码的起点。契约是返回 ``(order, source)``，
    失败返回 ``(None, 'unrepaired')``；实现交给库里的
    :func:`alns.initial_incumbent`（静态属性序 × W(n)，再用 base_order 的
    相邻交换/轮转兜底），因此不再有第二套起点逻辑。
    """
    evaluator = alns.Evaluator(instance, alns.AlnsConfig(cache_limit=64))
    found = alns.initial_incumbent(instance, evaluator, windows=windows)
    if found is not None:
        return found[0], 'priority_window'
    n = len(base_order)
    for i in range(n):
        for j in range(i + 1, min(n, i + 4)):
            cand = list(base_order)
            cand[i], cand[j] = cand[j], cand[i]
            for window in (windows or alns.windows_for(n)):
                if evaluator(cand, window) is not None:
                    return cand, 'priority_swap'
    for shift in range(1, n):
        cand = list(base_order[shift:]) + list(base_order[:shift])
        for window in (windows or alns.windows_for(n)):
            if evaluator(cand, window) is not None:
                return cand, 'priority_rotate'
    return None, 'unrepaired'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cases", default="6x2,12x4,16x4",
                        help="逗号分隔的 <coils>x<vehicles> 列表")
    parser.add_argument("--seeds", default="9", help="逗号分隔的实例 seed 列表")
    parser.add_argument("--out", default=str(ARTIFACTS_DIR / "rl" / "alns_v2.json"))
    # 旧参数（保留）
    parser.add_argument("--iterations", type=int, default=5000,
                        help="迭代上限（兜底；主终止是 --eval-budget 的解码预算）")
    parser.add_argument("--time-budget", type=float, default=0.0,
                        help="per-(case,seed) 墙钟安全阀（秒）；>0 时该行标记 "
                             "deterministic=false，因为时钟进入了终止判定")
    parser.add_argument("--ruin", type=int, default=3,
                        help="毁坏规模上界（封顶 D1/D2/D3 的 k）")
    parser.add_argument("--temperature", type=float, default=0.0,
                        help="T₀/B 的倍率；0 表示用默认 1.5（T₀=1.5·(H+2)）")
    parser.add_argument("--seed", type=int, default=None,
                        help="ALNS 的 RNG seed；缺省用实例 seed（两者都不读时钟）")
    # 新参数
    parser.add_argument("--eval-budget", type=int, default=0,
                        help="解码预算；0 表示按规模自动（n<=12: 20000，否则 15000）")
    parser.add_argument("--window", default="",
                        help="逗号分隔的窗口集合；缺省用 W(n)={1,2,3,⌈n/2⌉,n}")
    parser.add_argument("--seg", "--segment", dest="segment", type=int, default=0,
                        help="段长：n<=12 为迭代数（默认 100），否则为解码数（默认 2000）")
    parser.add_argument("--rho", type=float, default=0.10, help="权重平滑系数")
    parser.add_argument("--stall", type=int, default=0,
                        help="连续无改进阈值；0 表示 max(250, 4·100)")
    parser.add_argument("--sigma", default="33,9,13",
                        help="分段奖励 σ₁,σ₂,σ₃（新最优/改进现任/被接纳的平台移动）")
    parser.add_argument("--include-baseline-incumbent", action="store_true",
                        help="把构造式 SPT 顺序作为额外初始候选参与选优"
                             "（(π,w) 空间内的对应物是 SPT 排名 + w=n）")
    parser.add_argument("--operators-stats", action="store_true",
                        help="把每个算子的调用数/解码数/平均分/权重打到 stdout")
    parser.add_argument("--telemetry", choices=("full", "minimal"), default="full",
                        help="minimal 不落盘 segments 与 history")
    return parser.parse_args(argv)


def _parse_cases(raw):
    cases = []
    for chunk in raw.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        coils, vehicles = (int(x) for x in chunk.lower().split("x"))
        cases.append((coils, vehicles, chunk))
    return cases


def _parse_ints(raw):
    return [int(x) for x in raw.split(",") if x.strip()]


def _make_config(args, n_coils, seed, sigma):
    windows = tuple(_parse_ints(args.window)) if args.window else ()
    return alns.AlnsConfig(
        eval_budget=args.eval_budget,
        max_iterations=args.iterations,
        stall=args.stall,
        time_budget=args.time_budget,
        seed=seed,
        ruin=args.ruin,
        window_set=windows,
        rho=args.rho,
        segment=args.segment,
        sigma=sigma,
        t0_factor=args.temperature if args.temperature > 0 else 1.5,
        include_baseline_incumbent=args.include_baseline_incumbent,
    )


def _row(instance, case, seed, result, replay, seconds, args):
    """把 AlnsResult 摊成 rows 的一项：旧键保留，新键并列追加。"""
    row = {
        "case": case,
        "seed": seed,
        "valid": bool(result.valid),
        "objective": result.best_objective,
        "tiers": result.tiers,
        "makespan": (result.best_solution or {}).get("makespan"),
        "baseline_objective": result.baseline.get("objective"),
        "baseline_valid": bool(result.baseline.get("valid")),
        "order": list(result.best_perm),
        "window": result.best_window,
        "replay_valid": bool(replay.get("valid")),
        "replay_errors": list(replay.get("errors") or []),
        "iterations": result.iterations,
        "decodes": result.decodes,
        "invalid_candidates": result.invalid_candidates,
        "reheats": result.reheats,
        "stop_reason": result.stop_reason,
        "seeded_with_baseline": bool(result.seeded_with_baseline),
        "seconds": round(seconds, 3),
        "deterministic": bool(result.deterministic),
        "start_source": result.start_source,
        "init_objective": result.init_objective,
        "operators": result.operator_stats,
        "segments": result.segments if args.telemetry == "full" else [],
        "history": result.history if args.telemetry == "full" else [],
    }
    if not result.valid:
        row["errors"] = list(result.errors) or ["no replay-valid initial solution"]
    return row


def run_case(instance, case, seed, args, sigma):
    config = _make_config(args, len(instance["jobs"]), seed, sigma)
    started = time.perf_counter()
    result = alns.run_alns(instance, config)
    seconds = time.perf_counter() - started
    if result.best_solution is None:
        replay = {"valid": False, "errors": ["no solution produced"]}
    else:
        replay = replay_full(instance, result.best_solution)
    return _row(instance, case, seed, result, replay, seconds, args)


def main(argv=None):
    args = parse_args(argv)
    sigma = tuple(_parse_ints(args.sigma))
    if len(sigma) != 3:
        raise SystemExit("--sigma must be three comma-separated integers")
    cases = _parse_cases(args.cases)
    seeds = _parse_ints(args.seeds)
    rows = []
    for seed in seeds:
        for coils, vehicles, case in cases:
            instance = semi_real_instance(seed=seed, n_coils=coils, n_vehicles=vehicles)
            active = max_feasible_fleet(instance)
            if len(active) < len(instance["vehicles"]):
                instance = with_active_fleet(instance, active)
            row = run_case(instance, case, seed, args, sigma)
            rows.append(row)
            print(json.dumps({k: row[k] for k in ("case", "seed", "valid", "objective",
                                                  "baseline_objective", "iterations",
                                                  "decodes", "stop_reason", "seconds")},
                             ensure_ascii=False), flush=True)
            if args.operators_stats:
                for group in ("destroy", "repair"):
                    for stat in row["operators"].get(group, []):
                        print(f"  {group:7s} {stat['name']:10s} calls={stat['calls']:5d} "
                              f"dec={stat['decodes']:6d} avg={stat['avg_score']:.2f} "
                              f"w={stat['weight']:.3f} trace={[round(x, 3) for x in stat['weight_trace']]}",
                              flush=True)

    # 元数据必须写实际生效的上限，而不是名义参数：AdaptiveWeights 会把
    # p_max 抬到 max(p_max, 1.5/|pool|)，3 算子修复池因此是 0.5 而非 0.35。
    p_max_repair = max(0.35, 1.5 / 3.0)
    p_max_destroy = max(0.35, 1.5 / 5.0)
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "params": {
            "cases": args.cases,
            "seeds": args.seeds,
            "eval_budget": args.eval_budget,
            "max_iterations": args.iterations,
            "stall": args.stall,
            "rho": args.rho,
            "segment": args.segment,
            "sigma": list(sigma),
            "p_min": 0.02,
            "p_max_repair": p_max_repair,
            "p_max_destroy": p_max_destroy,
            "ruin": args.ruin,
            "destroy_pool": ["random", "expensive", "shaw", "block", "window"],
            "repair_pool": ["greedy", "regret2", "random"],
            "window_set": _parse_ints(args.window) if args.window else "W(n)",
            "temperature": {"t0_factor": args.temperature if args.temperature > 0 else 1.5,
                            "t_end_factor": 0.02},
            "seed": args.seed,
            "include_baseline_incumbent": args.include_baseline_incumbent,
            "time_budget": args.time_budget,
            "telemetry": args.telemetry,
            "algorithm": "alns-v2",
            "solution_representation": "(pi, window) decoded by sim.run(alns_window)",
            "termination": "decode budget (n<=12: 20000, else 15000) > iterations "
                           "(5000) > stall (max(250,400), 2 reheats)",
            "determinism": "single rng seeded by (seed|n x m|alns-v2); clock only "
                           "in seconds/history unless --time-budget > 0",
        },
        "rows": rows,
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(f"saved {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())