# 构造式启发式（heuristic）状态与死锁修复记录

日期：2026-11-16。范围：`src/steel_coil_scheduling/heuristic/`、`scripts/run_heuristic.py`、`tests/test_heuristic.py`。

## 为什么之前“跑三天没跑出来”

不是求解器算得慢，而是事件循环进入**活锁**：某一 tick 后没有任何合法车辆动作，主循环只能逐 tick 推进，直到 `max_ticks` 才报错。每推进一个 tick 都要重建道路占用、泊位/停车区间，CPU 一直忙但时间轴空转，所以进程看起来永远不结束。

已确认的具体互锁：

1. `_dock_ok` 把候选车辆自己的“终端停车到 U”与它即将执行的下一腿同时计数，同一辆车被算两次；P 停车容量为 3 时，几辆空闲车互相占位，谁也发不出车。
2. 其他空闲车辆一律被假设“永久停在终点到 U”，导致所有车互相堵死。构造阶段尚未确定的后续车次不能提前当成终态。
3. `_schedule_trip` 在候选装载最终失败前就登记了空车腿；失败尝试留下“幽灵道路占用”，后续所有候选在 hub 上永久冲突。
4. 加工采用最早开工，多个卷在出口容量已满时同时完工，出口历史峰值瞬时超标；事后预移无法改写历史区间。
5. `_dock_ok` 跳过“还没有任何车次”的车辆，但这些车之后的第一腿会补上 `[0, 首装)` 的初始停车区间，使此前的分派事后变成停车超容。

## 修复内容

- `_dock_ok`：不再把候选车自己的终态停车重复计数；不再把其他空闲车当作永久终态；对从外地驶入、且目标节点仍有未分派初始车辆的情况做拦截。
- `_schedule_trip`：空车腿只在整条装载腿成功后提交，失败尝试不再污染道路台账。
- 新增 `_retime_processing_jit`：车辆时刻确定后，在保持机器顺序、换型、维护与释放约束的前提下把加工尽量后移，消除出口驻留的人为峰值。
- 新增 `scripts/run_heuristic.py`：一次运行完成构造、`replay_full` 校验、时间戳目录落盘与甘特图渲染。
- 新增 `tests/test_heuristic.py`：把 12 卷 × 4/6 车的 6 组验收固定为回归测试。
- 新增无进展看门狗：连续 `stall_limit` 次循环没有任何订单/车次/加工/包装状态变化即抛 `RuntimeError`，不再靠 `max_ticks` 长时间空转。
- 新增 `heuristic/fleet.py`：按初始节点停车容量选择最大可行活跃车队；`run_heuristic.py` 先跑完整车队，失败后才降级重跑，并显式写入 `requested/active/idle/fallback_reason`。
- 新增 `heuristic/runner.py`：把“尝试完整车队 → 失败降级 → 选第一个 valid 解”封成统一入口，单次脚本和批量验收共用。
- 新增 `scripts/run_heuristic_suite.py`：一次跑完 6 组验收（加 `--include-stress` 时含 seed 4/7/8），输出 `artifacts/reports/heuristic_acceptance.json` 与 `.md`。

## 当前验收结果（12 卷，seed 0/1/2）

| seed | vehicles | replay valid | makespan (tick) | 仿真耗时 |
|---:|---:|:---:|---:|---:|
| 0 | 4 | True | 94 | < 0.01 s |
| 0 | 6 | True | 94 | < 0.06 s |
| 1 | 4 | True | 90 | < 0.01 s |
| 1 | 6 | True | 90 | < 0.05 s |
| 2 | 4 | True | 108 | < 0.02 s |
| 2 | 6 | True | 82 | < 0.11 s |

初始停车超容的额外压力实例会自动降级：

| seed | 请求车辆 | 活跃车辆 | replay valid | makespan |
|---:|---:|---:|:---:|---:|
| 4 | 6 | 5 | True | 89 |
| 7 | 6 | 5 | True | 82 |
| 8 | 6 | 4 | True | 69 |

`pytest -q`：23 passed。仿真本体均远低于 0.2 秒验收线；9 组合成验收的最大
仿真耗时为 0.106 秒。失败尝试的看门狗在 2.5–4.3 秒内触发，不再出现数小时或
数天的空转。

复现：

```bash
export PYTHONPATH=src
python3 scripts/run_heuristic.py --seed 0 --vehicles 4
python3 scripts/run_heuristic.py --seed 8 --vehicles 6   # 自动降级并记录原因
python3 scripts/run_heuristic_suite.py --include-stress  # 汇总 6+3 组
pytest -q
```

## 车队语义

`--vehicles 6` 表示**最多 6 辆可用**，不表示 6 辆必须全部投入。实例生成器仍允许
初始位置数量超过 G/B 停车容量；当完整车队无法闭环时，运行脚本按
`max_load` 降序保留每个初始节点不超过容量的车辆，并在 `meta.json` 中记录
`active_vehicles`、`idle_vehicles` 和 `fallback_reason`。这不是静默少车：
所有降级都可在产物中审计。

若论文要求“6 辆全部投入使用”，则必须先修 `data/generator.py` 的初始停车
约束并重新生成基准；当前采用的“最多 6 辆、允许闲置”与 `replay_full`
忽略未使用车辆的语义一致。

## 产物位置

每次运行写入 `artifacts/runs/heuristic_<时间戳>/`：`instance.json`、`solution.json`、`replay.json`、`meta.json`、`gantt.png/pdf`。`instance.json` 是实际参与求解的活跃车队实例。

## 产物位置

每次运行写入 `artifacts/runs/heuristic_<时间戳>/`：`instance.json`、`solution.json`、`replay.json`、`meta.json`、`gantt.png/pdf`。