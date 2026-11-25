# Steel-Coil Scheduling Reference Implementation
# 钢卷生产—包装协同调度：参考实现

This project separates the **reference model**, **verification harness**, **synthetic data contract**, and **run artifacts**.

本项目把四样东西**严格分开**，互不混用：

| 英文 | 中文 | 作用 |
|---|---|---|
| reference model | 参考模型 | `model/` 里的 CP 模型，是"我们宣称的约束" |
| verification harness | 独立核验器 | `verification/` 里的 replay，**不复用**任何 CP 约束，专门用来拒绝违反者 |
| synthetic data contract | 合成数据契约 | `data_contract/` 定义的字段口径与生成器 |
| run artifacts | 运行产物 | `artifacts/` 下的 JSON、报告、甘特图 |

核心原则：**模型说能行不算数，独立核验器放行才算数。**

## Layout / 目录结构

```text
src/steel_coil_scheduling/
  data_contract/     full-schema schema and synthetic instances ｜ 全字段 schema 与合成实例
  model/             CP models: full_cp, unified, unified_batch, unified_full ｜ CP 模型族
  verification/      independent verifier, negative controls, ledger audit ｜ 独立核验、负控制、账本审计
  objective/         causal U3 attribution ｜ U3（车辆等待+阻塞+运输成本）的因果归因
  catalog/           loading catalog and equivalence checks ｜ 二维装载目录与等价性检查
  experiments/       exact benchmarks, scale run, online contract, algorithm gate ｜ 精确基准、规模实验、在线契约、算法闸门
  legacy/            preserved old pilot code and audit contracts ｜ 保留的早期代码
scripts/             runnable entry points ｜ 可运行的命令行入口
data/synthetic/      generated full-schema instances ｜ 生成的合成实例
artifacts/           verification JSON, reports, run outputs ｜ 核验结果、报告、运行产物
docs/                model spec, derivation, closure scope, reports, reviews ｜ 模型规格、推导、闭合范围、报告、审稿
legacy/              preserved old experiments/results ｜ 保留的旧实验与结果
configs/             reserved for future instance/config files ｜ 预留：实例与配置
tests/               smoke tests ｜ 冒烟测试
```

> 注意：`artifacts/rl/` 与 `legacy/experiments/` 体积过大（合计约 118 MB），已从版本库移除，**只在本地保留**。

## Quick start / 快速上手

```bash
python3 -m pip install -r requirements.txt
export PYTHONPATH=$PWD/src

python3 scripts/run_unified.py       # unified model + replay gate ｜ 统一模型 + 回放闸门
python3 scripts/run_verification.py  # certificates, negative controls, ledger audit ｜ 证书/负控制/账本审计
python3 scripts/run_scale.py 12 4 120   # 12 卷 4 车，预算 120 秒
python3 scripts/run_scale_sweep.py --budget 120   # 规模扫描
python3 scripts/run_heuristic.py --seed 0 --vehicles 4   # 构造式启发式
```

**中文本地环境注意**：本机系统 `python3` 是 3.9，`ortools` 只装在 `.venv` 里，所以要跑求解请用
`.venv/bin/python`；下面的 `python3` 命令一律理解为 `.venv/bin/python`。

The constructive heuristic (12-coil, 4/6-vehicle acceptance cases) is documented
in [docs/HEURISTIC_STATUS.md](docs/HEURISTIC_STATUS.md). It runs in well under
0.2 s per feasible instance and passes `replay_full`; artifacts and the Gantt
chart are written to a timestamped `artifacts/runs/heuristic_*/` directory.

构造式启发式（12 卷、4/6 车的验收用例）详见 [docs/HEURISTIC_STATUS.md](docs/HEURISTIC_STATUS.md)。
单个可行实例远小于 0.2 秒，产出的解一律过 `replay_full`；产物和甘特图落到带时间戳的
`artifacts/runs/heuristic_*/` 目录，不会覆盖上一次的结果。

`--vehicles N` means "at most N available". If the initial fleet exceeds G/B
parking capacity, the runner first tries the full fleet, then retries with the
largest feasible active fleet and records `requested/active/idle` plus
`fallback_reason` in `meta.json`. Use `--no-fallback` to disable that retry and
`--stall-limit` to tune the fail-fast watchdog.

`--vehicles N` 的含义是"**最多** N 辆可用"。如果初始车队超过 G/B 终端的停车容量，
runner 会先用完整车队跑一遍，失败后再用"最大可行活跃车队"重跑，并把 `requested/active/idle`
和 `fallback_reason` 写进 `meta.json`——**降级是显式记录的，不是悄悄少派车**。
`--no-fallback` 关掉这次重试，`--stall-limit` 调快死锁看门狗的触发阈值。

Run the fixed acceptance matrix (add `--include-stress` for seed 4/7/8):

```bash
python3 scripts/run_heuristic_suite.py --include-stress
```

跑固定的验收矩阵（加 `--include-stress` 会把 seed 4/7/8 三组压力实例一起跑）。

Output: `artifacts/reports/heuristic_acceptance.json` and `.md`.

Optional scale-search controls: `--warm-start`, `--incumbent` (objective cut plus
solution hints from a replay-valid heuristic solution), and `--trip-cap`
(restricted search; mark the result restricted). `--symmetry` is an experimental
trip-symmetry switch and is off by default because it degraded the 12×4 search.

规模搜索的可选开关：`--warm-start` 热启动；`--incumbent` 把一条 replay 合法的启发式解
当目标上界 + 解提示喂给 CP；`--trip-cap` 限制搜索（结果必须标注为 restricted）。
`--symmetry` 是实验性的车次对称性开关，**默认关闭**——实测它会拖慢 12×4 的搜索。

## DRL MVP

Install the optional RL dependencies and run the environment/training pipeline:

安装可选的强化学习依赖并跑环境/训练管线（**注意：DRL 这一线按审稿意见本轮不做**，命令保留备查）：

```bash
python3 -m pip install -r requirements-rl.txt
python3 scripts/run_rl_smoke.py
python3 scripts/train_rl_bc.py --epochs 40
python3 scripts/train_rl_ppo.py --iterations 30
python3 scripts/evaluate_rl.py
python3 scripts/train_rl_graph_bc.py
python3 scripts/train_rl_graph_ppo.py --iterations 8 --valid-only \
  --anchor-coef 0.2 --lr 1e-4 --out artifacts/rl/ppo_model_graph_anchor.pt
python3 scripts/run_rl_gates.py --graph-model artifacts/rl/ppo_model_graph_anchor.pt
python3 scripts/run_rl_baselines.py
python3 scripts/run_rl_stats.py
python3 scripts/run_cp_action_labels.py --state-policy cp --future-shifts
python3 scripts/train_rl_cp_bc.py
python3 scripts/train_rl_dqn.py --episodes 50
python3 scripts/run_rl_ablation.py
python3 scripts/run_alns.py --cases 6x2,12x4,16x4 --seeds 9 --iterations 4
python3 scripts/train_rl_alns_ruin.py --epochs 2 --iterations 4
python3 scripts/train_rl_alns_ruin.py --eval-only --load artifacts/rl/alns_ruin_policy_v2.pt --val-seeds 12,13,14,15
python3 scripts/train_rl_alns_ruin.py --eval-only --load artifacts/rl/alns_ruin_policy_v2.pt --val-seeds 9,10,11,12,13,14,15,17,18 --hybrid
python3 scripts/train_rl_alns_ruin_bc.py --cases 6x2,12x4 --seeds 0..15 --candidates 6
python3 scripts/train_rl_alns_ruin_rank.py --cases 6x2,12x4 --seeds 0..9 --candidates 6
python3 scripts/train_rl_alns_pair.py --cases 6x2,12x4 --seeds 0..9 --candidates 6
python3 scripts/eval_rl_alns_pair.py
python3 scripts/eval_rl_alns_ensemble.py
python3 scripts/train_rl_alns_operator.py --epochs 30 --iterations 4
python3 scripts/eval_rl_alns_anytime.py --cases 6x2,12x4
python3 scripts/eval_rl_alns_anytime.py --cases 16x4 --seeds 9,10,11,12,13,15,17,18 --out artifacts/rl/alns_anytime_16x4.json
python3 scripts/eval_rl_alns_anytime_expanded.py
python3 scripts/eval_rl_alns_lookahead.py
python3 scripts/eval_alns_oracle.py --cases 12x4 --seeds 10,11 --iterations 2
# strict capacity masking is in rl/env.py; retrain PPO with filtered actions
python3 scripts/train_rl_graph_alns_bc.py --epochs 60 --out artifacts/rl/bc_model_graph_alns_filtered.pt
python3 scripts/eval_rl_graph_bestofn.py --samples 32
python3 scripts/eval_rl_graph_bestofn.py --cases 16x4,20x4 --samples 256 --seeds 6,7
python3 scripts/eval_beam_alns.py --cases 16x4 --seeds 6,7,20 --beam 4 --k 4 --iterations 4
python3 scripts/eval_mcts_alns.py --cases 16x4 --seeds 0,1,2,3,4,5,6,7,8,9,20 --simulations 96 --roots 4
python3 scripts/train_rl_graph_alns_bc.py
python3 scripts/train_rl_graph_ppo.py --init artifacts/rl/bc_model_graph_alns.pt --cases 6x2,12x4,16x4,20x4 --train-seeds 0,1,2,3,4,5 --val-seeds 6,7,20 --iterations 30 --episodes-per-iter 8 --valid-only
python3 scripts/train_rl_graph_ppo.py --init artifacts/rl/bc_model_graph_alns.pt --cases 6x2,12x4,16x4,20x4 --train-seeds 0,1,2,3,4,5 --val-seeds 6,7,20 --iterations 30 --episodes-per-iter 8 --valid-only --reward-mode terminal_objective --reward-scale 1000 --invalid-penalty 100000
python3 scripts/train_rl_alns_ruin.py --eval-only --load artifacts/rl/alns_ruin_bc_v2.pt --val-seeds 10,11,12,13,14,15,17,18 --greedy --hybrid
python3 scripts/run_alns.py --cases 16x4 --seeds 11,14,15 --iterations 15 --ruin 3 --temperature 3000
```

Status, action/feature dimensions, BC/PPO results and known limits are in
[docs/RL_STATUS.md](docs/RL_STATUS.md). The environment wraps the heuristic
discrete-event simulator; every returned schedule is still checked by
`replay_full`, with an explicit heuristic fallback for invalid raw policies.

状态、动作/特征维度、BC/PPO 结果与已知局限见 [docs/RL_STATUS.md](docs/RL_STATUS.md)。
RL 环境只是包了一层启发式的离散事件仿真器；**策略吐出来的每一张排程仍然要过 `replay_full`**，
原始策略给出非法解时显式回退到启发式——不会因为"是 RL 出的"就免检。

Or directly:

或者直接按模块跑：

```bash
PYTHONPATH=src python3 -m steel_coil_scheduling.model.unified_full
PYTHONPATH=src python3 -m steel_coil_scheduling.verification.negcontrols
PYTHONPATH=src python3 -m steel_coil_scheduling.verification.ledger_audit
```

## Scope

The declared finite class X is defined in [docs/CLOSURE_SCOPE.md](docs/CLOSURE_SCOPE.md): integer time, finite templates, finite loading catalog, single shared hub topology, synthetic full-schema instances. This is a model-closure artifact, not a real-factory deployment or performance claim.

## 范围（Scope）

我们宣称成立的有限类 X 定义在 [docs/CLOSURE_SCOPE.md](docs/CLOSURE_SCOPE.md)：整数时间刻度、
有限运动模板集、有限二维装载目录、单一共享枢纽拓扑、全字段合成实例。

**这句话很重要，别被误读**：这是一个"模型闭合"的产物，**不是真实工厂部署，也不是性能结论**。
超出 X 的部分（多车道、真实数据、40×6 求解）我们不给任何承诺。

Current verified status and the remaining experiment route are tracked in
[docs/CURRENT_ROUTE.md](docs/CURRENT_ROUTE.md).

当前已验证到哪一步、还剩哪些实验要走，见 [docs/CURRENT_ROUTE.md](docs/CURRENT_ROUTE.md)。

The old third/fourth-round experiments and results are preserved under `legacy/` and are not part of the closure claim.

第三、四轮的旧实验和结果保留在 `legacy/` 下，**不计入闭合声明**——这是有意的隔离。

## Current verification note

Small/closure checks pass after the refactor. The 12×4 throughput run was
rechecked on 2026-11-16: `FEASIBLE`, `replay_valid=true`, `all_pass=true`
(see `docs/POST_REFACTOR_STATUS.md`). The 40×6 run remains a search-budget
boundary, not a solved/optimal claim.

## 当前核验状态

重构后小规模/闭合检查全通过。12×4 吞吐实验在 2026-11-16 复查：`FEASIBLE`、
`replay_valid=true`、`all_pass=true`（见 `docs/POST_REFACTOR_STATUS.md`）。
40×6 仍然只是**搜索预算的边界记录**，不是"解出来了"也不是"最优"。

## Gantt chart

甘特图：

```bash
python3 scripts/run_gantt.py 6 2 30       # generate + solve + render ｜ 生成 + 求解 + 渲染
python3 scripts/render_gantt.py           # re-render saved solution ｜ 重渲染已存解
```

Output: `artifacts/reports/gantt.png`. Classic JSP style: one colour per coil,
coil index on each bar, light-hour gridlines, light gray dashes for empty
moves (E), dark gray for mixed-load trips (T#), and orange for maintenance
windows. It fits the observed makespan rather than the full 20 h horizon.

输出 `artifacts/reports/gantt.png`。经典 JSP 画法：一卷一个颜色、每根条形上标卷号、
浅色小时网格线；**浅灰虚线 = 空驶（E）**，**深灰 = 混装车次（T#）**，**橙色 = 检修窗口**。
时间轴只画到实际 makespan，不铺满 20 小时。

## Data templates

`data/templates/` contains CSV headers for coil master data, orders, vehicles,
routes and stock; field provenance is documented in `docs/DATA_DICTIONARY.md`.

## 数据模板

`data/templates/` 里是钢卷主数据、订单、车辆、路线、库存的 CSV 表头；每个字段的来源与口径
记在 `docs/DATA_DICTIONARY.md`。

## English figure

`docs/FIGURE_CAPTION.md` contains a submission-ready caption. The latest
`artifacts/reports/gantt.png` / `.pdf` uses English axis labels, product names,
and legend entries.

## 英文版图

`docs/FIGURE_CAPTION.md` 是可直接投稿的英文图注。最新的 `artifacts/reports/gantt.png` / `.pdf`
用的是英文坐标轴、产品名和图例——**论文里的图是英文，这份 README 的中文只服务于读代码**。
