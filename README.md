# 钢卷生产—包装协同调度：参考实现
# Steel-Coil Scheduling Reference Implementation

本仓库的主线是 **CP 模型 + ALNS/构造式启发式**，随附运行所需的**关键材料、数据与结果**。

## 1. 这个仓库在做什么

把钢卷厂内物流与生产调度问题写成一个**可核验**的模型。

### 1.1 问题链路

生产 → **中间暂存（B）** → 场内运输 → 包装，四段共享同一组受限资源。

| 节点 | 作用 | 关键资源 |
|---|---|---|
| G | 生产出口 / 初始库存 | `outlet` 容量、机器检修 |
| **B** | **中间暂存区（中转库位）** | **`buffer` 容量、暂存库位占用** |
| 道路 hub:X | 厂内运输 | 道路互斥、运动模板 Π |
| P | 停车 / 泊位 / 包装 | `parking`、`dock`、`inlet`、包装机 |

一卷成品钢卷的典型路径是 **G→B→P 两段运输**：G→B 先把卷从生产出口运到中间暂存区，
B→P 再从中转库位装车送往包装；也存在不经过暂存的直运：

- **经暂存（buffered）**：`premove` 段 G→B 完成后才允许 B→P 段装载；
- **直运（非 buffered）**：G→P 一次运达，不占中转库位。

暂存区在模型里是一个**共享的 cumulative 资源**：自己库存占用的库位、新产卷在 B 的停留区间、
以及未使用的库位，全部并进同一个 `buffer.capacity` 约束里统一计价——所以"暂存满了"
会直接表现为不可行，而不是事后才发现。独立回放核验器对暂存有专门的检查
（`buffered coil delivery not on a B->P trip`、`buffered coil missing G->B premove`、
第二段不得早于第一段到达 B 装载）。

### 1.2 四件构件

- **精确 CP 模型**（`model/`）——小规模实例求最优/可行解，约束按 C1–C13 分条实现；
- **构造式启发式 + ALNS**（`heuristic/`）——大规模实例快速给出可行排程；
- **独立回放核验器**（`verification/replays.py`）——**不复用任何 CP 约束**，从判定器视角逐条检查一张排程是否物理可行；
- **合成数据契约**（`data_contract/`、`data/`）——字段口径与实例生成器。

核心原则一句话：

> **模型说能行不算数，独立核验器放行才算数。**

任何方法（CP、启发式、ALNS）给出的排程，都必须通过 `replay_full` 才算产出。

**目标函数**是多层级字典序：

| 层 | 含义 |
|---|---|
| U1 | 未完成订单数 |
| U2 | 加权拖期与违约罚 |
| U3 | 车辆等待 + 机器阻塞 + 运输成本 |

U3 的四个分项由 `objective/` 做因果归因：`W_traffic`（道路/枢纽等待）、`W_dock`（装卸位等待）、
`B_machine`（机器阻塞，含中转暂存被占导致的阻塞）、`T_move`（运输里程成本，按闭合段计价）。

## 2. 目录结构

```text
src/steel_coil_scheduling/
  model/             CP 模型族：unified（总耦合模型，含 _buffer 暂存容量）、machine、batching、parking、conflict_zone …
  heuristic/         构造式启发式 + ALNS：sim（离散事件仿真）、emit（组装解）、rules、fleet、runner
  verification/      独立回放核验 replay_full（C1–C13）；ledger 账本审计
  objective/         U3 因果归因（分项到 W_traffic / W_dock / B_machine / T_move）
  geometry/          二维装载证书与运动模板
  catalog/           二维装载目录 Λ_v
  data/              semi_real_instance 等实例生成器
  data_contract/     全字段 schema
  experiments/       精确基准、规模实验、在线契约、算法闸门
scripts/             命令行入口（见第 4 节）
data/templates/      CSV 表头：钢卷主数据、订单、车辆、路线、库存
data/synthetic/      合成实例 JSON
artifacts/verification/   核验证据（15 份 JSON）
artifacts/reports/        验收报告与图表
artifacts/runs/           各次运行的结果（JSON / MD / 甘特图）
docs/                 模型规格、推导、闭合范围、状态报告
tests/                冒烟测试与启发式回归测试
```

## 3. 环境准备

```bash
.venv/bin/python -m pip install -r requirements.txt
export PYTHONPATH=$PWD/src
```

> **注意**：系统 `python3` 是 3.9，`ortools` 只装在 `.venv` 里。
> 下文所有 `python3` 命令都请理解为 **`.venv/bin/python`**，否则 CP 求解会 import 失败。

## 4. 常用命令

### 4.1 精确 CP 模型 + 回放闸门

```bash
python3 scripts/run_unified.py                 # 统一模型求解并过 replay
python3 scripts/run_scale.py 12 4 120          # 12 卷 4 车，预算 120 秒
python3 scripts/run_scale_sweep.py --budget 120
```

CP 求解建议 8 workers。6×2 约 20–60 s；12×4 需要 300 s 预算才稳定。
规模搜索的可选开关：`--warm-start` 热启动、`--incumbent`（把一条 replay 合法的启发式解
当目标上界 + 解提示喂给 CP）、`--trip-cap`（限制搜索，结果必须标 restricted）。
`--symmetry` 是实验性对称性开关，默认关闭——实测会拖慢 12×4。

### 4.2 构造式启发式

```bash
python3 scripts/run_heuristic.py --seed 0 --vehicles 4
python3 scripts/run_heuristic_suite.py --include-stress   # 固定验收矩阵
```

单实例远小于 0.2 s，产出一律过 `replay_full`，结果落到带时间戳的 `artifacts/runs/heuristic_*/`，
不会覆盖上一次。`--vehicles N` 是"最多 N 辆可用"：若初始车队超过 G/B 终端停车容量，
runner 先用完整车队跑，失败后降级到"最大可行活跃车队"，并把 `requested/active/idle` 与
`fallback_reason` 写进 `meta.json`——**降级是显式记录的，不是悄悄少派车**。

### 4.3 ALNS

```bash
python3 scripts/run_alns.py --cases 6x2,12x4,16x4 --seeds 9 --iterations 4
python3 scripts/run_alns.py --cases 16x4 --seeds 11,14,15 --iterations 15 --ruin 3 --temperature 3000
```

优先级序列 ALNS：ruin 若干订单 → 按最优插入重建 → 整条序列交 `sim` 仿真 + `replay_full` 校验。
支持 `--time-budget` 按墙钟时间控制迭代。

### 4.4 独立核验与一致性审计

```bash
python3 scripts/run_verification.py             # 证书 / 负控制 / 账本审计
python3 scripts/check_cp_replay_consistency.py  # CP 解能否 100% 通过 replay（判定器视角）
python3 scripts/audit_decisions.py              # 只固定决策层，放开时刻，逐种子审计
```

### 4.5 方法对比与甘特图

```bash
python3 scripts/compare_methods.py     # CP vs 启发式 vs ALNS
python3 scripts/compare_matched.py     # 同决策下的对照
python3 scripts/compare_metrics.py
python3 scripts/eval_portfolio.py
python3 scripts/eval_pair_value.py
python3 scripts/eval_decoupled.py
python3 scripts/eval_alns_oracle.py --cases 12x4 --seeds 10,11 --iterations 2

python3 scripts/run_gantt.py 6 2 30    # 生成 + 求解 + 渲染
python3 scripts/render_gantt.py        # 重渲染已存解
```

甘特图输出 `artifacts/reports/gantt.png`：一卷一色、条上标卷号、浅色小时网格线；
**浅灰虚线 = 空驶（E）**，**深灰 = 混装车次（T#）**，**橙色 = 检修窗口**。时间轴只画到实际 makespan。

## 5. 两条主线的分工

| | 精确 CP | 启发式 / ALNS |
|---|---|---|
| 适用规模 | 6×2、12×4（小到中） | 12×4 以上，可到 16×4 / 20×4 |
| 输出 | 最优或带 gap 的可行解 | 快速可行解 |
| 瓶颈 | 搜索预算（16×4 起常 UNKNOWN） | 解质量 |
| 共同要求 | **必须通过 `replay_full`** | **必须通过 `replay_full`** |

已验证状态（2026-11 记录）：

- 6×2 十个种子，CP 解 **10/10** 通过 replay，同决策下 CP 的 U3 普遍优于启发式；
- 12×4：`FEASIBLE`、`replay_valid=true`、15 车次、完成 6 单（180 s 预算）；
- 16×4 / 20×4：固定预算下 UNKNOWN，记为**搜索预算边界**，不声称求解；
- 启发式 9 组用例（6 正式 + 3 压力）全部 replay-valid，最大仿真耗时 0.106 s。

状态细节见 [docs/CURRENT_ROUTE.md](docs/CURRENT_ROUTE.md) 与
[docs/POST_REFACTOR_STATUS.md](docs/POST_REFACTOR_STATUS.md)。

## 6. 模型边界（重要）

模型的成立范围定义在 [docs/CLOSURE_SCOPE.md](docs/CLOSURE_SCOPE.md) 的有限类 X 上：
整数时间刻度、有限运动模板集、有限二维装载目录、单一共享枢纽拓扑、全字段合成实例。

本仓库的结论按这个范围陈述：模型闭合、复现实验、核验证据都落在类 X 之内。
多车道、真实工厂数据、40×6 求解属于后续工作，在 `docs/CLOSURE_SCOPE.md` §8 中列为独立条目。

闭合判据是七条同时成立：每条约束有 CP 硬约束、有独立回放 token、有一条"违反就被拒"的
负控制；`all_pass` 不硬编码；账本除已声明的类外前提外全部 VALID；Λ_v 声明域内 sound+complete。

## 7. 数据与产物

- `data/templates/*.csv`：钢卷主数据、订单、车辆、路线、库存的 CSV 表头；
- `data/synthetic/*.json`：合成实例（`provenance: synthetic`，口径见 `docs/CLOSURE_SCOPE.md` §5）；
- `artifacts/verification/*.json`：15 份独立核验证据；
- `artifacts/reports/`：验收报告 `heuristic_acceptance.json/.md`、甘特图；
- `artifacts/runs/`：每次运行的 `instance.json` / `solution.json` / `replay.json` / `meta.json`。

字段口径见 [docs/DATA_DICTIONARY.md](docs/DATA_DICTIONARY.md)。

## 8. 仓库内容

本仓库包含 CP + ALNS/启发式主线及其关键材料、数据、结果。下表是各部分在当前仓库中的归置：

| 内容 | 状态 |
|---|---|
| `src/steel_coil_scheduling/model/`、`heuristic/`、`verification/`、`objective/`、`geometry/`、`catalog/`、`data/`、`experiments/` | 在库内 |
| 主线脚本（`run_unified`、`run_scale`、`run_heuristic*`、`run_alns`、`run_verification`、`check_cp_replay_consistency`、`audit_decisions`、`compare_*`、`eval_*`、甘特图） | 在库内 |
| `data/templates/`、`data/synthetic/`、`docs/`、`tests/`、`artifacts/{verification,reports,runs}/` | 在库内 |
| `src/steel_coil_scheduling/rl/` 与 DRL 训练评估脚本 | 开发者本地 |
| `paper/`（论文 tex、图、参考文献 PDF） | 开发者本地 |
| `legacy/`、`src/steel_coil_scheduling/legacy/`、`artifacts/rl/`（权重） | 开发者本地 |
| `artifacts/runs/sweep_matrix/`（181 个格点产物） | 开发者本地，摘要见 `scale_sweep.md` |

`.gitignore` 采用**白名单**写法（先忽略一切、再逐条放行）：新增的论文草稿、调试备份
（`*.bak-*` 等）默认不进版本库。要把新文件纳入版本库，在 `.gitignore` 末尾补一行放行规则即可。
