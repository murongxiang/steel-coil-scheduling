# FINAL_REPORT：钢卷协同调度模型闭合报告（闭合类 X）

日期：2026-11-13。判据来源：`CLOSURE_SCOPE.md`。闭合 = 在声明的合成有限类 X（整数刻度、半开区间、有限模板 Π、有限目录 Λ_v、单共享枢纽拓扑）上，C1-C13 全部为 unified_full 硬约束、每条有独立回放拒绝与负控制、因果 U3 原口径进目标、账本声明类内无非绿状态。

**本报告不做超出闭合范围的声明**：不涉及真实工厂数据、不声称 40×6 求解、不做任何性能/最优性结论、不含 DRL。

## 一、可复现命令

全部在项目根目录执行（Python 3.9，`requirements.txt`）：

```bash
export PYTHONPATH=$PWD/src
python3 -m steel_coil_scheduling.model.unified_full          # 统一模型 + 独立回放门
python3 -m steel_coil_scheduling.verification.verifier       # 几何/证书独立判定
python3 -m steel_coil_scheduling.objective.causal_u3         # 因果 U3 分层分解 + 负控制
python3 -m steel_coil_scheduling.catalog.catalog_gen         # 多朝向目录生成
python3 -m steel_coil_scheduling.data_contract.schema_full   # full-schema 字段报告
python3 -m steel_coil_scheduling.verification.negcontrols    # C1-C13 负控制矩阵
python3 -m steel_coil_scheduling.experiments.scale_run 12 4 120
python3 -m steel_coil_scheduling.verification.ledger_audit   # 三口径审计
```

或使用封装脚本：`python3 scripts/run_unified.py`、`python3 scripts/run_verification.py`、`python3 scripts/run_scale.py 12 4 120`。

## 二、CLOSURE_SCOPE 第 7 节闭合判据逐条勾验

| 判据 | 状态 | 证据 |
|---|---|---|
| 1. C1-C13 每条在 unified_full 有 CP 硬约束 | 达成 | 账本 30 条 VALID 每条有 where=unified_full 的 check token；约束形态包括 AddCumulative（出/入口、货台、停车、缓冲、接收）、AddNoOverlap（道路资源）、AddCircuit（车辆时线）、AddBoolOr 析取（车/路检修 before-after、2D 分离）、AddMultiplicationEquality（成员×hold）、AddMinEquality（[0,H] 截取） |
| 2. 每条约束有独立回放 token + 一个违反排程被 replay 拒绝的负控制 | 达成 | `negcontrols.py` 15/15 all_pass（C1 库存兼容、C2 缓冲预移、C3 机台重叠、C4 出口、C5 缓冲容量、C6 入口、C7 超载/2D、C8 传送、C9 货台、C10 枢纽互斥、C11 跟驰/尾距、C12 车/机检修、C13 缺卷）；replay_full 全部从原语重算，不复用 CP 约束 |
| 3. 因果 U3 = α·W_traffic + β·W_dock + γ·B_machine + δ·T_move 进目标，各层 [0,H] 截取，无自由残差 | 达成 | H2 原口径：`u3_raw = u3_move + u3_wtr + u3_wdk + u3_bm`，`u3_move = u3_empty + u3_loaded`，`u3_bm = F-E`；`AddMinEquality(u3_clamped, [u3_raw, H])`，目标 `A·U1 + B·U2 + U3`；回放从原语重算 T_move/B_machine/W_traffic/W_dock/total/clamped_total 并逐项比对；无自由残差；`causal_u3.py` 分层负控制 all_pass |
| 4. unified_full_verification.all_pass=true，无硬编码 True | 达成 | 14 项检查全为计算断言（OPTIMAL + 回放有效 + 强制库存/δ/缓冲变体 + 窄走廊拒绝 + idle-park 非空见证 + U3 层和恒等）；最后一处硬编码（idle_park_assessed=True）已改为由见证计算的断言 |
| 5. ledger_audit 通过（token + 执行 + 负控制三口径） | 达成 | all_pass=true，exec_blockers=[]，violations=[]；执行口径覆盖 unified_full/reference/causal_u3/catalog_gen/negcontrols 五个 all_pass |
| 6. 账本声明类内只有 VALID；唯一 REDUCED 是全列等价前提（已声明） | 达成 | tally：VALID 30 / REDUCED 1（`equivalence_full_column_premises`，语句级声明，不在闭合范围）/ CERTIFIED_UNIT 0 / FAIL 0 / NOT_ASSESSED 0 |
| 7. Λ_v 在声明域内 sound+complete | 达成 | `catalog_gen.completeness_proof` 枚举全有限域（AABB 网格 × Ω={0,90,180,270,45}），accepted_outside=0；replay 对每个实现行程重跑同一 `layout_certificate`，目录与判定同一谓词 |

## 三、分级实例与规模边界（CLOSURE_SCOPE 第 5、6 节）

| 级别 | 规模 | 结果 | 证据 |
|---|---|---|---|
| closure | 5 卷 / 2 车（合成，字段零缺失） | OPTIMAL + 回放有效；全部负控制在该级构造 | `schema_full_report.json` tiers.closure，`unified_full_verification.json`，`negcontrols_verification.json` |
| throughput | 12×4（16×4 历史同过） | FEASIBLE + 回放有效 + 因果层恒等成立 | `scale_run.json`（12 卷/4 车/15 行程，all_pass=true） |
| scale-boundary | 40×6 | 仅记录为搜索预算边界，不进入闭合判据 | `scale_run.json` 历史记录与 FINAL_REPORT 声明；不求解不声称 |

数据 provenance：`semi_real_instance` 与 `full_instance` 均声明 `provenance: synthetic` 并带 `tier` 字段（closure/throughput/scale-boundary）；旧小例缺 full-schema 字段的由 `read_full_schema` 逐字段报告 NOT_ASSESSED，不静默升级。

## 四、本轮（H 系列）关键修复

1. H0：`CLOSURE_SCOPE.md` 定死闭合类 X（时间语义、Π 三模板表、Λ_v 域、字段口径、分级表、7 条判据、明确出范围清单）。
2. H1 假绿五项：窄走廊宽度进 CP（`need_tr * used <= corridor`）；原始尾距语义（逐段 `[D+off-body, D+off+dur+body)` before/after 析取，回放同口径 token `body tail in road maintenance`）；原地停车进模型（`psz + dep_need <= LS` 不等式截取）；几何证书回放对齐（AABB 左下 + 旋转足迹精确 SAT）；C9 货台预订区间进出双边。
3. H2：U3 目标改回 MODEL.md 原因果口径（B_machine = F−E；T_move = 空驶 + 载货；W_traffic/W_dock 分层），[0,H] 截取，去自由残差。
4. H3：15 项可执行负控制矩阵 + `ledger_audit.py` 三口径（词法 token / 执行 all_pass / 负控制 all_pass），VALID 不得指向 verifier.py。
5. H4：实例三级化 + provenance/tier 字段 + `schema_full_report.json` 三级字段报告（全部 missing={}）；idle-park 断言去硬编码。

## 五、诚实边界（不冒充完成）

- 等价前提（全列主问题）未实现，账本保持 REDUCED，是类 X 之外唯一保留项，也是下一阶段唯一入口。
- 40×6 是搜索预算边界记录，不是求解结果，也不用于任何结论。
- FEASIBLE 不声称最优：12×4 解的 U3 平局未证明最优。
- 变道/多车道/枢纽后多级汇流、非平甲板支撑、连续时间：均在 CLOSURE_SCOPE 第 8 节声明为类外。
- 单 worker、随机种子固定的求解口径：结果可复现，但求解时间不外推。

## 六、结论

按 CLOSURE_SCOPE 第 7 节七条判据逐条核验全部达成：闭合类 X 上 C1-C13 全硬约束、独立回放 + 15 项负控制全绿、因果 U3 原口径进目标且无残差、账本声明类内 VALID 30 / REDUCED 1（等价前提，已声明出范围）、审计三口径通过、目录 sound+complete、可复现命令与三级实例报告齐全。**闭合达成。**
