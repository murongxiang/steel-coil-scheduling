# 当前完整路线（2026-11-16）

本文件把“已经可复现的结论”和“下一步必须做的实验”分开，避免用旧文档的状态替代实测。

## 1. 已经闭环

| 项目 | 状态 | 证据 |
|---|---|---|
| 构造式 heuristic | 6 组正式验收 + 3 组压力实例全部 replay-valid | `artifacts/reports/heuristic_acceptance.json` |
| heuristic 死锁 | 看门狗 + 活跃车队降级已落地 | `docs/HEURISTIC_STATUS.md` |
| CP 12×4 | FEASIBLE、replay-valid、U3 恒等式通过 | `artifacts/runs/scale_run.json` |
| 独立核验 | verifier / causal / catalog / 15 负控制 / ledger 全绿 | `scripts/run_verification.py` |
| DRL v5 | 图编码 + anchored Graph PPO + M4/M5 proxy + 基线 | `docs/RL_STATUS.md` |
| 负控制账本 | 30 VALID / 1 REDUCED（等价前提，声明出范围） | `artifacts/verification/ledger_audit.json` |

关键数字：

- heuristic 9 组全部 valid；最大仿真耗时 0.106 s；3 组触发车队降级。
- CP 12×4：180 s 预算，FEASIBLE，15 trips，6 completed，all_pass=true。
- CP 6×2：120 s 预算，FEASIBLE，5 trips，replay-valid。
- CP 16×4 / 20×4 / 24×6：固定 120 s 预算下 UNKNOWN、无可行解；16×4 在 180 s + 热启动/解提示下仍 UNKNOWN，记录为搜索边界。

## 2. 实验里程碑

### DRL v5（图策略 + anchored PPO + M4/M5 + 基线）

- 单步环境、auto_fleet、flat/candidate-attention/typed-entity-graph 三种策略。
- Graph：29 个类型节点（16 job + 4 machine + 4 vehicle + 4 resource + global），动作引用实体节点；BC 验证准确率 0.889。
- Graph PPO 稳定化：valid-only + expert anchor（lr1e-4、anchor0.2、8 iter）；seed9 平均目标 7416 vs heuristic 8699，raw/guardrail 3/3。
- 16×4 共 9 个留出 seeds（10/11/13/14/15/17/18/19/20）：PPO 平均目标 18064.22 vs heuristic 19546.56，guardrail 16852.33，6/9 选 PPO，raw 9/9；PPO 平均 0.13 s。
- 配对 CI：PPO−heuristic 目标不显著（CI 跨0），guardrail 目标显著，PPO makespan 显著；不能写成 raw 目标全面显著。
- 回放优化：`has_feasible_layout` 早停替代完整装载目录枚举，16×4 从 20–44 s 降到 0.1 s 级。
- CP 派生动作标签（6×2 seed8）：34 状态仅 10 个匹配 CP 动作，coverage 0.294；M4 CP 门控不通过。
- `future_shifts`（未来机器班次/忙机/不同合批）未提升 heuristic-state coverage；CP-compatible 轨迹（等到下一个 CP 事件）coverage1.0、replay valid、U3=40 vs CP36，但只有14个 CP-due 状态。
- CP-BC 原型扩到 212/25 样本：train0.627/val0.32，M5仍未通过；CP标签噪声/样本不足。
- DQN baseline（flat）：seed9 objective9250.33、makespan96（优于 Graph PPO 的100.67），但 objective 差于7416。
- 消融表：graph+anchor7416、no-anchor7978.67、no-graph9603.67、no-mask7416、BC graph7978.67、no-BC9428（random-init 6iter未提升）。
- ALNS priority-sequence：seed9 6×2 14635、12×4 2082、16×4 223；9 seeds 16×4 7/9 valid、mean objective11528.71；明显强于 Graph PPO/DQN。
- DRL-guided ALNS（learned ruin）：v2 在 seeds10/11 4/4 优于 random，但 seeds12–15 混合，6×2 seed13 3468 vs76 崩。
- Hybrid（DRL+random 同一步，random 对照2×预算）：12×4 9 seeds 6胜2负，6×2基本持平。
- BC warm start ruin（53示范）：12×4 4/7胜3负；dense pairwise ranker/pair scorer 也4/7；单策略未稳定超过random 2×。
- 多策略 ensemble（random对照5×）：12×4 3胜3负1平；仍不胜 random 5×。
- DRL operator selection（6个destroy算子）：6×2持平，12×4 seed10/13/15/17胜、11/12/18输；仍mixed。
- Anytime：19行2repair13胜6负/4repair8/4/7/8repair9/4/6；expanded 35行 2repair19/3/13、4repair17/8/10、6repair14/10/11、8repair10/11/14；CI跨0、sign p≥0.167；仅方向性。
- 审计：hybrid 是 best-of-2 选择红利；对 best-of-5 random 仅2/17胜；16×4 tight-fleet 补充后6/8repair符号反转。
- 20×4 graph24：BC val0.849、PPO 8/9 valid；ALNS 9/9 valid 且8/9目标更好，DRL无显著优势；当前规模无需候选缓存。
- Top-k 神经引导前瞻：12×4 2/7、16×4 2/4、20×4 0/3 胜同等 repair random；复杂化未形成优势。
- 穷举 ruin oracle（132 repairs）：12×4 seed10 132 vs131、seed11 10338 vs8623，贪心局部最优输 random。
- ALNS-expert BC：val0.905、11/12 valid；30iter PPO 未超过 BC，objective仍不如ALNS。
- terminal-objective PPO：12×4/7 2586→136、16×4/6 21016→14967，但20×4 invalid、best=inf。
- validity-aware best：best score108813（BC109212），20×4仍3个invalid；瓶颈转为动作空间合法性。
- 严格容量过滤：20×4全valid、12/12 eval valid、best16186（BC18323）；但目标仍差ALNS。
- filtered ALNS-expert BC：val0.909、12/12valid；50iter PPO best12552、all_valid；12×4接近ALNS。
- Best-of-N采样推理：N32 12×4三seeds全胜ALNS；v2+N256 20×4三seeds全胜ALNS；16×4仍差。
- 16×4专用8iter专家：专家seed6 1181，但专用BC/PPO best24224、N256 16148/10351/21447，仍差ALNS。
- 16×4 beam ALNS：seed6 1191（ALNS1181几乎平）、seed7 5301、seed20 9420；仍不胜ALNS。
- 16×4 MCTS-ALNS：10个可评估seeds **8胜2负1无效**；seed1 4826/5806、seed2 4805/5075、seed8 6774/11372胜，seed4/9负，seed0随机200 priority也无valid start；第二棵MCTS树无改善。
- ALNS valid-start 修复：12×4 seeds11/14/15 valid；16×4 用 priority-only 修复，SA 后 seed15 降到12315，seed11/14仍29k/28.8k，质量不齐。
- 同轮次基线：heuristic 8699.67、random-nonwait 8099.53（5 seeds）、BC transformer 9112.67、PPO transformer 9603.67、BC graph 7978.67、PPO graph 7416、guardrail_graph 7416；valid 均 3/3。
- M4/M5 代理门控：208 状态，平均候选 2.17；M4 expert coverage 1.0（proxy）；M5 flat top1 0.9087 / graph 0.8894 / random 0.6991。
- rollout-value 门控：60 状态，候选可行性覆盖 1.0；oracle top1 flat 0.6333 / graph 0.6500 / random 0.6226（proxy，增益小）。
- 真实 M4/M5 仍需 CP 最优动作标签；16×4 已有 5 个留出 seeds，但仍需更多 seeds 与时间优化。
- 详见 `docs/RL_STATUS.md`、`artifacts/rl/m4_m5_gates.json`、`artifacts/rl/baseline_suite.json`。

### E0 — 12×4 U3 回归（已关闭）

- 最终剪枝版默认模型再次重跑 `scripts/run_scale.py 12 4 180`：`FEASIBLE`，wall 180.2 s，15 trips，6 completed。
- `replay_valid=true`、`all_pass=true`；`scripts/run_verification.py` all_pass=true。
- 旧文档中的 3 tick 不闭合在当前 checkout 未复现。
- 12×4 基线使用默认不启用对称性剪枝的模型；`--symmetry` 仅作为实验开关。

### CP 剪枝（2026-11-16 加入）

为规模搜索加入四层剪枝/引导，均可在产物中审计：

1. **车次置换对称性打破（可选，默认关闭）**：同一路线组内已用车次为前缀，且 `LS` 按序递增。数学上只消除等价重编号，但实测在 12×4 上反而把求解拖成 UNKNOWN，故只保留为 `FullModel(symmetry=True)` / `--symmetry` 的实验选项，基线不启用。
2. **目标上界**：用 replay-valid 的 heuristic 解计算字典序目标，给 CP 加 `objective <= incumbent`；不改变最优性。
3. **车次上限**：可选把总车次限制为 heuristic 解的行程数；这是受限搜索，结果必须标记 `restricted=true`，不能宣称最优。
4. **解提示**：把 heuristic 的源选择、机器、车次成员、车辆与时序映射成 CP 软提示。

当前验证：6×2 上带目标上界、车次上限和解提示仍得到 `OPTIMAL` 且 replay-valid；独立核验套件在加入剪枝后仍全绿。

### E1 — 规模扫描（当前边界）

固定预算、单 worker、固定实例种子与求解器种子：

| 配置 | 120 s 结果 |
|---|---|
| 6×2 | FEASIBLE / valid |
| 12×4 | FEASIBLE / valid |
| 16×4 | UNKNOWN |
| 20×4 | UNKNOWN |
| 24×6 | UNKNOWN |

16×4 额外探测：

- 180 s + 热启动：UNKNOWN
- 120 s + 对称性 + 目标上界 + 解提示 + 车次上限：UNKNOWN
- 产物：`artifacts/runs/scale_probe_16x4_*.json`

结论：当前可信规模边界为 **12×4**；16×4 记录为搜索预算边界，不宣称可行或最优。12×4 基线使用默认不启用对称性剪枝的模型。

下一步判据：

1. 若后续改进 CP 编码或使用更强预算使 16×4 出现 FEASIBLE 且 replay-valid，可把边界上移。
2. 若仍然 UNKNOWN，论文按“12×4 已验证、16×4 为边界”陈述，不虚构大规模结论。
3. 任何 FEASIBLE 都不得写成 OPTIMAL；只有 CP 证明最优才可写最优；`restricted=true` 的搜索更不能写最优。

### E2 — 解耦对照（待实现，论文 headline）

目标：量化“按工序分解”相对统一模型的代价。

实验骨架：

1. 生产阶段：只解设备、换型、检修、生产顺序（U1/U2 视角），冻结设备时序。
2. 物流/包装阶段：在冻结的生产时序上解运输、暂存、装车、包装。
3. 修复：冻结计划不可行时，只在失效谓词处插入最小延迟，模拟人工修复。
4. 评价：
   - 分解计划违反认证谓词的比例；
   - 相对统一模型的字典序目标差；
   - 修复代价（额外 tick）。

实现前必须先定死两个语义，避免做出“伪分解”：

- 生产阶段的目标是否使用订单交期；若用，如何处理尚未发生的包装完成时间。
- 物流阶段是否完整强制道路/泊位/停车约束；若完整强制，则“违反比例”需要由**未修复的原始分解计划**单独计算，不能拿修复后的解冒充。

### E3 — 敏感性与图表

- 暂存容量 `K_b ∈ {0,1,2}`
- 检修密度
- 出口容量
- 统一模型的 U3 分层如何迁移

配套图：

- Fig. 1 五阶段耦合示意
- Fig. 2 双栏 Gantt
- Fig. 3 证书 VALID / REJECTED
- Fig. 4 规模曲线 + 预算边界
- Tab. I 约束族 × 编码 × 回放 token × 负控制
- Tab. II CP vs 穷举
- Tab. III 规模
- Tab. IV 解耦对照

### 论文收口

顺序：表 → 图 → 实验节 → 模型节 → 引言/相关工作 → 摘要。

- 6 页 IEEE / CASE 为保底；
- 15 页 LNCS / CPAIOR 为首选；
- 具体投稿窗口以官网为准，不能沿用旧日期。

## 3. pre-DRL 长期路线

按 `docs/ROADMAP_PRE_DRL.md` 的 M1–M8 执行：

1. M1 真实/半真实数据契约
2. M2 规模化完整模型与独立核验
3. M3 精确基准与正确标签
4. M4 候选覆盖门控
5. M5 价值排序门控
6. M6 同预算强基线（heuristic 在这里作为专家基线）
7. M7 实验协议与统计
8. M8 一次性留出测试

DRL 不默认启动。只有 M4 覆盖为零、M5 排序增益为正，才进入训练阶段。

## 4. 当前下一步

1. 为更大规模（20×4/24×6）做候选缓存/增量资源占用；16×4 回放已降到约 0.1 s。
2. CP coverage 0.294；future_shifts 未提升，需 CP-compatible 状态生成或重训后再做 M4/M5。
3. 16×4 已有 9 个留出 seeds，下一步补置信区间与逐 seed 显著性。
4. 补 DQN/ALNS 基线与消融（无图/无锚/无掩码/无BC/无guardrail）。
5. 写 E2 的分解语义与最小可行实现，先跑 6×2 / 12×4；再把实验表写进论文。