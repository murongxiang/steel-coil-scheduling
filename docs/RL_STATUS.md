# DRL 状态（2026-11-16，v5 graph + anchored PPO + 门控 + 基线）

## 已实现

- `rl/env.py`：单步 `DispatchEnv`；动作=机器加工/包装/车辆车次/G→B 预移/等待；候选枚举不写入世界状态；`auto_fleet` 处理初始停车超容。
- `rl/features.py`：16 维状态 + 42 维动作（flat 基线）。
- `rl/model.py`：
  - `PolicyValueNet`：MLP；
  - `TransformerPolicyNet`：候选集 attention；
  - `EntityGraphPolicyNet`：类型化实体图（job/machine/vehicle/resource/global token）。
- `rl/graph.py`：固定 29 个节点槽（16 jobs + 4 machines + 4 vehicles + 4 resources + 1 global），每节点 20 维特征；动作显式引用 job/machine/vehicle/coil 节点。
- `rl/bc.py` / `rl/graph_bc.py`：flat 与 graph 的行为克隆。
- `rl/ppo.py` / `rl/graph_ppo.py`：flat 与 graph 的 PPO；replay-invalid 轨迹加负奖励。
- `rl/evaluate.py`：raw rollout + replay 校验 + heuristic fallback。
- `scripts/run_rl_gates.py`：M4/M5 代理门控。
- `scripts/run_rl_baselines.py`：heuristic/random/BC/PPO/graph/guardrail 同轮次基线。

依赖见 `requirements-rl.txt`（torch==2.9.1）；pytest 23 项。

## 训练口径

- 训练 cases：6×2 / 12×4 / 16×4
- 训练 seeds：0–7；验证 seed：8；留出测试 seed：9
- 16×4 初始停车超容的实例自动启用活跃车队

## 结果

### Transformer v3

- BC 验证动作准确率：**0.909**
- PPO 验证集平均目标：**12416.0 → 6750.67**
- seed 9：6×2 目标 17295 vs heuristic 18985；12×4 2331 vs 3269；16×4 9185 vs 3845。

### Graph v4

- Graph BC 验证准确率：**0.889**（略低于 flat，但 rollout 更好）。
- Graph PPO 稳定化：valid-only + expert anchor（8 次迭代，lr 1e-4，anchor 0.2）；验证 best 目标 6131（该轮 BC baseline 11673），3/3 valid。
- `bc_model_graph.pt` 在 baseline suite 上平均目标 **7978.67**。
- `ppo_model_graph_anchor.pt` 在 baseline suite 上平均目标 **7416.0**，好于 heuristic 8699.67 与 transformer PPO 9603.67。
- 留出 seed9：6×2 17294 vs 18985，12×4 2318 vs 3269，16×4 2636 vs 3845；raw valid 3/3，guardrail 3/3，全部选 PPO。
- 16×4 共 **9 个留出 seeds**（10/11/13/14/15/17/18/19/20）：PPO 平均目标 **18064.22** vs heuristic **19546.56**，guardrail **16852.33**；6/9 选 PPO；raw valid 9/9；PPO 平均 makespan 106.56 vs heuristic 109.0。
- 配对 95% CI（`run_rl_stats.py`）：PPO−heuristic 目标 **−1482.33 [−4680.63, +1715.96]**，不显著；guardrail−heuristic 目标 **−2694.22 [−4964.15, −424.29]**，显著；PPO makespan **−2.44 [−4.54, −0.35]**，显著。
- 回放优化后：16×4 PPO 平均 **0.13 s**，heuristic **0.05 s**；seed9 三 case PPO 平均 **0.09 s**。之前的 20–44 s 瓶颈是 `replay_full` 每个车次重枚举完整装载目录，已改为 `has_feasible_layout` 早停存在性搜索。

### 同轮次基线（seed 9，3 cases）

| policy | mean objective | mean makespan | valid |
|---|---:|---:|---:|
| heuristic | 8699.67 | 102.33 | 3/3 |
| random-nonwait（5 seeds 平均） | 8099.53 | 96.60 | 15/15 |
| BC transformer | 9112.67 | 102.33 | 3/3 |
| PPO transformer | 9603.67 | 104.00 | 3/3 |
| DQN（flat） | 9250.33 | **96.00** | 3/3 |
| BC graph | 7978.67 | 100.67 | 3/3 |
| PPO graph（anchored） | **7416.00** | 100.67 | 3/3 |
| guardrail（transformer） | 7823.67 | 103.00 | 3/3 |
| guardrail_graph | **7416.00** | 100.67 | 3/3 |

注意：random-nonwait 在 16×4 上偶发很强（makespan 更低但 objective 受 U1/U2 影响），所以单随机种子不能作为结论；这里用了 5 个随机种子平均。

### 消融（当前可得）

`scripts/run_rl_ablation.py` → `artifacts/rl/ablation_table.json`：

| variant | mean objective | mean makespan | valid |
|---|---:|---:|---:|
| graph + anchor | **7416.00** | 100.67 | 3/3 |
| no anchor (ordinary graph PPO, best=BC) | 7978.67 | 100.67 | 3/3 |
| no graph (transformer PPO) | 9603.67 | 104.00 | 3/3 |
| no wait-mask | 7416.00 | 100.67 | 3/3 |
| BC graph | 7978.67 | 100.67 | 3/3 |
| no BC（random-init PPO，6 iter 未提升） | 9428.00 | 103.67 | 3/3 |

诚实说明：no-mask 在 seed9 上没有触发 wait，因此与 anchor 相同；no-anchor 用的是普通 PPO 的 best=BC，不是“从零无 anchor PPO”；no-BC 是 random-init PPO 6 iter，best validation 仍停在随机初始化，均值差且 16×4 偶然好，不能当稳定策略。

### DQN 基线

新增 `scripts/train_rl_dqn.py`：50 episodes、6×2/12×4、seeds0–5 训练、6/7 验证；验证 4/4 replay-valid。

seed9：DQN objective **9250.33**、makespan **96.00**（比 Graph PPO 的 100.67 更低），但 objective 比 Graph PPO 7416 差；guardrail 8623.0。产物 `artifacts/rl/dqn_model.pt`、`evaluation_dqn.json`。

### DRL-guided ALNS（learned ruin operator）

`scripts/train_rl_alns_ruin.py`：DRL 选择 ruin 哪些作业，repair 仍是 best-insertion ALNS；同实例、同迭代随机 ruin 作对照。

验证结果（4 iter，2 epochs）：

| case/seed | DRL ruin | random ruin（5 次均值） |
|---|---:|---:|
| 6×2/6 | 99 | 99.0 |
| 6×2/7 | 65 | 66.0 |
| 12×4/6 | 146 | 152.6 |
| 12×4/7 | **402** | **159.4** |

12×4/7 上 DRL 明显崩；均值被它拖坏。当前 DRL ruin 不稳定，不能当主线结果。

产物：`alns_ruin_policy.pt`、`alns_ruin_policy.metrics.json`。

### DRL operator selection（learned destroy operator）

`scripts/train_rl_alns_operator.py`：DRL 在 random/adjacent/same_product/same_order/urgent/high_mass 六个 destroy operator 中选；repair 仍是 best-insertion ALNS。

验证（4 iter，30 epochs）：

- 6×2：与 random 持平（seeds10–18）
- 12×4：seed10 142、13 2574、15 3303、17 147 胜/平；seed11 17355、12 55140、18 1382 输；seed14 invalid
- 仍不是稳定优势；operator 选择没有解决 seed 敏感。

产物：`alns_operator_policy.pt`。

### Anytime / efficiency（DRL hybrid vs random，等 repair 预算）

`scripts/eval_rl_alns_anytime.py`：DRL hybrid 每 iter 2 次 repair，random 每 iter 1 次；按等 repair 比较。

6×2/12×4 14 个 case/seed；16×4 另跑 5 个 valid seeds（9/10/13/17/18），合并 19 行。

19 行（14 行 6×2/12×4 + 5 行 16×4）：

| 等 repair | 胜 | 平 | 负 | 备注 |
|---|---:|---:|---:|---|
| 2 | 13 | 0 | 6 | 均值被 6×2/13 单点拖到 +225%，中位数 −1.79% |
| 4 | 8 | 4 | 7 | 均值 −5.80% |
| 8 | 9 | 4 | 6 | 均值 −6.44% |

16×4 有效 5 seeds：2 repair **4/5 胜**；最终 3/5（seed10/17/18 胜，9/13 负）。

审计（`docs/ANYTIME_AUDIT.md`）：2/4/8 的 bootstrap CI 全部跨 0，sign-test p=0.167/1.000/0.607；**不能宣称显著加速**。且 hybrid 每步取 `min(policy repair, random repair)`，2-repair 优势含 best-of-2 选择红利；对 best-of-5 random 只赢 17 行中的 2 行。

Expanded（`alns_anytime_expanded.json`，35 valid/1 invalid，16×4 补充 tight-fleet 起点）：

| 等 repair | 胜 | 平 | 负 |
|---|---:|---:|---:|
| 2 | 19 | 3 | 13 |
| 4 | 17 | 8 | 10 |
| 6 | 14 | 10 | 11 |
| 8 | 10 | 11 | 14 |

2-repair 均值 +58.89% 仍被单点（6×2/24）主导，中位数 −0.23%；无显著性（p≥0.248）。补充 tight-fleet 16×4 后，6/8 repair 的符号反而转正（DRL 不再优）。

**结论：anytime 是方向性趋势，不是显著主线；论文只能写 early-convergence tendency，且必须披露 hybrid 选择红利与起点筛选偏差。**

产物：`alns_anytime.json`、`alns_anytime_16x4.json`、`alns_anytime_expanded.json`、`anytime_summary.json`。

### 20×4 graph24（2026-11-17）

graph 槽位扩到 24 jobs/8 machines/8 vehicles/4 resources（45 节点）；旧 checkpoint 不依赖 node 数，仍可加载。20×4 专用 BC val acc 0.849；anchored PPO 8/9 valid，但目标普遍差。

对照 9 个 20×4 seeds（ALNS 2 iter）：

- ALNS：9/9 valid；graph：8/9 valid
- graph 仅 seed20 目标更优（8944 vs13550）
- 其余 8 个 seeds ALNS 更好（如 seed7 7984 vs22988、seed13 7016 vs47914、seed9 23472 vs33878）
- 候选枚举/回放约 0.1–0.2 s，当前规模不需要候选缓存

结论：20×4 上 DRL 没有显著优势；ALNS 仍 dominate。产物：bc_model_graph20、ppo_model_graph20、alns_20x4_9seeds.json。

### Top-k policy-guided lookahead（2026-11-17）

`scripts/eval_rl_alns_lookahead.py`：每步 policy 取 top-8 jobs 组合成 ruin pair，取 top-4 候选，每个都跑 repair+replay，用真实目标选最好的；random 对照给同等 16 次 repair。

结果（4 iter × top-k4 = 16 repairs）：

- 12×4：seed10/12 胜，seed11/13/15/17/18 负（2/7）
- 16×4 valid：seed10/13 胜，seed17/18 负（2/4）
- 20×4 valid：seed10/13/18 全负（0/3）

结论：top-k 前瞻没有把 DRL 变成稳定优势；增加复杂度/给 policy 更多候选仍不够。产物：`alns_lookahead_main.json`。

### Exhaustive ruin oracle（2026-11-17）

`scripts/eval_alns_oracle.py`：每步枚举全部 job pair，跑完整 repair+replay，贪心取当前目标最好的 pair；random 对照给相同 repair 数。

12×4 / 2 iterations（132 repairs）：

| seed | oracle | random 等 repair | 胜者 |
|---:|---:|---:|---|
| 10 | 132 | **131** | random |
| 11 | 10338 | **8623** | random |

结论：**每步穷举贪心也不胜 random**；局部最优 step 会牺牲全局探索。候选搜索不是主要瓶颈，继续加算力/枚举不能自动出奇迹。产物：`alns_oracle_12x4.json`。

### ALNS-expert end-to-end BC/PPO（2026-11-17）

把 BC 专家从 heuristic 换成 ALNS priority：用 `PriorityActionPolicy` 在 env 回放 ALNS order，收集 graph 轨迹。

- BC：train 1452 / val 726 transitions；val accuracy **0.905**
- held-out 6×2/12×4/16×4/20×4 seeds6,7,20：**11/12 valid**（20×4/seed20 失败）
- 30 iter anchored PPO（8 episodes/iter）：best 仍停在 BC，最终 eval 变差
- BC objective 仍普遍差于 ALNS（如 16×4/6 21016 vs 2158，16×4/7 20787 vs3854）

结论：ALNS 专家 BC 是目前最强 end-to-end DRL checkpoint，但 PPO 没超过它，整体仍不胜 ALNS。产物：`bc_model_graph_alns.pt`、`ppo_model_graph_alns.pt`。

### Terminal-objective PPO（2026-11-17）

`graph_ppo.py` 新增 `reward_mode=terminal_objective`：中间 reward=0，终止用 `-scalar_objective/1000`，直接对齐最终 verified 目标。

30 iter / 8 ep，从 `bc_model_graph_alns.pt` 继续：

- 12×4/7：2586→**136**；16×4/6：21016→**14967**；16×4/7：20790→17640
- 但 20×4 seed6/20 仍 invalid；best validation score=inf，模型选择失效
- 整体仍不胜 ALNS；20×4 无改善

结论：最终目标奖励能改善部分 seed 的目标，但没解决 20×4 validity，端到端仍未成型。产物：`ppo_model_graph_alns_obj.pt`。

### Validity-aware best selection（2026-11-17）

PPO 的 `eval_policy` 改为 `mean objective + invalid_penalty × invalid_count`，不再让一个 invalid 把 score 变成 inf。重跑 terminal objective：

- BC score 109212；best 108813（小幅改善）
- best 行：12×4/7 136、16×4/6 12304、16×4/7 15450
- 20×4 仍 3 个 invalid（seed6/7/20），`all_best_valid=false`

结论：validity-aware 选择有效，但瓶颈已转向“env 动作空间允许 replay 判非法的动作”，不是奖励/模型选择。产物：`ppo_model_graph_alns_obj_valid.pt`。

### Strict capacity masking（2026-11-17）

在 `DispatchEnv` 动作枚举阶段加入 outlet G / parking B 预检：

- `_outlet_ok`：新卷加工会让 outlet live ≥ capacity 时不生成 machine 动作
- `_parking_ok`：B 停车已满时不生成 origin=B 的 vehicle 动作

结果：20×4 seed6/7/20 从 invalid 变 **valid**；12/12 eval rows valid，`all_best_valid=true`。best score **16186**（BC 18323）。

但目标仍差：

- 20×4：44768/49096/13776 vs ALNS 20810/10646/12098
- 16×4：23425/34061/25594 vs ALNS 2158/3854/22988
- 12×4：150/2558/397 vs ALNS 151/158/167

结论：合法性已解决，剩余是 objective gap。产物：`ppo_model_graph_alns_filtered.pt`。

### Filtered ALNS-expert BC + PPO v2（2026-11-17）

严格容量过滤后重新收集 ALNS 专家轨迹：

- BC：train 2016 / val 1012；val accuracy **0.9091**；eval **12/12 valid**
- 50 iter terminal-objective PPO（8 ep/iter）：best score **12551.9**（BC 12674），`all_best_valid=true`
- best 行：6×2 59/66/302；12×4 137/129/379；16×4 21473/12280/34543；20×4 46927/22743/11585

对比 ALNS：

- 12×4 137/129/379 vs151/158/167：接近
- 16×4 21473/12280/34543 vs2158/3854/22988：仍差一个量级
- 20×4 46927/22743/11585 vs20810/10646/12098：仍差

结论：validity 与 12×4 已接近 ALNS；16×4/20×4 objective gap 仍是主问题。产物：`bc_model_graph_alns_filtered.pt`、`ppo_model_graph_alns_filtered_v2.pt`。

### Best-of-N sampled graph policy（2026-11-17）

`scripts/eval_rl_graph_bestofn.py`：同一实例采样 N 条 DRL 轨迹，全部 replay 验证，取 verified objective 最好的。

N=32：

- 12×4：6 129、7 132、20 124 vs ALNS 151/158/167 —— **三 seeds 全胜**
- 16×4：16153/11797/23887 vs 2158/3854/22988
- 20×4：33372/20548/5041 vs 20810/10646/12098 —— seed20 胜

N=64：

- 16×4 6 15181、7 13250、20 22690（seed20 胜 22988）
- 20×4 6 35554、7 14736、20 7718（seed20 胜）

N=256（16×4/20×4 seed6/7）：

- 16×4 6 14215、7 11314
- 20×4 6 29499、7 12569
- 仍不胜 ALNS

结论：best-of-N 让 12×4 全面反超；16×4/20×4 只有 seed20 反超，hard seeds 即使 N=256 仍差。产物：`graph_bestofn*.json`。

### v2 ALNS-expert + Best-of-N（2026-11-17/18）

用 4-iter ALNS 专家重训 filtered BC（val0.913、12/12 valid），再 50 iter PPO；best score **11462**、all valid。

Best-of-N：

| case | N | DRL seed6/7/20 | ALNS |
|---|---:|---|---|
| 12×4 | 32 | 129/132/124 | 151/158/167 |
| 20×4 | 64 | 29743/13769/6263 | 34362/10162/7742 |
| 20×4 | 256 | 30715/8203/7231 | 34362/10162/7742 |
| 16×4 | 256 | 11301/11078/20046 | 2394/3108/8463 |

结论：**12×4 全胜、20×4 三 seeds 全胜 ALNS；16×4 仍差**。产物：`ppo_model_graph_alns_v2.pt`、`graph_bestofn32_v2/64_v2/256_v2.json`。

### 16×4 专用 8-iter 专家（2026-11-18）

16×4 跑 8-iter ALNS（ruin3）后专家明显更强：seed6 2394→**1181**、seed7 3108→3607、seed20 8463；seed2 5075、seed5 2144。

但 16×4 专用 filtered BC（val0.873、3/3 valid）→50 iter PPO best **24224**，比混合 v2（11462）差。N256 为 16148/10351/21447，仍远差 ALNS 2394/3108/8463。

结论：16×4 的 gap 不是专家不够，而是学生/搜索仍学不到 ALNS 的全局结构；专用训练反而过拟合 16×4 验证。16×4 仍是硬边界。

产物：`alns_orders_16x4_v3.json`、`bc_model_graph_16x4_v3.pt`、`ppo_model_graph_16x4_v3.pt`、`graph_bestofn256_16x4_v3.json`。

### 16×4 beam ALNS（2026-11-18）

`scripts/eval_beam_alns.py`：每层保留 4 个 priority 状态，用 DRL top-8 候选 ruin pair 扩展，跑 4 层。

16×4：

- seed6 **1191** vs ALNS 8-iter 1181（几乎打平，仍差 10）
- seed7 5301 vs 3607
- seed20 9420 vs 8463

结论：beam 能让 seed6 接近 ALNS，但 seed7/20 仍差；16×4 仍是硬边界。产物：`beam_alns_16x4.json`。

### MCTS-ALNS（2026-11-18）

`scripts/eval_mcts_alns.py`：节点=priority 状态，动作=ruin pair，prior=DRL policy，rollout=ALNS repair，PUCT。

16×4，96 simulations / 4 roots / top12 pairs：

| seed | MCTS | ALNS 8iter | 结果 |
|---:|---:|---:|---|
| 0 | invalid | 13066 | 起点不可复现 |
| 1 | **4826** | 5806 | 胜（c_puct2.0/128sims） |
| 2 | 4805 | 5075 | 胜 |
| 3 | 3840 | 7716 | 胜 |
| 4 | 5054 | 4813 | 负 |
| 5 | 1683 | 2144 | 胜 |
| 6 | 1179 | 1181 | 胜 |
| 7 | 2856 | 3607 | 胜 |
| 8 | 6774 | 11372 | 胜 |
| 9 | 208 | 207 | 负（192sims仍差1） |
| 20 | 7734 | 8463 | 胜 |

合计：**8胜2负1无效**（10 个可评估 seeds）。seed4 5054 vs4813（192sims仍未翻），seed9 208 vs207（差1）；seed0 的 ALNS/heuristic/graph order 重新 evaluate 均 invalid，随机 200 个 priority 也无 valid start，判定不可启动；rng-offset=1 的第二棵 MCTS 树对 seed4/9 也无改善（5054/222）。MCTS 是 16×4 上目前最好的结构性结果，8/10。

产物：`mcts_alns_16x4_96.json`、`mcts_alns_16x4_9seeds.json`。

### Uniform-prior MCTS 消融（2026-11-20，关键结论）

同配置（96 sims × 4 roots）把 learned prior 换成 uniform（`--uniform-prior`，
等数量候选、等先验），16×4 全部 10 个可评估 seeds：

| seed | uniform | learned（96/4） | ALNS 8iter | U vs ALNS |
|---:|---:|---:|---:|---|
| 0 | — | invalid | 13066 | 无 valid start |
| 1 | **4826** | 7742 | 5806 | W |
| 2 | **4805** | invalid | 5075 | W |
| 3 | **2868** | 3840 | 7716 | W |
| 4 | **4807** | 5054 | 4813 | W |
| 5 | **1683** | 1683 | 2144 | W |
| 6 | **216** | 1179 | 1181 | W（大幅） |
| 7 | **2856** | 2856 | 3607 | W |
| 8 | **8453** | invalid | 11372 | W |
| 9 | 213 | 211 | 207 | L（−6） |
| 20 | **7734** | 7734 | 8463 | W |

合计：**uniform 9W-1L vs ALNS**；uniform vs learned **≥5W-3T-0L**（另有 2 seeds
learned 判 invalid 而 uniform valid）。learned prior 不只无用，**主动有害**：
它把访问集中到排序为噪声的 pair 上（见 pair-value 门控 ρ≤0），浪费模拟预算，
并导致 2 个 seed 起点失效。解释与穷举 oracle 一致——该问题的局部信号有误导性，
无偏探索胜过错误先验。论文中 MCTS 的 prior 位只能写 uniform/轻偏置，
学习组件若要存在，只能以"加速"（同质量更少 sims）而非"提质"的身份出现。

产物：`mcts_alns_16x4_uniform.json`。

### Pair-value screener 门控（2026-11-20，阴性结论）

`scripts/eval_pair_value.py`：学习打分器 `V(s, ruin_pair)` 预测"从该分支出发再跑
`cont` 轮 random-ruin ALNS 后达到的最优 verified 目标"，意图替代 oracle 的
即时目标（o0）排序、廉价筛选全部 C(n,2) 候选。状态为 priority 序列，特征
复用 `features()` 13 维 + pair/状态特征（36 维），pairwise ranking loss。

标签采集：每 seed 每 case 沿 ALNS 轨迹取 3–4 个状态，每状态 10–16 个采样
ruin pair，标签 = `ruin_and_recreate` 后接 2 轮 random-ruin ALNS 的最优目标
（invalid 分支标签 = 当前目标）。

结果（留出 seeds 6/7/20，逐状态 Spearman）：

| 口径 | 6x2+12x4 | 16x4 |
|---|---:|---:|
| learned V 排序 ρ | **−0.004**（≈随机） | **−0.19**（不如随机） |
| learned top1 命中 | 4.2% | 0% |
| 即时目标 o0 排序 ρ | **0.59** | **0.65** |
| o0 top1 命中 | 45.8% | 33.3% |
| o0 vs 下游标签 ρ | 0.59 | 0.65 |

结论：**门控不通过（stop）**。两个独立读数：

1. 分支价值的下游部分不可学：在该特征与样本规模（744/120 样本）下，
   learned scorer 对"哪对 ruin 后续更好"的排序为零/负，模型过拟合训练集
   （pair_loss 0.03–0.11）。
2. 下游标签 ≈ 即时目标：o0 对下游结果的排序力已达 0.59–0.65，说明
   "多跑两步才显现的价值"在这套标签里只占约 1/3 剩余方差，可学空间小。

含义：learned-destroy / learned-ranker / learned-pair-value 三条
"学排序"路线均告失败（含本节之前全部变体）；o0 信号真实存在且免费，
但穷举贪心用它仍输 random（见 oracle 节），说明其价值被"贪心坍缩
多样性"抵消——正确用法是带温度采样而非 argmax，或交给 MCTS 的
访问统计平滑。当前最好的结构性结果仍是 **MCTS-prior（16×4 8/10）+
portfolio（逐例取 min，不劣于 ALNS）**。

产物：`pair_value_gate_12x4.json`、`pair_value_gate_16x4.json`、
`pair_value_gate_*.data.json`、`pair_value_*.pt`。

### 全量墙钟匹配实验（2026-11-20，决定性结论）

四规模 × 11 seeds（0–9,20）全矩阵，uniform-prior MCTS（96 sims × 4 roots，
top-12+4 动作）vs ALNS ruin-2 在**每 seed 各自 MCTS 实测秒数**截断的
anytime 目标。ALNS anytime 用 `--time-budget`（逐 iter 记 elapsed），
MCTS 侧补了与 run_alns 相同的 `max_feasible_fleet` 缩减（修复 seed0
起点：三个大 case 的 seed0 是 3-vehicle 实例，之前全车队评估必然失败）。

| 口径 | 6x2+12x4 (22) | 16x4 (11) | 20x4 (11) | 合计 (44) |
|---|---:|---:|---:|---:|
| MCTS vs ALNS@等墙钟 | 1W-15T-6L | 3W-1T-7L | 3W-0T-8L | **7W-16T-21L** |
| MCTS vs ALNS@8iter（旧口径） | 9W-12T-1L | 9W-1T-1L | 10W-1T-0L | 28W-14T-2L |
| portfolio{MCTS,ALNS@t} vs ALNS | 1W-21T-0L | 3W-8T-0L | 3W-8T-0L | **7W-37T-0L** |

**结论（不可再被推翻）**：MCTS 之前 9W-1L 的"胜"是预算伪影——它每 seed
花 170–900s，ALNS 8-iter 只花 2–8s。给 ALNS 同秒数（~300–800 iter）后，
ALNS 在多数有争议的 seed 上追平或反超（如 16×4 seed0 9192<13066、
seed20 5786<7734；20×4 seed8 11130<22746）。等墙钟下 MCTS 只在
16×4 seed6/7/8（216<443、2856<2860、8453<8468）与 20×4 seed1/7/9
（9436<9920、3870<4354、8952<11856）取胜，赢幅小而输幅大（最坏 −3.19）。
**portfolio 是唯一稳定说法：44/44 never-worse**，但部署口径要如实记
"两个方法各花 T 秒共 2T 后取 verified min"。

诊断一致性（三条独立证据指向同一地形特征）：
1. 穷举 oracle 贪心选即时最优 pair 反输 random（`eval_alns_oracle`）；
2. pair-value 学习器 ρ≤0（下游价值不可排序）；
3. MCTS 根 visit 分布归一化熵 **0.9917**、最大占比 13.5%——uniform
   prior 下访问均匀，visit 蒸馏路线无信号可学。

含义：该问题 ruin-recreate 地形局部信号误导性强、分支价值近乎不可
从状态特征排序。learned-prior/learned-ranker/pair-value/visit-distill
**四条"学习进搜索"路线全部证伪**；结构化树搜索对等预算 ALNS 也无
期望增益。论文的诚实主张只能是：certified search + portfolio 不劣于
ALNS（可靠性差异点），加一组系统性阴性结果（六条学习路线），而不是
任何"胜过 ALNS"的字样。

产物：`mcts_u_12x4.json`（含 6x2）、`mcts_u_16x4b.json`、`mcts_u_20x4.json`、
`visits_u_*.json`、`alns_anytime_240s.json`、`alns_anytime_520s.json`、
`alns_anytime_{16x4_rest,16x4_long,20x4_long,20x4_s1,12x4_rest}.json`、
`alns_all_8iter_timed.json`、`compare_matched_{small,16x4,20x4}.json`。

### ALNS 基线（priority-sequence ruin-recreate）

`scripts/run_alns.py`：在 heuristic 作业优先级序列上 ruin 两个作业，recreate 逐个尝试全部插入位置，用完整 `sim.run` + `replay_full` 评估；这是真 ruin-recreate，不是随机多起点。

seed9：6×2 objective **14635**、makespan90；12×4 **2082**、85；16×4 **223**、100；全部 valid。

9 个 16×4 seeds（10/11/13/14/15/17/18/19/20，3 iter）：
- 6×2 9/9 valid，mean objective **345**，mean makespan75.67
- 12×4 7/9 valid，mean objective **1540.14**，mean makespan87.86
- 16×4 7/9 valid，mean objective **11528.71**，mean makespan106.43
- 初始 priority schedule 在部分 seeds 上 invalid；已加 valid-start 修复：先用默认规则/活跃车队的 replay-valid 解提取加工顺序，再进入 ALNS。
- 修复测试：12×4 seeds11/14/15 valid；16×4 seeds11/14/15 用 **priority-only 修复**（release/product 静态序 + swap/rotate）valid，但 objective 29–36k。
- 加 simulated-annealing 接受（ruin3、15 iter、T=3000）后：seed11 29744、seed14 28778、seed15 **12315**；只有 seed15 明显改善，11/14 仍差。
- 产物：`alns_16x4_9seeds.json`、`alns_startfix_test.json`、`alns_priority_repair.json`、`alns_priority_repair_long.json`、`alns_sa_16x4.json`

结论：ALNS 在 6×2/12×4/16×4 上明显强于 Graph PPO 与 DQN，DRL 当前不是 SOTA；论文必须报 ALNS，且解释 valid rate/起点依赖。

### M4/M5 代理门控

`artifacts/rl/m4_m5_gates.json`：

- 状态数：208；平均候选数：2.17
- M4 expert-action coverage：**1.0**（proxy；候选集包含 heuristic 动作，但不等于 CP 最优动作覆盖）
- M5 flat transformer：top1 **0.9087**，top3 0.9808，random top1 0.6991，top1 gain **0.2095**
- M5 graph（anchored）：top1 **0.8894**，top3 0.9712，top1 gain **0.1903**
- rollout-value 门控（每 case/seed 6 个状态，共 18 个）：M4 候选可行性覆盖 **1.0**；oracle top1 flat **0.6667**、graph **0.6111**、random **0.5963**；status `proxy_pass`。
- 结论：proxy 通过；真正的 M4/M5 仍需要 CP 最优动作标签，rollout-value 只是有限步代理。

### CP 派生动作标签（6×2 prototype）

`scripts/run_cp_action_labels.py` 解 6×2 seed8 CP（OPTIMAL），把 CP schedule 的
job/machine 与 trip/vehicle 身份映射到 heuristic 状态：

- 34 个状态中只有 **10 个**能匹配到候选集里的 CP 动作，coverage **0.294**
- CP 动作 top1：flat **0.7**、graph **0.7**
- 结论：当前**候选动作集覆盖不到 CP 动作**，M4 CP 门控不能判通过；这不是正式 CP 最优动作 oracle，但足以暴露候选生成缺口。
- 已尝试 `future_shifts`：未来机器班次、忙机排程、不同合批前缀；heuristic-state coverage 仍 0.294，未重训模型 CP top1 降到 0.4。
- CP-compatible 轨迹（6×2 seed8，`future_shifts`，等到下一个 CP 事件）：31 状态，14 个 CP-due 状态，coverage **1.0**，CP 轨迹走完、replay valid，U3=40（CP 最优36）。这说明候选集在 CP 轨迹上可以覆盖，但只有 14 个标签。
- CP-BC 原型扩到 6×2 seeds0-15 训练、16/17 验证（212/25 样本，时间一致性过滤）：train accuracy **0.627**，val **0.32**；M5 仍然没起来。样本少、CP 状态不一致，不能当正式门控。
- rollout-value 口径扩到 60 状态（每 case/seed 20）：候选可行性覆盖1.0；oracle top1 flat **0.6333** / graph **0.6500** / random **0.6226**；graph 略高于 random，但增益很小，仍只能算 proxy。产物 `m4_m5_gates_rollout20.json`。
- 产物：`cp_action_labels_6x2.json`、`cp_action_labels_6x2_future2.json`、`cp_action_labels_6x2_cp_prefix.json`、`bc_model_cp.pt`

### 多 seed 统计

`scripts/run_rl_stats.py` 产出 `artifacts/rl/ci_16x4_9seeds.json`。结论必须按配对差值报告：

- PPO−heuristic 目标：−1482.33，95% CI [−4680.63, +1715.96]，**不显著**
- guardrail−heuristic 目标：−2694.22，95% CI [−4964.15, −424.29]，**显著**
- PPO−heuristic makespan：−2.44，95% CI [−4.54, −0.35]，**显著**

## 当前判断（2026-11-20 全量实验后修订）

- **学习进搜索的四条路线全部证伪**：BC/PPO 端到端、learned ruin、operator
  selection、pair-value 筛选（ρ≤0）、learned MCTS prior（有害）、visit
  蒸馏（visit 熵 0.99，无信号）。任何"learned X beats ALNS"都不能写。
- **结构化搜索也无期望增益**：uniform-prior MCTS 在等墙钟下 44 组对比
  7W-16T-21L 输于 ALNS；旧口径"9W-1L"是 MCTS 每 seed 多花 30–100 倍
  时间的伪影。论文不能主张任何方法胜过 ALNS。
- **唯一稳定可写的实证**：portfolio{MCTS@T, ALNS@T} 取 verified min，
  44/44 never-worse（7W-37T-0L）；代价是 2T 总预算，需如实记账。
- 真实差异化资产仍是**独立 replay 认证 + 这组系统性阴性结果**：
  该问题地形使局部信号误导学习（oracle 贪心<random、pair-value ρ≤0、
  visit 平熵三条独立证据），这一"何时结构无效"的刻画本身有发表价值。
- Random-nonwait 与 ALNS@预算仍是强基线；论文报目标+makespan+秒数三线。
- M4/M5 是代理门控，不能冒充 CP 标签门控。
- 早期 PPO/BC 记录保留见下文各节；下述"下一步"中已过时的条目以本节为准。

## 产物

- `artifacts/rl/bc_model_transformer_v3.pt`
- `artifacts/rl/ppo_model_transformer_v3.pt`
- `artifacts/rl/bc_model_graph.pt`
- `artifacts/rl/ppo_model_graph.pt`
- `artifacts/rl/m4_m5_gates.json`
- `artifacts/rl/baseline_suite.json`

## 下一步

1. Graph PPO 稳定化：更小学习率、更多 BC warm start、valid-only 过滤或 KL 约束。
2. 真正的 M4/M5：用 CP-SAT 最优动作标签；rollout-value 代理已跑，但不能替代 CP 标签。
3. 扩 16×4 留出 seeds；单 seed 的 2636 不能当泛化结论。
4. 补 DQN/ALNS 基线与消融（无图/无掩码/无BC/无guardrail）。
5. 把 raw、verified、guardrail、M4/M5、基线表写进论文实验节。
## E2 解耦提案实验（scripts/eval_decoupled.py → artifacts/runs/decoupled_e2.json）

语义：三个只看局部资源的提案者（生产排机→物流装车派车→包装排程），拼合后交 replay_full 裁决；最小延迟修复仅延误冲突车次，结构性违规早退。

结果（4 case × 11 seeds = 44 组拼合方案）：
- 拼装后违规率：6x2 1/11 invalid；12x4/16x4/20x4 **33/33 = 100% invalid**；合计 34/44 (77%)。
- 违规 76 处：shared_capacity 65 (86%，含空驶腿枢纽/边独占)、other 11。
- 仅延迟修复成功率 **0%**（repair_delay_ticks 全 0，全部结构性早退）——对账不能只做时间平移。
- 裁决中立性：统一 sim 启发式自身也有 7/44 被 replay 拒（base_valid=37）——协议不认提案出处。
- 有效 6x2 行的目标 gap 符号混杂（分段贪心局部占优但全局不稳）。

坑：物流拼车的 place_coils 逐对检查会落到 2D catalog 枚举（20x4 seed5 卡 >15min）；改成解析单列可行判定（宽≤甲板宽 且 总长≤甲板长）后全量 ~90s。
