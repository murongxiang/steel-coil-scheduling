# CLOSURE_SCOPE：模型闭合的有限类 X（定死边界）

本文是"模型闭合"的唯一判据来源。闭合 = 在下述有限类 X 上，C1-C13 全部为 unified_full 硬约束、独立回放可拒绝违反者、因果 U3 进目标、账本声明类内无非绿状态。**闭合不要求真实工厂数据，不要求 40×6 求解，不要求性能结论。**

## 1. 时间与区间语义

- 时间为非负整数刻度。参考实现 1 tick = 5 分钟；刻度本身是抽象整数，单位只影响数值大小不影响结构。
- 所有占用为半开区间 $[s, e)$：端点相接可并行（如卸毕 e 与下一占用 s=e 不冲突）。
- 评价视界 $H$ 与延续终界 $U$：订单完成按 $[0,H]$ 截尾评价（C13），车辆/资源时间线延伸至 $U$。
- 装载时长固定 1 tick、卸载时长固定 1 tick（有限动作原子）；缓冲暂存、停车等待为可变长度区间。

## 2. 有限运动模板集 Π

参考拓扑下 Π 由三条路线模板构成（每条给出车头分段轨迹、冲突区占用、时长）：

| 模板 | 路径 | 时长 | 冲突区占用 |
|---|---|---|---|
| G→P | edge:G>X(4) → hub:X(1) → edge:X>P(3) | 8 | hub:X |
| B→P | edge:B>X(3) → hub:X(1) → edge:X>P(2) | 6 | hub:X |
| G→B | edge:G>X(4) → hub:X(1) → edge:X>B(2) | 7 | hub:X |

空驶模板集 = 同三条模板的反向/任意端点组合（`_route2(src,dst)` 枚举有限端点对），进 Π。**拓扑声明：单共享枢纽（hub:X）。全部载货与空驶腿都经过 hub:X，枢纽互斥即下游汇流互斥。Π 内不含并行车道对，变道动作在 X 中不存在**。若真实场景有多车道/枢纽后汇流，需扩 Π 并重开 C11 的汇流/变道项；这属于类 X 之外。

## 3. 有限二维装载目录 Λ_v

- 甲板为矩形网格：`deck_width × deck_length` 整数格。
- 朝向集合 Ω = {0°, 90°, 180°, 270°, 45°}（有限）。
- 放置坐标为旋转足迹外接框（AABB）左下角，网格步长 1。
- Λ_v 由 `catalog_gen.generate` 枚举全有限域（AABB 网格 × Ω），每个候选经 `layout_certificate`（边界/SAT 不重叠/兼容/重心）认证，VALID 才入目录；数值裕度内的候选标 UNVERIFIED 并排除。`completeness_proof` 证明该目录在声明域内 sound + complete。
- **目录外的放置不在 X 内**；支撑/绑扎在平甲板假设下由"边界内 + 足迹接触甲板"退化满足，非平甲板（鞍座等）不在 X 内。

## 4. 字段与单位口径

`schema_full.read_full_schema` 逐项检查下列字段，缺失即 NOT_ASSESSED，绝不默认值：

- 钢卷：product、spec、surface、mass、width、length、height、center_of_gravity、mixing_class、order。
- 车辆：initial、max_load、deck_width、deck_length、body_length、vehicle_width、turn_capability、safe_gap、speed_factor。
- 道路：source、destination、duration、lane_width、clearance、length、conflict_zones、turn_radius、allowed_envelope。
- 设备：processing_time（逐设备）、changeover 矩阵、initial_product。
- 库存：唯一 id、product/spec/surface（三维兼容）、site。
- 容量类：parking/dock/outlet/inlet/buffer/reception（容量与单位口径：默认卷数；reception_time 明确）。
- 检修：设备（machine:id）、车辆（vehicle:id）、道路（road_maintenance）三类日历，资源 × 区间。
- 订单：release、due、weight、kappa（逐单）、jobs 多卷。

## 5. 数据 provenance

- `schema_full.semi_real_instance` 是 **合成生成器**：数值取自公开钢卷物流口径（卷重 8-25t、宽 0.8-1.6m、平板 3m×12m、1 tick=5min），字段齐全、单位一致，`provenance: synthetic`。
- 它不冒充真实工厂数据。真实数据接入属于闭合之后的独立工作。
- 旧小例（`full_instance`）缺 full-schema 字段的，账本按 NOT_ASSESSED 报告，不做静默升级。

## 6. 分级实例（闭合判据 vs 性能边界）

| 级别 | 规模 | 用途 |
|---|---|---|
| closure | 4-6 卷 / 2-4 车 | 闭合与全部负控制（必须全绿） |
| throughput | 12×4 / 16×4 | "全链路能跑通"证据（须 FEASIBLE + 回放有效） |
| scale-boundary | 40×6 | 只记录为搜索预算边界（`scale_run.json`），**不进入闭合判据** |

> **一句话记住本文的作用**：这份文件是**唯一**的边界判据来源。
> 说"我们做完了"时，意思永远是"在下面这个有限类 X 里闭合了"，**不是**"真实工厂能跑了"、
> **不是**"40×6 解出来了"、**不是**"性能最优"。

## 7. 闭合判据（验收清单）

七条要**同时**成立才算闭合，缺一条就是没闭合：

1. C1-C13 每条在 unified_full 有 CP 硬约束；
2. 每条约束有独立回放 token，且有一个"违反排程被 replay 拒绝"的负控制；
3. 因果 U3 = α·W_traffic + β·W_dock + γ·B_machine + δ·T_move 进目标，各层 [0,H] 截取，无自由残差；
4. `unified_full_verification.all_pass = true`，无硬编码 True；
5. `ledger_audit` 通过（token + 执行 + 负控制三口径）；
6. 账本声明类内只有 VALID；唯一允许的 REDUCED 是全列等价前提（不属于本次闭合范围，已声明）；
7. Λ_v 在声明域内 sound+complete。

**白话版**：每条约束都得有"模型里的硬约束 + 回放里的独立检查 + 一条故意违反它的负控制"这样三件套；
`all_pass` 不能是写死的 True；账本里除那 1 条已声明的类外前提，其余必须是 VALID。

## 8. 明确不在闭合范围

以下东西**不要**当成我们的贡献来写，也不要指望它们绿：

- 真实工厂数据接入；
- 40×6 求解与任何性能/最优性结论；
- DRL / 在线策略（ROADMAP_PRE_DRL 第 4 步之后）；
- 多车道、变道、枢纽后多级汇流（需扩 Π 重开 C11 子项）；
- 非平甲板支撑/绑扎证书；
- 连续时间（X 为整数时间）。

> 加了"范围外"的东西就要**扩 Π 并重开对应子项**，不能靠口头说"差不多等价"糊过去。
