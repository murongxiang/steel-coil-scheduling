# Post-refactor status

> **中文导读（2026-11-25 补）**
>
> 本文只回答一个问题：**重构之后，当前这份代码到底绿不绿？**
>
> 三句话概括：
> 1. 小规模闭合检查 **全绿**——`run_unified` 出 `OPTIMAL` 且 `all_pass=true`；独立核验、
>    因果归因、装载目录、15 条负控制、账本审计全部通过（30 VALID / 1 REDUCED，
>    那 1 条 REDUCED 是我们自己声明的"类外前提"，不算失败）。
> 2. 12×4 的吞吐实验**复查通过**——之前记录的 U3 回归在当前 checkout 上**复现不出来**了，
>    `FEASIBLE`、`replay_valid=true`、`all_pass=true`、15 车次、完成 6 单。
> 3. 40×6 **不是绿的，也不声称绿**——它只是"固定预算下搜不到"的边界记录，不是求解结论。
>
> 提醒：本文日期是 2026-11-16，**早于** 11-24 的 CP↔replay 一致性攻坚。最新的对口状态请以
> `docs/CURRENT_ROUTE.md` 与项目待办为准。

Refactor completed: code under `src/steel_coil_scheduling/`, synthetic data under `data/`, generated evidence under `artifacts/`, docs under `docs/`, old pilot/results under `legacy/`.

重构完成后的目录口径：代码在 `src/steel_coil_scheduling/`，合成数据在 `data/`，
证据产物在 `artifacts/`，文档在 `docs/`，旧的 pilot 代码与结果在 `legacy/`。

## Verified after refactor

重构后已验证：

- `python3 scripts/run_unified.py` — `OPTIMAL`, `all_pass=true`. ｜ 统一模型求得最优解，全部检查通过。
- `python3 scripts/run_verification.py` — verifier, causal, catalog, 15/15 negative controls and ledger audit all pass. ｜ 核验器、因果归因、装载目录、15/15 负控制、账本审计全部通过。
- `ledger_audit` tally: 30 VALID / 1 REDUCED (the declared out-of-scope full-column equivalence premise). ｜ 账本统计 30 VALID / 1 REDUCED，那 1 条 REDUCED 是我们自己声明在类 X 之外的"整列等价"前提。

## 2026-11-16 CP 12×4 recheck

The previously recorded U3 regression no longer reproduces on the current checkout:

之前记录的 U3 回归，在当前这份 checkout 上已经**复现不出来**了：

- Command: `python3 scripts/run_scale.py 12 4 180`
- `artifacts/runs/scale_run.json`: `FEASIBLE`, wall 180.2 s, 15 trips, 6 completed.
- `replay_valid=true`, `all_pass=true`, no replay errors. ｜ 回放合法、全部通过、无任何 replay 报错。
- `python3 scripts/run_verification.py`: all_pass=true; catalog 72 patterns / 40 templates, negative controls 15/15, ledger 30 VALID / 1 REDUCED.

Conclusion: small closure checks, the 12×4 throughput replay, and the independent
verification gates are green on the current checkout. 40×6 remains a
search-budget boundary record, not a solved/optimal claim.

结论：在当前 checkout 上，小规模闭合检查、12×4 吞吐回放、独立核验闸门**三关全绿**。
40×6 仍然只是搜索预算的边界记录，不是"求得"也不是"最优"。

## Constructive heuristic

The heuristic baseline is documented in `docs/HEURISTIC_STATUS.md`; its
9-case matrix is in `artifacts/reports/heuristic_acceptance.json` (6 formal
cases + 3 stress cases with explicit fleet fallback).

## 构造式启发式

启发式基线的细节见 `docs/HEURISTIC_STATUS.md`；9 组用例的结果矩阵在
`artifacts/reports/heuristic_acceptance.json`（6 组正式验收 + 3 组压力实例，
压力实例里触发的车队降级是显式记录在案、不是悄悄降级的）。