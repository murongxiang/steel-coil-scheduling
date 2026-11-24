# 长预算探测（2026-11-22）

| 文件 | 卷×车 | 设置 | 预算(s) | 状态 | 完成 | 车次 | 回放 | 启发式初值有效 |
|---|---:|---|---:|---|---:|---:|---:|---|
| 16x4_0_300_incumbent.json | 16×4 | incumbent | 300 | UNKNOWN | None | 0 | False | False |
| 16x4_0_300_plain.json | 16×4 | plain | 300 | UNKNOWN | None | 0 | False | None |
| 16x4_0_600_incumbent.json | 16×4 | incumbent | 600 | FEASIBLE | 4 | 24 | True | False |
| 16x4_1_300_incumbent.json | 16×4 | incumbent | 300 | UNKNOWN | None | 0 | False | True |
| 16x4_2_300_incumbent.json | 16×4 | incumbent | 300 | UNKNOWN | None | 0 | False | False |
| 20x4_0_300_incumbent.json | 20×4 | incumbent | 300 | UNKNOWN | None | 0 | False | False |
| 20x4_0_300_plain.json | 20×4 | plain | 300 | UNKNOWN | None | 0 | False | None |
| 20x4_1_300_incumbent.json | 20×4 | incumbent | 300 | UNKNOWN | None | 0 | False | True |

结论：
- 16×4 seed0 在600 s下FEASIBLE（4单、24车次、回放通过），同实例300 s仍UNKNOWN（含初值）。
- 20×4 在300 s下共3个探测（含初值）均UNKNOWN，不能据此断定20卷不可行。
- 该探测使用启发式目标上界/解提示时`restricted=false`（未限车次数），但启发式解本身未必回放有效，所以`hints_from_incumbent`按实际记录。
