# Artifacts

运行产生的证据，不是源代码：

- `verification/`：模型、证书、负控制、账本审计的 JSON 结果；
- `reports/`：字段报告、最终报告等；
- `runs/`：规模运行输出。

重跑 `scripts/run_verification.py` 与 `scripts/run_scale.py` 会更新这些文件。

- `runs/scale_run_12x4_baseline.json`：迁移前 12×4 历史证据，仅作对照；
- `runs/scale_run.json`：迁移后 U3 修正版实际运行结果（当前 12×4 失败，见 `docs/POST_REFACTOR_STATUS.md`）。

- `reports/gantt.png`：当前 6 卷 / 2 车可读版（PNG，300 dpi），同目录同名 PDF 为矢量版；
