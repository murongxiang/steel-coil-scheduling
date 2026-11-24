# Data

- `synthetic/`：由 `steel_coil_scheduling.data_contract.schema_full` 生成的 full-schema 合成实例（provenance: synthetic）。
- `raw/`：真实/半真实输入预留目录；当前未接入。
- 代码不得把数据字段缺失静默默认为 0/空；统一走 `schema_full.read_full_schema` 的 `NOT_ASSESSED` 报告。
- 生成物不要提交到代码目录；重跑 `python3 -m steel_coil_scheduling.data_contract.schema_full` 即可重建。

## Templates

`data/templates/*.csv` 是精简后的输入模板；字段说明见 `docs/DATA_DICTIONARY.md`。
