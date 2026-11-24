"""数据层：字段契约、实例生成与闭包小例（无内部业务依赖，仅依赖 paths）。

分层职责：
  - ``contract``  —— 字段存在性契约（assess_fields / read_full_schema）与换型代价查询；
  - ``generator`` —— 全模式实例生成（enrich_full_instance / generate_full_instance /
                     semi_real_instance）；
  - ``examples``  —— 闭包小例 full_instance（合成参考实例）。

模型层与验证层都从这里取数据，但数据层绝不反向依赖它们。
"""
