"""几何层：物理证书、装载目录与运动模板（纯函数，无 model/verification 依赖）。

本包是分层架构的最底层之一，只依赖标准库与 ``paths``。模型层与验证层
都从这里取用几何谓词，从而避免 model 与 verification 之间的双向 import。

对外暴露：
  - 证书状态常量 VALID / FAIL / NOT_ASSESSED / UNVERIFIED；
  - 各物理证书（重量、2D 布局、转弯、汇流、变道、跟驰、冲突区、尾距）；
  - 区间重叠谓词 ``overlaps``；
  - 装载目录与运动模板（见 ``loading`` / ``motion`` 子模块）。
"""
from .certificates import (
    VALID,
    FAIL,
    NOT_ASSESSED,
    UNVERIFIED,
    overlaps,
    weight_certificate,
    layout_certificate,
    turn_sweep_certificate,
    merge_certificate,
    lane_change_certificate,
    following_certificate,
    conflict_zone_certificate,
    tail_clearance_certificate,
)

__all__ = [
    "VALID",
    "FAIL",
    "NOT_ASSESSED",
    "UNVERIFIED",
    "overlaps",
    "weight_certificate",
    "layout_certificate",
    "turn_sweep_certificate",
    "merge_certificate",
    "lane_change_certificate",
    "following_certificate",
    "conflict_zone_certificate",
    "tail_clearance_certificate",
]
