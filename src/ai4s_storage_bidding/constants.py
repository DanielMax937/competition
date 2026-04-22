from __future__ import annotations

BOUNDARY_FEATURE_COLUMNS: tuple[str, ...] = (
    "系统负荷预测值",
    "风光总加预测值",
    "联络线预测值",
    "风电预测值",
    "光伏预测值",
    "水电预测值",
    "非市场化机组预测值",
)

EXPECTED_COLUMNS: tuple[str, ...] = ("times", "实时价格", "power")

POWER_MW = 1000.0
BATTERY_CAPACITY_MWH = 8000.0
BLOCK_LENGTH = 8
INTERVAL_HOURS = 0.25

