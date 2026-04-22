"""Shared constants for all solutions."""

BOUNDARY_FEATURE_COLUMNS = (
    "系统负荷预测值",
    "风光总加预测值",
    "联络线预测值",
    "风电预测值",
    "光伏预测值",
    "水电预测值",
    "非市场化机组预测值",
)

EXPECTED_COLUMNS = ("times", "实时价格", "power")

POWER_MW = 1000.0
BATTERY_CAPACITY_MWH = 8000.0
BLOCK_LENGTH = 8  # 8 × 15min = 2 hours
INTERVAL_HOURS = 0.25
SLOTS_PER_DAY = 96
ENERGY_PER_CYCLE = POWER_MW * BLOCK_LENGTH * INTERVAL_HOURS  # 2000 MWh
MAX_CYCLES = int(BATTERY_CAPACITY_MWH / ENERGY_PER_CYCLE)  # 4
