from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .constants import BLOCK_LENGTH, INTERVAL_HOURS, POWER_MW


@dataclass(frozen=True)
class CyclePlan:
    charge_start: int | None
    discharge_start: int | None
    profit: float


def _block_profit(prices: np.ndarray, charge_start: int, discharge_start: int) -> float:
    charge = prices[charge_start : charge_start + BLOCK_LENGTH].sum()
    discharge = prices[discharge_start : discharge_start + BLOCK_LENGTH].sum()
    return float((discharge - charge) * POWER_MW * INTERVAL_HOURS)


def optimize_daily_cycle(prices: np.ndarray) -> CyclePlan:
    prices = np.asarray(prices, dtype=float)
    if len(prices) != 96:
        raise ValueError("Expected 96 prices for one day.")

    best = CyclePlan(None, None, 0.0)
    for charge_start in range(0, 96 - BLOCK_LENGTH + 1):
        for discharge_start in range(charge_start + BLOCK_LENGTH, 96 - BLOCK_LENGTH + 1):
            profit = _block_profit(prices, charge_start, discharge_start)
            if profit > best.profit:
                best = CyclePlan(charge_start, discharge_start, profit)
    return best


def schedule_from_prices(prices: np.ndarray) -> np.ndarray:
    plan = optimize_daily_cycle(prices)
    power = np.zeros(96, dtype=float)
    if plan.charge_start is None or plan.discharge_start is None:
        return power
    power[plan.charge_start : plan.charge_start + BLOCK_LENGTH] = -POWER_MW
    power[plan.discharge_start : plan.discharge_start + BLOCK_LENGTH] = POWER_MW
    return power


def compute_profit(actual_prices: np.ndarray, power: np.ndarray) -> float:
    actual_prices = np.asarray(actual_prices, dtype=float)
    power = np.asarray(power, dtype=float)
    if len(actual_prices) != len(power):
        raise ValueError("Price and power arrays must have the same length.")
    return float(np.sum(actual_prices * power) * INTERVAL_HOURS)


def optimize_frame(test_df: pd.DataFrame, predicted_prices: np.ndarray) -> pd.DataFrame:
    frame = test_df.copy().reset_index(drop=True)
    frame["实时价格"] = np.asarray(predicted_prices, dtype=float)
    frame["power"] = 0.0
    for _, indexer in frame.groupby(frame["times"].dt.normalize(), sort=True).groups.items():
        day_prices = frame.loc[indexer, "实时价格"].to_numpy(dtype=float)
        frame.loc[indexer, "power"] = schedule_from_prices(day_prices)
    return frame[["times", "实时价格", "power"]]
