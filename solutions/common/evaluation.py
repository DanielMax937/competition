"""Evaluation and submission generation utilities."""

from typing import Callable

import numpy as np
import pandas as pd

from .constants import SLOTS_PER_DAY
from .strategy import compute_profit, schedule_from_prices


def evaluate_predictions(
    val_df: pd.DataFrame,
    predicted_prices: np.ndarray,
    strategy_fn: Callable | None = None,
) -> tuple[float, list[float]]:
    """Evaluate daily average revenue on a validation set with actual prices."""
    if strategy_fn is None:
        strategy_fn = schedule_from_prices
    val_df = val_df.copy()
    val_df["predicted_price"] = predicted_prices
    val_df["date"] = val_df["times"].dt.normalize()

    daily_profits: list[float] = []
    for _, group in val_df.groupby("date", sort=True):
        if len(group) != SLOTS_PER_DAY:
            continue
        pred_prices = group["predicted_price"].values
        actual_prices = group["A"].values
        power = strategy_fn(pred_prices)
        profit = compute_profit(actual_prices, power)
        daily_profits.append(profit)

    if not daily_profits:
        return 0.0, []
    return float(np.mean(daily_profits)), daily_profits


def generate_submission(
    test_df: pd.DataFrame,
    predicted_prices: np.ndarray,
    strategy_fn: Callable | None = None,
) -> pd.DataFrame:
    """Generate a submission DataFrame with times, predicted price, and power."""
    if strategy_fn is None:
        strategy_fn = schedule_from_prices
    result = test_df[["times"]].copy()
    result["实时价格"] = predicted_prices
    result["power"] = 0.0
    result["date"] = result["times"].dt.normalize()

    for _, group in result.groupby("date", sort=True):
        if len(group) != SLOTS_PER_DAY:
            continue
        idx = group.index
        pred_prices = group["实时价格"].values
        power = strategy_fn(pred_prices)
        result.loc[idx, "power"] = power

    return result[["times", "实时价格", "power"]]
