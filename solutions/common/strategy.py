"""Charge/discharge strategy optimization."""

import numpy as np

from .constants import BLOCK_LENGTH, INTERVAL_HOURS, POWER_MW, SLOTS_PER_DAY


def optimize_single_cycle(
    prices: np.ndarray,
) -> tuple[int | None, int | None, float]:
    """Find the best single charge-discharge cycle for one day (96 slots)."""
    prices = np.asarray(prices, dtype=float)
    assert len(prices) == SLOTS_PER_DAY

    best_profit = 0.0
    best_charge: int | None = None
    best_discharge: int | None = None
    n = SLOTS_PER_DAY - BLOCK_LENGTH + 1

    # Precompute block sums for speed
    block_sums = np.array([prices[i : i + BLOCK_LENGTH].sum() for i in range(n)])

    for cs in range(n):
        for ds in range(cs + BLOCK_LENGTH, n):
            profit = (block_sums[ds] - block_sums[cs]) * POWER_MW * INTERVAL_HOURS
            if profit > best_profit:
                best_profit = profit
                best_charge = cs
                best_discharge = ds

    return best_charge, best_discharge, best_profit


def schedule_from_prices(prices: np.ndarray) -> np.ndarray:
    """Generate power schedule for a single day using single-cycle strategy."""
    cs, ds, profit = optimize_single_cycle(prices)
    power = np.zeros(SLOTS_PER_DAY, dtype=float)
    if cs is not None and ds is not None and profit > 0:
        power[cs : cs + BLOCK_LENGTH] = -POWER_MW
        power[ds : ds + BLOCK_LENGTH] = POWER_MW
    return power


def optimize_multi_cycle(
    prices: np.ndarray, max_cycles: int = 4
) -> tuple[np.ndarray, float]:
    """Greedy multi-cycle: pick non-overlapping profitable charge-discharge pairs."""
    prices = np.asarray(prices, dtype=float)
    assert len(prices) == SLOTS_PER_DAY
    n = SLOTS_PER_DAY - BLOCK_LENGTH + 1

    block_sums = np.array([prices[i : i + BLOCK_LENGTH].sum() for i in range(n)])

    # Collect all profitable pairs
    pairs: list[tuple[int, int, float]] = []
    for cs in range(n):
        for ds in range(cs + BLOCK_LENGTH, n):
            profit = (block_sums[ds] - block_sums[cs]) * POWER_MW * INTERVAL_HOURS
            if profit > 0:
                pairs.append((cs, ds, profit))

    if not pairs:
        return np.zeros(SLOTS_PER_DAY, dtype=float), 0.0

    # Sort by profit descending and greedily pick non-overlapping pairs
    pairs.sort(key=lambda x: -x[2])
    selected: list[tuple[int, int, float]] = []
    used_slots: set[int] = set()

    for cs, ds, profit in pairs:
        charge_slots = set(range(cs, cs + BLOCK_LENGTH))
        discharge_slots = set(range(ds, ds + BLOCK_LENGTH))
        all_slots = charge_slots | discharge_slots
        if not (all_slots & used_slots) and len(selected) < max_cycles:
            selected.append((cs, ds, profit))
            used_slots |= all_slots

    power = np.zeros(SLOTS_PER_DAY, dtype=float)
    total_profit = 0.0
    for cs, ds, profit in selected:
        power[cs : cs + BLOCK_LENGTH] = -POWER_MW
        power[ds : ds + BLOCK_LENGTH] = POWER_MW
        total_profit += profit

    return power, total_profit


def schedule_multi_cycle(prices: np.ndarray, max_cycles: int = 4) -> np.ndarray:
    """Generate power schedule for a single day using multi-cycle strategy."""
    power, _ = optimize_multi_cycle(prices, max_cycles=max_cycles)
    return power


def compute_profit(actual_prices: np.ndarray, power: np.ndarray) -> float:
    """Compute actual profit given real prices and a power schedule."""
    return float(
        np.sum(np.asarray(actual_prices) * np.asarray(power)) * INTERVAL_HOURS
    )
