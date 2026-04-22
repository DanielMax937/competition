"""Feature engineering utilities."""

import numpy as np
import pandas as pd

from .constants import BOUNDARY_FEATURE_COLUMNS


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    times = pd.to_datetime(frame["times"])
    frame["hour"] = times.dt.hour
    frame["minute"] = times.dt.minute
    frame["dayofweek"] = times.dt.dayofweek
    frame["month"] = times.dt.month
    frame["slot"] = frame["hour"] * 4 + frame["minute"] // 15
    frame["hour_sin"] = np.sin(frame["hour"] * 2 * np.pi / 24)
    frame["hour_cos"] = np.cos(frame["hour"] * 2 * np.pi / 24)
    frame["dow_sin"] = np.sin(frame["dayofweek"] * 2 * np.pi / 7)
    frame["dow_cos"] = np.cos(frame["dayofweek"] * 2 * np.pi / 7)
    frame["month_sin"] = np.sin(frame["month"] * 2 * np.pi / 12)
    frame["month_cos"] = np.cos(frame["month"] * 2 * np.pi / 12)
    frame["slot_sin"] = np.sin(frame["slot"] * 2 * np.pi / 96)
    frame["slot_cos"] = np.cos(frame["slot"] * 2 * np.pi / 96)
    return frame


BASE_FEATURE_COLUMNS = [
    "hour", "minute", "dayofweek", "month", "slot",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
    "month_sin", "month_cos", "slot_sin", "slot_cos",
] + list(BOUNDARY_FEATURE_COLUMNS)


def add_rolling_features(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    windows: tuple[int, ...] = (4, 8, 96),
) -> pd.DataFrame:
    if columns is None:
        columns = list(BOUNDARY_FEATURE_COLUMNS)
    frame = df.copy()
    for col in columns:
        if col not in frame.columns:
            continue
        for w in windows:
            frame[f"{col}_rmean_{w}"] = frame[col].rolling(w, min_periods=1).mean()
            frame[f"{col}_rstd_{w}"] = frame[col].rolling(w, min_periods=1).std().fillna(0)
    return frame


def add_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    if "系统负荷预测值" in frame.columns and "风光总加预测值" in frame.columns:
        frame["net_load"] = frame["系统负荷预测值"] - frame["风光总加预测值"]
    if "风电预测值" in frame.columns and "光伏预测值" in frame.columns:
        frame["renewable_total"] = frame["风电预测值"] + frame["光伏预测值"]
    if "系统负荷预测值" in frame.columns and "非市场化机组预测值" in frame.columns:
        frame["market_load"] = frame["系统负荷预测值"] - frame["非市场化机组预测值"]
    return frame
