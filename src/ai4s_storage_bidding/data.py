from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from .constants import BOUNDARY_FEATURE_COLUMNS


def load_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(Path(path))


def parse_times(df: pd.DataFrame) -> pd.DataFrame:
    frame = df.copy()
    frame["times"] = pd.to_datetime(frame["times"])
    return frame


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    frame = parse_times(df)
    times = frame["times"]
    frame["hour"] = times.dt.hour
    frame["minute"] = times.dt.minute
    frame["dayofweek"] = times.dt.dayofweek
    frame["month"] = times.dt.month
    frame["slot"] = frame["hour"] * 4 + frame["minute"] // 15
    frame["hour_sin"] = (frame["hour"] * 2 * math.pi / 24).map(math.sin)
    frame["hour_cos"] = (frame["hour"] * 2 * math.pi / 24).map(math.cos)
    frame["dow_sin"] = (frame["dayofweek"] * 2 * math.pi / 7).map(math.sin)
    frame["dow_cos"] = (frame["dayofweek"] * 2 * math.pi / 7).map(math.cos)
    frame["month_sin"] = (frame["month"] * 2 * math.pi / 12).map(math.sin)
    frame["month_cos"] = (frame["month"] * 2 * math.pi / 12).map(math.cos)
    return frame


def ensure_numeric_columns(df: pd.DataFrame, columns: tuple[str, ...]) -> pd.DataFrame:
    frame = df.copy()
    for column in columns:
        if column not in frame.columns:
            frame[column] = 0.0
        frame[column] = pd.to_numeric(frame[column], errors="coerce").fillna(0.0)
    return frame


def merge_training_frames(feature_df: pd.DataFrame, label_df: pd.DataFrame) -> pd.DataFrame:
    feature_df = parse_times(feature_df)
    label_df = parse_times(label_df)
    merged = pd.merge(feature_df, label_df, on="times", how="inner")
    merged = add_time_features(merged)
    merged = ensure_numeric_columns(merged, BOUNDARY_FEATURE_COLUMNS)
    return merged.sort_values("times").reset_index(drop=True)


def prepare_test_frame(test_df: pd.DataFrame) -> pd.DataFrame:
    frame = add_time_features(parse_times(test_df))
    frame = ensure_numeric_columns(frame, BOUNDARY_FEATURE_COLUMNS)
    return frame.sort_values("times").reset_index(drop=True)
