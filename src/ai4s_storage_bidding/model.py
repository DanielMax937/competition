from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .constants import BOUNDARY_FEATURE_COLUMNS


def _numeric_series(df: pd.DataFrame, column: str) -> np.ndarray:
    if column not in df.columns:
        return np.zeros(len(df), dtype=float)
    return pd.to_numeric(df[column], errors="coerce").fillna(0.0).to_numpy(dtype=float)


def design_matrix(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    times = pd.to_datetime(df["times"])
    hour = times.dt.hour.to_numpy(dtype=float)
    minute = times.dt.minute.to_numpy(dtype=float)
    dayofweek = times.dt.dayofweek.to_numpy(dtype=float)
    month = times.dt.month.to_numpy(dtype=float)
    slot = hour * 4.0 + minute // 15.0

    features: list[np.ndarray] = [
        np.ones(len(df), dtype=float),
        hour / 23.0,
        minute / 45.0,
        dayofweek / 6.0,
        month / 12.0,
        slot / 95.0,
        np.sin(hour * 2.0 * np.pi / 24.0),
        np.cos(hour * 2.0 * np.pi / 24.0),
        np.sin(dayofweek * 2.0 * np.pi / 7.0),
        np.cos(dayofweek * 2.0 * np.pi / 7.0),
        np.sin(month * 2.0 * np.pi / 12.0),
        np.cos(month * 2.0 * np.pi / 12.0),
    ]
    names = [
        "bias",
        "hour",
        "minute",
        "dayofweek",
        "month",
        "slot",
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
    ]

    for column in BOUNDARY_FEATURE_COLUMNS:
        features.append(_numeric_series(df, column))
        names.append(column)

    return np.column_stack(features), names


@dataclass
class RidgeForecastModel:
    alpha: float = 10.0
    coef_: np.ndarray | None = field(default=None, init=False, repr=False)
    feature_names_: list[str] = field(default_factory=list, init=False, repr=False)
    target_mean_: float = field(default=0.0, init=False, repr=False)

    def fit(self, df: pd.DataFrame, target_col: str = "A") -> "RidgeForecastModel":
        frame = df.copy()
        frame[target_col] = pd.to_numeric(frame[target_col], errors="coerce")
        frame = frame.dropna(subset=[target_col])
        x, feature_names = design_matrix(frame)
        y = frame[target_col].to_numpy(dtype=float)
        xtx = x.T @ x
        ridge = np.eye(xtx.shape[0], dtype=float) * self.alpha
        ridge[0, 0] = 0.0
        self.coef_ = np.linalg.solve(xtx + ridge, x.T @ y)
        self.feature_names_ = feature_names
        self.target_mean_ = float(np.mean(y)) if len(y) else 0.0
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("Model is not fitted.")
        x, feature_names = design_matrix(df)
        if feature_names != self.feature_names_:
            raise RuntimeError("Feature mismatch between fit and predict.")
        pred = x @ self.coef_
        return pred.astype(float, copy=False)

