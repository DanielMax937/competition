from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .constants import BOUNDARY_FEATURE_COLUMNS, EXPECTED_COLUMNS
from .data import load_csv, merge_training_frames, prepare_test_frame
from .model import RidgeForecastModel
from .strategy import compute_profit, optimize_frame
from .submission import validate_submission, write_submission

ALPHA_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)


def _split_by_day(df: pd.DataFrame, val_ratio: float = 0.2) -> tuple[pd.DataFrame, pd.DataFrame]:
    frame = df.copy()
    frame["date"] = pd.to_datetime(frame["times"]).dt.normalize()
    dates = pd.Index(sorted(frame["date"].unique()))
    if len(dates) < 2:
        return frame.drop(columns=["date"]).reset_index(drop=True), frame.drop(columns=["date"]).iloc[0:0]
    split = max(1, int(len(dates) * (1.0 - val_ratio)))
    train_dates = set(dates[:split])
    val_dates = set(dates[split:])
    train = frame[frame["date"].isin(train_dates)].drop(columns=["date"]).reset_index(drop=True)
    val = frame[frame["date"].isin(val_dates)].drop(columns=["date"]).reset_index(drop=True)
    return train, val


def tune_alpha(
    train_df: pd.DataFrame,
    *,
    target_col: str = "A",
    candidate_alphas: tuple[float, ...] = ALPHA_GRID,
) -> tuple[float, float]:
    train_part, val_part = _split_by_day(train_df)
    best_alpha = candidate_alphas[0]
    best_score = float("-inf")
    for alpha in candidate_alphas:
        model = RidgeForecastModel(alpha=alpha).fit(train_part, target_col=target_col)
        preds = model.predict(val_part)
        val_like = val_part[["times"] + [c for c in val_part.columns if c.endswith("预测值")]].copy()
        submission = build_submission_frame(val_like, preds)
        score = evaluate_submission(submission, val_part[["times", target_col]].copy())
        if score > best_score:
            best_alpha = alpha
            best_score = score
    return best_alpha, best_score


def train_and_predict(
    train_feature_path: str | Path,
    train_label_path: str | Path,
    test_feature_path: str | Path,
    *,
    alpha: float = 10.0,
) -> tuple[pd.DataFrame, RidgeForecastModel]:
    train_feature_df = load_csv(train_feature_path)
    train_label_df = load_csv(train_label_path)
    train_df = merge_training_frames(train_feature_df, train_label_df)

    test_df = prepare_test_frame(load_csv(test_feature_path))

    model = RidgeForecastModel(alpha=alpha).fit(train_df, target_col="A")
    predicted_prices = model.predict(test_df)
    submission = optimize_frame(test_df, predicted_prices)
    validate_submission(submission)
    return submission, model


def train_and_predict_with_tuning(
    train_feature_path: str | Path,
    train_label_path: str | Path,
    test_feature_path: str | Path,
    *,
    candidate_alphas: tuple[float, ...] = ALPHA_GRID,
) -> tuple[pd.DataFrame, RidgeForecastModel, float, float]:
    train_feature_df = load_csv(train_feature_path)
    train_label_df = load_csv(train_label_path)
    train_df = merge_training_frames(train_feature_df, train_label_df)
    best_alpha, validation_score = tune_alpha(train_df, candidate_alphas=candidate_alphas)
    submission, model = train_and_predict(
        train_feature_path,
        train_label_path,
        test_feature_path,
        alpha=best_alpha,
    )
    return submission, model, best_alpha, validation_score


def build_submission_frame(test_df: pd.DataFrame, predicted_prices: np.ndarray) -> pd.DataFrame:
    prepared = prepare_test_frame(test_df)
    return optimize_frame(prepared, predicted_prices)


def evaluate_submission(submission_df: pd.DataFrame, actual_price_df: pd.DataFrame) -> float:
    submission_df = submission_df.copy()
    actual_price_df = actual_price_df.copy()
    submission_df["times"] = pd.to_datetime(submission_df["times"])
    actual_price_df["times"] = pd.to_datetime(actual_price_df["times"])
    merged = pd.merge(submission_df, actual_price_df, on="times", how="inner")
    merged = merged.sort_values("times").reset_index(drop=True)
    merged["date"] = pd.to_datetime(merged["times"]).dt.date
    scores = []
    for _, group in merged.groupby("date", sort=True):
        scores.append(compute_profit(group["A"].to_numpy(), group["power"].to_numpy()))
    return float(np.mean(scores)) if scores else 0.0


def save_submission(submission_df: pd.DataFrame, output_path: str | Path = "output.csv") -> Path:
    return write_submission(submission_df, output_path)
