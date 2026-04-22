#!/usr/bin/env python3
"""Solution 2: Recursive Lag Model

Adds historical price lag features (lag_1, lag_2, lag_4, lag_8, lag_12, lag_96) on top
of the Ridge baseline.  At prediction time prices are inferred recursively so that
each new prediction feeds back as a lag for subsequent time‑steps.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from solutions.common.data_loader import load_train_data, load_test_data, split_by_day
from solutions.common.features import add_time_features, BASE_FEATURE_COLUMNS
from solutions.common.evaluation import evaluate_predictions, generate_submission

LAGS = [1, 2, 4, 8, 12, 96]


def add_lag_features_train(df: pd.DataFrame, price_col: str = "A") -> pd.DataFrame:
    frame = df.copy()
    for lag in LAGS:
        frame[f"lag_{lag}"] = frame[price_col].shift(lag)
    return frame


def get_feature_columns() -> list[str]:
    return BASE_FEATURE_COLUMNS + [f"lag_{lag}" for lag in LAGS]


def predict_recursive(
    model: Ridge,
    df: pd.DataFrame,
    feature_cols: list[str],
    initial_prices: np.ndarray,
) -> np.ndarray:
    """Predict row‑by‑row, feeding each prediction back as lag values."""
    df = df.copy()
    price_history = list(initial_prices)
    predictions: list[float] = []

    lag_cols = [f"lag_{lag}" for lag in LAGS]
    for col in lag_cols:
        if col not in df.columns:
            df[col] = 0.0

    for i in range(len(df)):
        for lag in LAGS:
            idx = len(price_history) - lag
            df.iloc[i, df.columns.get_loc(f"lag_{lag}")] = (
                price_history[idx]
                if idx >= 0
                else (np.mean(price_history) if price_history else 0.0)
            )
        pred = float(model.predict(df.iloc[[i]][feature_cols])[0])
        predictions.append(pred)
        price_history.append(pred)

    return np.array(predictions)


def main():
    print("=" * 60)
    print("Solution 2: Recursive Lag Model")
    print("=" * 60)

    print("\n[1/5] Loading data...")
    train_all = load_train_data()
    test_df = load_test_data()
    print(f"  Train: {len(train_all)} rows, Test: {len(test_df)} rows")

    print("[2/5] Splitting train/validation by day (80/20)...")
    train_df, val_df = split_by_day(train_all, val_ratio=0.2)
    print(f"  Train: {len(train_df)} rows, Val: {len(val_df)} rows")

    print("[3/5] Engineering features...")
    train_df = add_time_features(train_df)
    train_df = add_lag_features_train(train_df)
    train_df = train_df.dropna().reset_index(drop=True)
    val_df = add_time_features(val_df)
    test_df = add_time_features(test_df)
    feature_cols = get_feature_columns()
    print(f"  Using {len(feature_cols)} features (incl. {len(LAGS)} lags)")

    print("[4/5] Tuning Ridge alpha (recursive prediction on val set)...")
    train_prices = train_df["A"].values
    best_alpha = 10.0
    best_score = float("-inf")
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        model = Ridge(alpha=alpha)
        model.fit(train_df[feature_cols], train_df["A"])
        val_preds = predict_recursive(model, val_df, feature_cols, train_prices)
        score, _ = evaluate_predictions(val_df, val_preds)
        print(f"  alpha={alpha:>8.2f}  val_daily_revenue={score:>12.2f}")
        if score > best_score:
            best_score = score
            best_alpha = alpha
    print(f"  -> Best alpha: {best_alpha}")

    print("[5/5] Retraining on full data and generating submission...")
    train_all_feat = add_time_features(train_all)
    train_all_feat = add_lag_features_train(train_all_feat)
    train_all_feat = train_all_feat.dropna().reset_index(drop=True)
    model = Ridge(alpha=best_alpha)
    model.fit(train_all_feat[feature_cols], train_all_feat["A"])

    all_prices = train_all["A"].values
    test_preds = predict_recursive(model, test_df, feature_cols, all_prices)
    submission = generate_submission(test_df, test_preds)

    output_path = Path(__file__).parent / "output.csv"
    submission.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"  日均收益 (validation): {best_score:.2f}")
    print(f"  Submission saved to:  {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
