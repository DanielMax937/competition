#!/usr/bin/env python3
"""Solution 3: Tree Model Ensemble (LightGBM)

Richer feature set (rolling stats, interactions) + LightGBM trained with multiple
seeds.  Final prediction is the average across seeds.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import lightgbm as lgb

from solutions.common.data_loader import load_train_data, load_test_data, split_by_day
from solutions.common.features import (
    add_time_features,
    add_rolling_features,
    add_interaction_features,
)
from solutions.common.evaluation import evaluate_predictions, generate_submission


def get_feature_columns(df):
    exclude = {"times", "A", "date", "predicted_price", "实时价格", "power"}
    for col in df.columns:
        if "实际值" in col:
            exclude.add(col)
    return [c for c in df.columns if c not in exclude]


def prepare_features(df):
    frame = add_time_features(df)
    frame = add_rolling_features(frame)
    frame = add_interaction_features(frame)
    return frame


def main():
    print("=" * 60)
    print("Solution 3: Tree Model Ensemble (LightGBM)")
    print("=" * 60)

    print("\n[1/5] Loading data...")
    train_all = load_train_data()
    test_df = load_test_data()
    print(f"  Train: {len(train_all)} rows, Test: {len(test_df)} rows")

    print("[2/5] Splitting train/validation by day (80/20)...")
    train_df, val_df = split_by_day(train_all, val_ratio=0.2)
    print(f"  Train: {len(train_df)} rows, Val: {len(val_df)} rows")

    print("[3/5] Engineering features (time + rolling + interactions)...")
    train_df = prepare_features(train_df)
    val_df = prepare_features(val_df)
    test_df = prepare_features(test_df)

    feature_cols = get_feature_columns(train_df)
    for col in feature_cols:
        if col not in val_df.columns:
            val_df[col] = 0.0
        if col not in test_df.columns:
            test_df[col] = 0.0
    print(f"  Using {len(feature_cols)} features")

    print("[4/5] Training LightGBM ensemble (5 seeds)...")
    seeds = [42, 123, 456, 789, 2024]
    val_predictions: list[np.ndarray] = []
    test_predictions: list[np.ndarray] = []

    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "min_child_samples": 20,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbose": -1,
    }

    for seed in seeds:
        params = {**lgb_params, "seed": seed}
        train_data = lgb.Dataset(train_df[feature_cols], train_df["A"])
        val_data = lgb.Dataset(val_df[feature_cols], val_df["A"], reference=train_data)
        model = lgb.train(
            params,
            train_data,
            num_boost_round=1000,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        val_pred = model.predict(val_df[feature_cols])
        test_pred = model.predict(test_df[feature_cols])
        val_predictions.append(val_pred)
        test_predictions.append(test_pred)
        score, _ = evaluate_predictions(val_df, val_pred)
        print(f"  seed={seed:>5d}  val_daily_revenue={score:>12.2f}")

    val_avg = np.mean(val_predictions, axis=0)
    test_avg = np.mean(test_predictions, axis=0)
    avg_score, _ = evaluate_predictions(val_df, val_avg)
    print(f"  Ensemble avg  val_daily_revenue={avg_score:>12.2f}")

    print("[5/5] Generating submission...")
    submission = generate_submission(test_df, test_avg)
    output_path = Path(__file__).parent / "output.csv"
    submission.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"  日均收益 (validation): {avg_score:.2f}")
    print(f"  Submission saved to:  {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
