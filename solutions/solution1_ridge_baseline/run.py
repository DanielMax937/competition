#!/usr/bin/env python3
"""Solution 1: Ridge Regression Baseline

Uses time features + boundary condition predictions → Ridge regression → exhaustive
single-cycle charge/discharge strategy.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.linear_model import Ridge

from solutions.common.data_loader import load_train_data, load_test_data, split_by_day
from solutions.common.features import add_time_features, BASE_FEATURE_COLUMNS
from solutions.common.evaluation import evaluate_predictions, generate_submission


def main():
    print("=" * 60)
    print("Solution 1: Ridge Regression Baseline")
    print("=" * 60)

    # Load data
    print("\n[1/5] Loading data...")
    train_all = load_train_data()
    test_df = load_test_data()
    print(f"  Train: {len(train_all)} rows, Test: {len(test_df)} rows")

    # Split train/val
    print("[2/5] Splitting train/validation by day (80/20)...")
    train_df, val_df = split_by_day(train_all, val_ratio=0.2)
    print(f"  Train: {len(train_df)} rows, Val: {len(val_df)} rows")

    # Feature engineering
    print("[3/5] Engineering features...")
    train_df = add_time_features(train_df)
    val_df = add_time_features(val_df)
    test_df = add_time_features(test_df)
    feature_cols = BASE_FEATURE_COLUMNS
    print(f"  Using {len(feature_cols)} features")

    # Tune alpha
    print("[4/5] Tuning Ridge alpha...")
    best_alpha = 10.0
    best_score = float("-inf")
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        model = Ridge(alpha=alpha)
        model.fit(train_df[feature_cols], train_df["A"])
        preds = model.predict(val_df[feature_cols])
        score, _ = evaluate_predictions(val_df, preds)
        print(f"  alpha={alpha:>8.2f}  val_daily_revenue={score:>12.2f}")
        if score > best_score:
            best_score = score
            best_alpha = alpha
    print(f"  -> Best alpha: {best_alpha}")

    # Retrain on all data and predict
    print("[5/5] Retraining on full data and generating submission...")
    train_all_feat = add_time_features(train_all)
    model = Ridge(alpha=best_alpha)
    model.fit(train_all_feat[feature_cols], train_all_feat["A"])
    test_preds = model.predict(test_df[feature_cols])
    submission = generate_submission(test_df, test_preds)

    output_path = Path(__file__).parent / "output.csv"
    submission.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"  日均收益 (validation): {best_score:.2f}")
    print(f"  Submission saved to:  {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
