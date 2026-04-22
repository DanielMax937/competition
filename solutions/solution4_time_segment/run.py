#!/usr/bin/env python3
"""Solution 4: Time‑Segment Models

Splits each day into four segments (night / morning / afternoon / evening) and trains
a separate LightGBM model per segment, then concatenates predictions.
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

SEGMENTS = [
    ("night", 0, 24),      # 00:00 – 06:00
    ("morning", 24, 48),   # 06:00 – 12:00
    ("afternoon", 48, 72), # 12:00 – 18:00
    ("evening", 72, 96),   # 18:00 – 24:00
]


def get_feature_columns(df):
    exclude = {"times", "A", "date", "predicted_price", "实时价格", "power", "slot_idx"}
    for col in df.columns:
        if "实际值" in col:
            exclude.add(col)
    return [c for c in df.columns if c not in exclude]


def prepare_features(df):
    frame = add_time_features(df)
    frame = add_rolling_features(frame)
    frame = add_interaction_features(frame)
    frame["slot_idx"] = frame["hour"] * 4 + frame["minute"] // 15
    return frame


def main():
    print("=" * 60)
    print("Solution 4: Time‑Segment Models")
    print("=" * 60)

    print("\n[1/5] Loading data...")
    train_all = load_train_data()
    test_df = load_test_data()
    print(f"  Train: {len(train_all)} rows, Test: {len(test_df)} rows")

    print("[2/5] Splitting train/validation by day (80/20)...")
    train_df, val_df = split_by_day(train_all, val_ratio=0.2)
    print(f"  Train: {len(train_df)} rows, Val: {len(val_df)} rows")

    print("[3/5] Engineering features...")
    train_df = prepare_features(train_df)
    val_df = prepare_features(val_df)
    test_df = prepare_features(test_df)

    feature_cols = get_feature_columns(train_df)
    for col in feature_cols:
        if col not in val_df.columns:
            val_df[col] = 0.0
        if col not in test_df.columns:
            test_df[col] = 0.0
    print(f"  Using {len(feature_cols)} features per segment")

    print("[4/5] Training per‑segment LightGBM models...")
    val_preds = np.zeros(len(val_df))
    test_preds = np.zeros(len(test_df))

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
        "seed": 42,
    }

    for seg_name, start, end in SEGMENTS:
        train_mask = (train_df["slot_idx"] >= start) & (train_df["slot_idx"] < end)
        val_mask = (val_df["slot_idx"] >= start) & (val_df["slot_idx"] < end)
        test_mask = (test_df["slot_idx"] >= start) & (test_df["slot_idx"] < end)

        seg_train = train_df[train_mask]
        seg_val = val_df[val_mask]
        seg_test = test_df[test_mask]

        train_data = lgb.Dataset(seg_train[feature_cols], seg_train["A"])
        val_data = lgb.Dataset(seg_val[feature_cols], seg_val["A"], reference=train_data)
        model = lgb.train(
            lgb_params,
            train_data,
            num_boost_round=1000,
            valid_sets=[val_data],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )

        val_preds[val_mask.values] = model.predict(seg_val[feature_cols])
        test_preds[test_mask.values] = model.predict(seg_test[feature_cols])
        print(f"  {seg_name:>10s}  slots [{start:2d},{end:2d})  "
              f"train_samples={len(seg_train)}")

    score, _ = evaluate_predictions(val_df, val_preds)
    print(f"\n  Combined val_daily_revenue={score:>12.2f}")

    print("[5/5] Generating submission...")
    submission = generate_submission(test_df, test_preds)
    output_path = Path(__file__).parent / "output.csv"
    submission.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"  日均收益 (validation): {score:.2f}")
    print(f"  Submission saved to:  {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
