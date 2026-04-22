#!/usr/bin/env python3
"""Solution 6: Enhanced Strategy with Multi‑Cycle Optimization

Uses the same LightGBM prediction model but upgrades the strategy layer to explore
multi‑cycle charging/discharging (up to 4 cycles per day).  Compares single‑cycle
and multi‑cycle strategies on the validation set and picks the best one.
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
from solutions.common.strategy import schedule_from_prices, schedule_multi_cycle
from solutions.common.evaluation import evaluate_predictions, generate_submission


def get_feature_columns(df):
    exclude = {"times", "A", "date", "predicted_price", "实时价格", "power"}
    for col in df.columns:
        if "实际值" in col:
            exclude.add(col)
    return [c for c in df.columns if c not in exclude]


def train_lgb_ensemble(train_df, val_df, test_df, feature_cols, seeds=(42, 123, 456)):
    lgb_params = {
        "objective": "regression",
        "metric": "rmse",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "verbose": -1,
    }
    val_preds, test_preds = [], []
    for seed in seeds:
        params = {**lgb_params, "seed": seed}
        td = lgb.Dataset(train_df[feature_cols], train_df["A"])
        vd = lgb.Dataset(val_df[feature_cols], val_df["A"], reference=td)
        m = lgb.train(
            params, td, num_boost_round=1000, valid_sets=[vd],
            callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        )
        val_preds.append(m.predict(val_df[feature_cols]))
        test_preds.append(m.predict(test_df[feature_cols]))
    return np.mean(val_preds, axis=0), np.mean(test_preds, axis=0)


def main():
    print("=" * 60)
    print("Solution 6: Enhanced Strategy (Multi‑Cycle)")
    print("=" * 60)

    print("\n[1/5] Loading data...")
    train_all = load_train_data()
    test_df = load_test_data()
    print(f"  Train: {len(train_all)} rows, Test: {len(test_df)} rows")

    print("[2/5] Splitting train/validation by day (80/20)...")
    train_df, val_df = split_by_day(train_all, val_ratio=0.2)
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}")

    print("[3/5] Engineering features...")
    train_df = add_interaction_features(add_rolling_features(add_time_features(train_df)))
    val_df = add_interaction_features(add_rolling_features(add_time_features(val_df)))
    test_df = add_interaction_features(add_rolling_features(add_time_features(test_df)))

    feature_cols = get_feature_columns(train_df)
    for col in feature_cols:
        if col not in val_df.columns:
            val_df[col] = 0.0
        if col not in test_df.columns:
            test_df[col] = 0.0
    print(f"  Using {len(feature_cols)} features")

    print("[4/5] Training LightGBM ensemble (3 seeds)...")
    val_preds, test_preds = train_lgb_ensemble(
        train_df, val_df, test_df, feature_cols
    )

    print("[5/5] Comparing strategies...")
    # Single‑cycle
    single_score, single_profits = evaluate_predictions(
        val_df, val_preds, strategy_fn=schedule_from_prices
    )
    print(f"  Single‑cycle          val_daily_revenue = {single_score:>12.2f}")

    # Multi‑cycle with different max_cycles
    best_score = single_score
    best_max_cycles = 1
    for max_c in [2, 3, 4]:
        fn = lambda prices, mc=max_c: schedule_multi_cycle(prices, max_cycles=mc)
        ms, _ = evaluate_predictions(val_df, val_preds, strategy_fn=fn)
        print(f"  Multi‑cycle (max={max_c})  val_daily_revenue = {ms:>12.2f}")
        if ms > best_score:
            best_score = ms
            best_max_cycles = max_c

    if best_max_cycles == 1:
        print(f"\n  -> Best strategy: Single‑cycle")
        best_strategy = schedule_from_prices
    else:
        print(f"\n  -> Best strategy: Multi‑cycle (max={best_max_cycles})")
        best_strategy = lambda p: schedule_multi_cycle(p, max_cycles=best_max_cycles)

    submission = generate_submission(test_df, test_preds, strategy_fn=best_strategy)
    output_path = Path(__file__).parent / "output.csv"
    submission.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"  日均收益 (validation): {best_score:.2f}")
    print(f"  Submission saved to:  {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
