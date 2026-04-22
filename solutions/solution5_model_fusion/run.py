#!/usr/bin/env python3
"""Solution 5: Model Fusion

Trains four sub‑models (Ridge, Recursive‑Lag Ridge, LightGBM, Segment LightGBM),
then combines their predictions via validation‑score‑weighted average or simple
average (whichever yields higher revenue on the validation set).
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge

from solutions.common.data_loader import load_train_data, load_test_data, split_by_day
from solutions.common.features import (
    add_time_features,
    add_rolling_features,
    add_interaction_features,
    BASE_FEATURE_COLUMNS,
)
from solutions.common.evaluation import evaluate_predictions, generate_submission

LAGS = [1, 2, 4, 8, 12, 96]
SEGMENTS = [
    ("night", 0, 24),
    ("morning", 24, 48),
    ("afternoon", 48, 72),
    ("evening", 72, 96),
]


# ── Sub‑model helpers ────────────────────────────────────────────────────────


def _ridge_train_predict(train_df, val_df, test_df):
    feature_cols = BASE_FEATURE_COLUMNS
    best_alpha, best_score = 10.0, float("-inf")
    for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
        m = Ridge(alpha=alpha).fit(train_df[feature_cols], train_df["A"])
        preds = m.predict(val_df[feature_cols])
        s, _ = evaluate_predictions(val_df, preds)
        if s > best_score:
            best_score, best_alpha = s, alpha
    m = Ridge(alpha=best_alpha).fit(train_df[feature_cols], train_df["A"])
    return m.predict(val_df[feature_cols]), m.predict(test_df[feature_cols]), best_score


def _add_lags(df, col="A"):
    frame = df.copy()
    for lag in LAGS:
        frame[f"lag_{lag}"] = frame[col].shift(lag)
    return frame


def _predict_recursive(model, df, feature_cols, initial_prices):
    df = df.copy()
    price_history = list(initial_prices)
    lag_cols = [f"lag_{lag}" for lag in LAGS]
    for c in lag_cols:
        if c not in df.columns:
            df[c] = 0.0
    preds: list[float] = []
    for i in range(len(df)):
        for lag in LAGS:
            idx = len(price_history) - lag
            df.iloc[i, df.columns.get_loc(f"lag_{lag}")] = (
                price_history[idx] if idx >= 0 else np.mean(price_history) if price_history else 0.0
            )
        p = float(model.predict(df.iloc[[i]][feature_cols])[0])
        preds.append(p)
        price_history.append(p)
    return np.array(preds)


def _lag_ridge_train_predict(train_df, val_df, test_df, all_train_prices):
    lag_cols = [f"lag_{lag}" for lag in LAGS]
    feature_cols = BASE_FEATURE_COLUMNS + lag_cols
    train_lag = _add_lags(train_df).dropna().reset_index(drop=True)
    train_prices = train_lag["A"].values
    best_alpha, best_score = 10.0, float("-inf")
    for alpha in [0.1, 1.0, 10.0, 100.0]:
        m = Ridge(alpha=alpha).fit(train_lag[feature_cols], train_lag["A"])
        vp = _predict_recursive(m, val_df, feature_cols, train_prices)
        s, _ = evaluate_predictions(val_df, vp)
        if s > best_score:
            best_score, best_alpha = s, alpha
    m = Ridge(alpha=best_alpha).fit(train_lag[feature_cols], train_lag["A"])
    vp = _predict_recursive(m, val_df, feature_cols, train_prices)
    tp = _predict_recursive(m, test_df, feature_cols, all_train_prices)
    return vp, tp, best_score


def _lgb_feature_cols(df):
    exclude = {"times", "A", "date", "predicted_price", "实时价格", "power", "slot_idx"}
    for c in df.columns:
        if "实际值" in c:
            exclude.add(c)
    return [c for c in df.columns if c not in exclude]


def _lgb_train_predict(train_df, val_df, test_df):
    feature_cols = _lgb_feature_cols(train_df)
    for c in feature_cols:
        if c not in val_df.columns:
            val_df[c] = 0.0
        if c not in test_df.columns:
            test_df[c] = 0.0
    params = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
        "num_leaves": 31, "max_depth": 6, "subsample": 0.8,
        "colsample_bytree": 0.8, "verbose": -1, "seed": 42,
    }
    td = lgb.Dataset(train_df[feature_cols], train_df["A"])
    vd = lgb.Dataset(val_df[feature_cols], val_df["A"], reference=td)
    m = lgb.train(params, td, num_boost_round=1000, valid_sets=[vd],
                  callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
    vp = m.predict(val_df[feature_cols])
    tp = m.predict(test_df[feature_cols])
    s, _ = evaluate_predictions(val_df, vp)
    return vp, tp, s


def _segment_lgb_train_predict(train_df, val_df, test_df):
    feature_cols = _lgb_feature_cols(train_df)
    feature_cols = [c for c in feature_cols if c != "slot_idx"]
    for c in feature_cols:
        if c not in val_df.columns:
            val_df[c] = 0.0
        if c not in test_df.columns:
            test_df[c] = 0.0
    params = {
        "objective": "regression", "metric": "rmse", "learning_rate": 0.05,
        "num_leaves": 31, "max_depth": 6, "subsample": 0.8,
        "colsample_bytree": 0.8, "verbose": -1, "seed": 42,
    }
    vp = np.zeros(len(val_df))
    tp = np.zeros(len(test_df))
    for _, start, end in SEGMENTS:
        tm = (train_df["slot_idx"] >= start) & (train_df["slot_idx"] < end)
        vm = (val_df["slot_idx"] >= start) & (val_df["slot_idx"] < end)
        tsm = (test_df["slot_idx"] >= start) & (test_df["slot_idx"] < end)
        td = lgb.Dataset(train_df[tm][feature_cols], train_df[tm]["A"])
        vd = lgb.Dataset(val_df[vm][feature_cols], val_df[vm]["A"], reference=td)
        m = lgb.train(params, td, num_boost_round=1000, valid_sets=[vd],
                      callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)])
        vp[vm.values] = m.predict(val_df[vm][feature_cols])
        tp[tsm.values] = m.predict(test_df[tsm][feature_cols])
    s, _ = evaluate_predictions(val_df, vp)
    return vp, tp, s


# ── Main ─────────────────────────────────────────────────────────────────────


def main():
    print("=" * 60)
    print("Solution 5: Model Fusion")
    print("=" * 60)

    print("\n[1/4] Loading and preparing data...")
    train_all = load_train_data()
    test_df = load_test_data()
    train_df, val_df = split_by_day(train_all, val_ratio=0.2)
    print(f"  Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    # Feature engineering for all sub‑models
    train_feat = add_interaction_features(add_rolling_features(add_time_features(train_df)))
    val_feat = add_interaction_features(add_rolling_features(add_time_features(val_df)))
    test_feat = add_interaction_features(add_rolling_features(add_time_features(test_df)))
    for df in [train_feat, val_feat, test_feat]:
        df["slot_idx"] = df["hour"] * 4 + df["minute"] // 15

    print("\n[2/4] Training sub‑models...")

    print("  (a) Ridge baseline...")
    v1, t1, s1 = _ridge_train_predict(train_feat, val_feat, test_feat)
    print(f"      val_daily_revenue = {s1:.2f}")

    print("  (b) Recursive Lag Ridge...")
    v2, t2, s2 = _lag_ridge_train_predict(
        train_feat, val_feat.copy(), test_feat.copy(), train_all["A"].values
    )
    print(f"      val_daily_revenue = {s2:.2f}")

    print("  (c) LightGBM...")
    v3, t3, s3 = _lgb_train_predict(train_feat.copy(), val_feat.copy(), test_feat.copy())
    print(f"      val_daily_revenue = {s3:.2f}")

    print("  (d) Segment LightGBM...")
    v4, t4, s4 = _segment_lgb_train_predict(train_feat.copy(), val_feat.copy(), test_feat.copy())
    print(f"      val_daily_revenue = {s4:.2f}")

    # Fusion
    print("\n[3/4] Fusing predictions...")
    scores = np.array([s1, s2, s3, s4])
    positive = scores > 0
    if positive.any():
        weights = np.where(positive, scores, 0)
        weights = weights / weights.sum()
    else:
        weights = np.ones(4) / 4.0

    labels = ["Ridge", "LagRidge", "LGB", "SegLGB"]
    for lbl, w in zip(labels, weights):
        print(f"    {lbl:>10s}  weight={w:.3f}")

    val_weighted = weights[0] * v1 + weights[1] * v2 + weights[2] * v3 + weights[3] * v4
    test_weighted = weights[0] * t1 + weights[1] * t2 + weights[2] * t3 + weights[3] * t4
    sw, _ = evaluate_predictions(val_df, val_weighted)
    print(f"  Weighted fusion  val_daily_revenue = {sw:.2f}")

    val_simple = (v1 + v2 + v3 + v4) / 4
    test_simple = (t1 + t2 + t3 + t4) / 4
    ss, _ = evaluate_predictions(val_df, val_simple)
    print(f"  Simple average   val_daily_revenue = {ss:.2f}")

    if ss > sw:
        final_score, final_test = ss, test_simple
        print("  -> Using simple average")
    else:
        final_score, final_test = sw, test_weighted
        print("  -> Using weighted fusion")

    print("\n[4/4] Generating submission...")
    submission = generate_submission(test_df, final_test)
    output_path = Path(__file__).parent / "output.csv"
    submission.to_csv(output_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 60)
    print(f"  日均收益 (validation): {final_score:.2f}")
    print(f"  Submission saved to:  {output_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
