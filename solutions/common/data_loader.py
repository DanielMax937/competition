"""Data loading and splitting utilities."""

from pathlib import Path

import pandas as pd

from .constants import BOUNDARY_FEATURE_COLUMNS

DATA_ROOT = Path(__file__).resolve().parents[2] / "data" / "raw" / "to_sais_new"
TRAIN_FEATURE_PATH = DATA_ROOT / "train" / "mengxi_boundary_anon_filtered.csv"
TRAIN_LABEL_PATH = DATA_ROOT / "train" / "mengxi_node_price_selected.csv"
TEST_FEATURE_PATH = DATA_ROOT / "test" / "test_in_feature_ori.csv"


def load_train_data() -> pd.DataFrame:
    features = pd.read_csv(TRAIN_FEATURE_PATH)
    labels = pd.read_csv(TRAIN_LABEL_PATH)
    features["times"] = pd.to_datetime(features["times"])
    labels["times"] = pd.to_datetime(labels["times"])
    merged = pd.merge(features, labels, on="times", how="inner")
    merged = merged.sort_values("times").reset_index(drop=True)
    for col in BOUNDARY_FEATURE_COLUMNS:
        if col in merged.columns:
            merged[col] = pd.to_numeric(merged[col], errors="coerce").fillna(0.0)
    merged["A"] = pd.to_numeric(merged["A"], errors="coerce")
    merged = merged.dropna(subset=["A"])
    return merged


def load_test_data() -> pd.DataFrame:
    test = pd.read_csv(TEST_FEATURE_PATH)
    test["times"] = pd.to_datetime(test["times"])
    test = test.sort_values("times").reset_index(drop=True)
    for col in BOUNDARY_FEATURE_COLUMNS:
        if col in test.columns:
            test[col] = pd.to_numeric(test[col], errors="coerce").fillna(0.0)
    return test


def split_by_day(
    df: pd.DataFrame, val_ratio: float = 0.2
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["date"] = df["times"].dt.normalize()
    dates = sorted(df["date"].unique())
    split = max(1, int(len(dates) * (1 - val_ratio)))
    train_dates = set(dates[:split])
    val_dates = set(dates[split:])
    train = df[df["date"].isin(train_dates)].drop(columns=["date"]).reset_index(drop=True)
    val = df[df["date"].isin(val_dates)].drop(columns=["date"]).reset_index(drop=True)
    return train, val
