from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ai4s_storage_bidding.constants import EXPECTED_COLUMNS
from ai4s_storage_bidding.data import add_time_features
from ai4s_storage_bidding.model import RidgeForecastModel
from ai4s_storage_bidding.pipeline import build_submission_frame, evaluate_submission
from ai4s_storage_bidding.strategy import compute_profit, optimize_daily_cycle, schedule_from_prices
from ai4s_storage_bidding.submission import validate_submission, write_submission

DEMO_PATH = Path("/Users/daniel/Downloads/output_demo.csv")


def _frame(start: str, periods: int) -> pd.DataFrame:
    times = pd.date_range(start, periods=periods, freq="15min")
    df = pd.DataFrame({"times": times})
    df["系统负荷预测值"] = np.linspace(10.0, 20.0, periods)
    df["风光总加预测值"] = np.linspace(5.0, 15.0, periods)
    df["联络线预测值"] = np.linspace(3.0, 13.0, periods)
    df["风电预测值"] = np.linspace(2.0, 12.0, periods)
    df["光伏预测值"] = np.linspace(1.0, 11.0, periods)
    df["水电预测值"] = np.linspace(4.0, 14.0, periods)
    df["非市场化机组预测值"] = np.linspace(6.0, 16.0, periods)
    return add_time_features(df)


class TestStorageBidding(unittest.TestCase):
    def test_strategy_finds_best_monotonic_cycle(self) -> None:
        prices = np.arange(96, dtype=float)
        plan = optimize_daily_cycle(prices)
        self.assertEqual(plan.charge_start, 0)
        self.assertEqual(plan.discharge_start, 88)

        power = schedule_from_prices(prices)
        self.assertEqual(power[:8].tolist(), [-1000.0] * 8)
        self.assertEqual(power[88:96].tolist(), [1000.0] * 8)
        self.assertAlmostEqual(compute_profit(prices, power), 250.0 * (sum(range(88, 96)) - sum(range(8))), places=6)

    def test_submission_validation_and_write(self) -> None:
        df = pd.DataFrame(
            {
                "times": pd.date_range("2026-01-01", periods=96, freq="15min"),
                "实时价格": np.zeros(96),
                "power": np.zeros(96),
            }
        )
        validate_submission(df)

        with tempfile.TemporaryDirectory() as tmpdir:
            output = write_submission(df, Path(tmpdir) / "output.csv")
            self.assertTrue(output.exists())

    def test_official_demo_sample(self) -> None:
        if not DEMO_PATH.exists():
            self.skipTest("Official demo CSV not downloaded yet.")
        demo = pd.read_csv(DEMO_PATH)
        validate_submission(demo)
        self.assertEqual(len(demo), 5664)
        self.assertEqual(set(demo["power"].dropna().unique()), {-1000.0, 0.0, 1000.0})

    def test_model_and_pipeline_smoke(self) -> None:
        train = _frame("2026-01-01", 192)
        train["A"] = (
            0.5 * train["系统负荷预测值"]
            + 0.2 * train["风光总加预测值"]
            + 3.0 * train["hour_sin"]
            - 2.0 * train["dow_cos"]
        )
        test = _frame("2026-01-03", 192)

        model = RidgeForecastModel(alpha=1.0).fit(train, target_col="A")
        preds = model.predict(test)
        self.assertEqual(len(preds), 192)

        submission = build_submission_frame(test, preds)
        self.assertEqual(list(submission.columns), list(EXPECTED_COLUMNS))
        self.assertEqual(len(submission), 192)

    def test_evaluate_submission(self) -> None:
        times = pd.date_range("2026-01-01", periods=96, freq="15min")
        actual = pd.DataFrame({"times": times, "A": np.linspace(0.0, 95.0, 96)})
        submission = pd.DataFrame(
            {
                "times": times,
                "实时价格": np.zeros(96),
                "power": schedule_from_prices(actual["A"].to_numpy()),
            }
        )
        score = evaluate_submission(submission, actual)
        self.assertGreater(score, 0.0)


if __name__ == "__main__":
    unittest.main()
