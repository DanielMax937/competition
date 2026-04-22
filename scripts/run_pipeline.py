from __future__ import annotations

import argparse
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from ai4s_storage_bidding.pipeline import save_submission, train_and_predict


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the baseline and export submission.csv")
    parser.add_argument("--train-feature", required=True)
    parser.add_argument("--train-label", required=True)
    parser.add_argument("--test-feature", required=True)
    parser.add_argument("--output", default="output.csv")
    parser.add_argument("--alpha", type=float, default=10.0)
    args = parser.parse_args()

    submission, _ = train_and_predict(
        args.train_feature,
        args.train_label,
        args.test_feature,
        alpha=args.alpha,
    )
    path = save_submission(submission, args.output)
    print(path)


if __name__ == "__main__":
    main()
